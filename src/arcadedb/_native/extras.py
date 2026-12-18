"""Native backend coverage beyond the DSL core: GraphBatch, the async executor, database settings, import/export and Python
functions in SQL, over the ``arcadedbpy_gb*``, ``arcadedbpy_async``, ``arcadedbpy_dbset``, ``arcadedbpy_import``,
``arcadedbpy_export`` and ``arcadedbpy_cb`` entry points (``NativeExtras.java``).

Callbacks (async completions, error handlers, Python functions called from SQL) go through ONE ctypes function pointer that
``_ensure_upcall`` registers with the library: the engine thread (or an async writer thread) calls ``_dispatch(id, json)``,
ctypes takes the GIL for the call, and the reply is JSON (see the header of ``NativeExtras.java`` for GIL and exception rules).
"""

import copy
import ctypes
import heapq
import itertools
import json
import logging
import os
import threading
import time
import weakref
from collections.abc import Mapping
from typing import Callable, Optional

from ..callbacks import EventHandle as _BaseEventHandle
from ..callbacks import check_event, check_function
from ..exceptions import ArcadeDBError
from ..graph_batch import GraphBatch as _BaseGraphBatch
from ..type_conversion import take_vector_columns
from . import bulk, columnar, interrupts, lib
from .codec import (
    _default,
    _np,
    _prep,
    encode_gb_args,
    encode_vertex_args,
    loads,
    sample_array,
)

# -------------------------------------------------------------------------------------------------------- upcall

# (Java long id, char *json, void **out): the reply goes through *out, not through a return value (see _dispatch)
_UPCALL_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_void_p
)
_DICT_OR_NONE = frozenset((dict, type(None)))
_callbacks: dict = {}
_callback_ids = itertools.count(1)
_callbacks_lock = threading.Lock()
_upcall_ref = None


def _enc(value) -> str:
    """JSON text of a value with the tagged encoding of query parameters."""
    return json.dumps(_prep(value), default=_default)


def _dispatch(cid, raw, out):
    """Run callback ``cid`` with the message ``raw`` and write the JSON reply to ``*out`` (Java zeroed it before the call).

    The reply never travels as a return value. A C callback that returns without setting its return value hands the engine
    whatever the return register held, here the pointer of an earlier reply, which Java had already freed: an abort in
    ``free()``. That is what happens when a Ctrl-C is raised as this function is entered, before its ``try``. Through ``*out``
    the engine sees NULL then, fails the statement, and the error becomes a KeyboardInterrupt (``interrupts.convert``).
    The memory comes from the library (``arcadedbpy_alloc``): Java copies the text and frees it, so it must be nothing else.
    """
    try:
        fn = _callbacks.get(cid)
        message = loads(raw.decode("utf-8")) if raw else {}
        reply = fn(message) if fn is not None else None
        data = None if reply is None else _enc(reply).encode("utf-8")
    except BaseException as exc:  # nosec B110 - an exception must not cross the C frame
        interrupts.note(exc)
        data = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
    if data is None:
        return
    size = len(data) + 1
    pointer = lib.alloc(size)
    if pointer:
        ctypes.memmove(pointer, data + b"\0", size)
        ctypes.c_void_p.from_address(out).value = pointer


def _ensure_upcall() -> None:
    global _upcall_ref
    if _upcall_ref is not None:
        return
    lib.call_void(
        "arcadedbpy_set_upcall", ctypes.cast(_make_pointer(), ctypes.c_void_p)
    )


def _make_pointer():
    global _upcall_ref
    _upcall_ref = _UPCALL_TYPE(_dispatch)
    return _upcall_ref


def _forget(cid) -> None:
    """Drop a callback the engine no longer holds (an unregistered function, a removed listener, a replaced function)."""
    if cid:
        with _callbacks_lock:
            _callbacks.pop(cid, None)


def _register(fn: Callable) -> int:
    _ensure_upcall()
    with _callbacks_lock:
        cid = next(_callback_ids)
        _callbacks[cid] = fn
    return cid


def _error_from(message: dict) -> ArcadeDBError:
    reply = message.get("err") or {}
    chain = reply.get("chain") or []
    exc = ArcadeDBError._classified(f"{reply.get('cls')}: {reply.get('error')}", chain)
    exc.native = reply
    exc.java_chain = chain
    return exc


def _rid_of(value) -> str:
    """The RID text of a record wrapper, a RID or its text."""
    get_rid = getattr(value, "get_rid", None)
    return get_rid() if get_rid is not None else str(value)


def _call(prefix: str, name: str, *args) -> dict:
    from .database import _call as call

    return call(prefix, name, *args)


# -------------------------------------------------------------------------------------------------------- GraphBatch


class NativeGraphBatch(_BaseGraphBatch):
    """``GraphBatch`` over the engine's batch builder in the image (same names and behaviour as the JPype wrapper)."""

    _BULK_CHUNK = 10_000  # rows per crossing of new_edges, and of create_vertices when commit_every is 0
    # commit_every when graph_batch() gets none (the JVM build leaves it unset: one commit per flush). It is also the create_vertices
    # chunk: each crossing is one transaction, and 1000 rows per transaction ran faster and copied less in the young GC than 10,000
    DEFAULT_COMMIT_EVERY = 1000

    def __init__(self, database, handle: int, commit_every: int = DEFAULT_COMMIT_EVERY):
        self._db = database
        self._gb = handle
        self._closed = False
        self._vertex_chunk = (
            int(commit_every) if int(commit_every) > 0 else self._BULK_CHUNK
        )

    @classmethod
    def create(cls, database, **options) -> "NativeGraphBatch":
        wal_flush = options.get("wal_flush")
        if wal_flush is not None:
            options["wal_flush"] = cls._to_java_wal_flush_name(wal_flush)
        commit_every = options.get("commit_every")
        if commit_every is None:  # an explicit value, 0 included, wins
            commit_every = options["commit_every"] = cls.DEFAULT_COMMIT_EVERY
        given = {k: v for k, v in options.items() if v is not None}
        try:
            reply = _call(
                "Failed to create GraphBatch",
                "arcadedbpy_gb_create",
                database._h,
                lib.b(_enc(given)),
            )
        except ArcadeDBError:
            raise
        return cls(database, reply["h"], commit_every)

    @classmethod
    def _to_java_wal_flush_name(cls, mode: str) -> str:
        normalized = mode.lower()
        if normalized not in cls._VALID_WAL_FLUSH_MODES:
            raise ValueError(
                f"Invalid wal_flush mode: {mode}. Must be one of: {list(cls._VALID_WAL_FLUSH_MODES.keys())}"
            )
        return cls._VALID_WAL_FLUSH_MODES[normalized]

    def _op(self, prefix: str, op: str, **args) -> dict:
        if lib.GB_BIN:
            # float32 vectors cross in a binary side buffer; a library without the entry keeps the text path below
            text, buf, count = encode_gb_args(args)
            if buf is not None:
                return _call(
                    prefix,
                    "arcadedbpy_gb_bin",
                    self._gb,
                    lib.b(op),
                    lib.b(text),
                    buf,
                    count,
                )
            return _call(prefix, "arcadedbpy_gb", self._gb, lib.b(op), lib.b(text))
        return _call(prefix, "arcadedbpy_gb", self._gb, lib.b(op), lib.b(_enc(args)))

    def _create_chunk(
        self, prefix: str, type_name: str, rows: list, declared=None
    ) -> list:
        """One crossing and one transaction for `rows` (dicts): the RIDs of the new vertices.

        Rows with the same keys in the same order, whose values are scalars, strings, dates, decimals, bytes or float32 vectors of one type
        per property, cross as columns by address and the RIDs come back in an int64 buffer (``bulk.create_vertices_columns``, no JSON text in
        either direction). Any other chunk goes as JSON text, as follows.

        A property whose value in every row is a float32 numpy array of one length crosses as one float32 matrix in the side buffer
        (``take_vector_columns``, ``encode_vertex_args``), with no tag, hook call or Python code per row; every other value is
        written as :func:`encode_gb_args` writes it.
        """
        rids = bulk.create_vertices_columns(
            self,
            type_name,
            rows,
            (
                declared
                if declared is not None
                else columnar.Declared(self._db, type_name)
            ),
            prefix,
        )
        if rids is not None:
            return rids
        taken = take_vector_columns(rows, (), undeclared=True) if lib.GB_BIN else None
        if taken is None:
            return self._op(prefix, "create_vertices", type=type_name, rows=rows)[
                "rids"
            ]
        names, matrices, rest = taken
        text, buf, count = encode_vertex_args(type_name, rest, names, matrices)
        return _call(
            prefix,
            "arcadedbpy_gb_bin",
            self._gb,
            lib.b("create_vertices"),
            lib.b(text),
            buf,
            count,
        )["rids"]

    def new_vertex(self, type_name: str):
        from .records import Vertex

        self._check_not_closed()
        return Vertex(self._db, type_name)

    def create_vertex(self, type_name: str, **properties):
        from .records import Vertex

        self._check_not_closed()
        db = self._db
        started = False
        try:
            if not db.is_transaction_active():
                started = True
                db.begin()
            reply = self._op(
                f"Failed to create batch vertex of type '{type_name}'",
                "create_vertex",
                type=type_name,
                props=self._to_java_varargs(properties),
            )
            if started:
                db.commit()
            return Vertex(db, type_name, reply["rid"], properties)
        except BaseException as e:
            if started:
                try:
                    if db.is_transaction_active():
                        db.rollback()
                except (
                    Exception
                ):  # nosec B110 - the original error is the one to report
                    pass
            if isinstance(e, ArcadeDBError) or not isinstance(e, Exception):
                raise
            raise ArcadeDBError(
                f"Failed to create batch vertex of type '{type_name}': {e}"
            ) from e

    def _to_java_varargs(self, properties: dict) -> dict:
        """The properties of one vertex as the library takes them (the step the JPype path converts to Java values in)."""
        if not isinstance(properties, dict):
            raise TypeError("vertex properties must be a dict")
        for key in properties:
            if type(key) is not str:
                raise TypeError(f"property names must be str, got {key!r}")
        return properties

    def create_vertices(self, type_name: str, count_or_properties) -> list:
        """The RIDs of the new vertices. Rows go in chunks of the batch's ``commit_every`` (1000 unless graph_batch() got another value;
        0: 10,000), one crossing and one transaction per chunk: chunks that already went in stay stored if a later chunk fails.

        A property whose value in every row is a non-empty one-dimensional ``float32`` numpy array of one length crosses as one
        float32 matrix in a binary side buffer, one buffer per property and chunk; any other ``float32`` array of a row crosses in the side
        buffer one array at a time, and a list or a ``float64`` array as number text (``new_edge`` and ``new_edges`` props follow the
        one-array rule).
        """
        self._check_not_closed()
        db = self._db
        owns_transaction = not db.is_transaction_active()
        prefix = f"Failed to create batch vertices for type '{type_name}'"
        try:
            chunk = self._vertex_chunk
            if isinstance(count_or_properties, int):
                rids = []
                for start in range(0, count_or_properties, chunk):
                    rids.extend(
                        self._op(
                            prefix,
                            "create_vertices",
                            type=type_name,
                            count=min(chunk, count_or_properties - start),
                        )["rids"]
                    )
                if not count_or_properties:
                    rids = self._op(prefix, "create_vertices", type=type_name, count=0)[
                        "rids"
                    ]
                return rids
            rows = list(count_or_properties)
            kinds = set(map(type, rows))
            if (
                not kinds <= _DICT_OR_NONE
            ):  # exact types in C; only an odd row pays the isinstance loop
                for row in rows:
                    if row is not None and not isinstance(row, dict):
                        raise TypeError(
                            "create_vertices() property rows must be dicts or None"
                        )
            # chunked, as the JPype wrapper does: one crossing, one JSON text and one reply per chunk, so a 1M-vertex load
            # never holds the text, the parsed rows and the reply of all of it at once (the Serial GC copies what lives)
            rids = []
            declared = columnar.Declared(
                db, type_name
            )  # the schema is read at most once for the chunks of this call
            has_none = type(None) in kinds
            for start in range(0, len(rows), chunk):
                part = rows[start : start + chunk]
                if has_none:
                    part = [r or {} for r in part]
                rids.extend(self._create_chunk(prefix, type_name, part, declared))
            if not rows:
                rids = self._op(prefix, "create_vertices", type=type_name, rows=[])[
                    "rids"
                ]
            return rids
        except BaseException as e:
            if owns_transaction:
                try:
                    if db.is_transaction_active():
                        db.rollback()
                except Exception:  # nosec B110
                    pass
            if isinstance(e, (TypeError, ArcadeDBError)) or not isinstance(
                e, Exception
            ):
                raise
            raise ArcadeDBError(f"{prefix}: {e}") from e

    @staticmethod
    def _rid_text(value) -> str:
        rid = getattr(value, "get_rid", None)
        if rid is not None:
            return rid()
        return str(value)

    def new_edge(
        self,
        source_vertex_or_rid,
        edge_type: str,
        destination_vertex_or_rid,
        **properties,
    ):
        self._check_not_closed()
        self._op(
            f"Failed to buffer batch edge '{edge_type}'",
            "new_edge",
            src=self._rid_text(source_vertex_or_rid),
            type=edge_type,
            dst=self._rid_text(destination_vertex_or_rid),
            props=properties,
        )
        return self

    def new_edges(self, source_rids, edge_type: str, destination_rids, properties=None):
        self._check_not_closed()
        source_rids = [self._rid_text(r) for r in source_rids]
        destination_rids = [self._rid_text(r) for r in destination_rids]
        if properties is not None:
            properties = list(properties)
        lengths = [len(source_rids), len(destination_rids)]
        if properties is not None:
            lengths.append(len(properties))
        if len(set(lengths)) != 1:
            names = ["source_rids", "destination_rids", "properties"]
            got = ", ".join(f"{n} {k}" for n, k in zip(names, lengths))
            raise ArcadeDBError(
                f"Failed to buffer batch edges '{edge_type}': source_rids, destination_rids and properties must have "
                f"the same length ({got})"
            )
        for p in properties or ():
            for key in p or ():
                if not isinstance(key, str):
                    raise ArcadeDBError(
                        f"Failed to buffer batch edges '{edge_type}': property names must be str, got {key!r}"
                    )
        chunk = self._BULK_CHUNK
        # all chunks before the first edge is buffered, so a call with an endpoint that is not a vertex leaves nothing behind
        for start in range(0, len(source_rids), chunk):
            self._op(
                f"Failed to buffer batch edges '{edge_type}'",
                "check_endpoints",
                src=";".join(source_rids[start : start + chunk]),
                dst=";".join(destination_rids[start : start + chunk]),
            )
        if properties is None:
            # no properties: the RIDs of a chunk go over as two ';'-joined texts (as EdgeBatcher.newEdgesJoined takes them on the
            # JPype path) and are read straight into RIDs, not as two JSON lists of Strings
            for start in range(0, len(source_rids), chunk):
                self._op(
                    f"Failed to buffer batch edges '{edge_type}'",
                    "new_edges",
                    src=";".join(source_rids[start : start + chunk]),
                    type=edge_type,
                    dst=";".join(destination_rids[start : start + chunk]),
                    props=None,
                )
            return self
        for start in range(0, len(source_rids), chunk):
            self._op(
                f"Failed to buffer batch edges '{edge_type}'",
                "new_edges",
                src=source_rids[start : start + chunk],
                type=edge_type,
                dst=destination_rids[start : start + chunk],
                props=(
                    None
                    if properties is None
                    else [p or {} for p in properties[start : start + chunk]]
                ),
            )
        return self

    def flush(self):
        self._check_not_closed()
        self._op("Failed to flush GraphBatch", "flush")
        return self

    def close(self):
        if self._closed:
            return
        refused = False
        try:
            self._op("Failed to close GraphBatch", "close")
        except ArcadeDBError as e:
            # an IllegalStateException while the caller has a transaction open: the batch is still open with its work pending
            refused = (getattr(e, "native", None) or {}).get(
                "cls"
            ) == "java.lang.IllegalStateException" and bool(
                self._db.is_transaction_active()
            )
            raise
        finally:
            if not refused:
                self._closed = True

    def get_total_edges_created(self) -> int:
        self._check_not_closed()
        return int(self._op("Failed to read GraphBatch", "stats")["total_edges"])

    def get_buffered_edge_count(self) -> int:
        self._check_not_closed()
        return int(self._op("Failed to read GraphBatch", "stats")["buffered"])

    def get_deferred_incoming_edge_count(self) -> int:
        self._check_not_closed()
        return int(self._op("Failed to read GraphBatch", "stats")["deferred"])


# -------------------------------------------------------------------------------------------------------- async


# records per crossing of create_record (the same size as the commit interval of insert_many on this build)
_ASYNC_BATCH = 1000
# seconds a collected record may wait for the rest of its batch before a thread of the process (_Linger) hands it over: a caller that creates
# records and waits for a callback, or reads after a pause, with no other call on the executor, is never kept waiting longer
_ASYNC_LINGER = 0.05
# the first records of an executor go one op each, exactly as in 26.11.1.post3, before it starts to collect: no copy, no buffer, no linger thread, no frame. Collecting has a fixed cost
# per executor (the linger thread that each executor started when this was measured, and the locks) and a frame has its own fixed cost on top (see _ASYNC_FRAME_MIN), so a small load repays neither. In an untimed
# micro of one executor call (a new executor, N records, wait_completion, native, cores 14 and 15) the first head of this change, which collected from the first record, read 1.6x slower
# than post3 for 1 record and 1.2x for 16, and a direct phase of 32 with the frame floor still read 1.2x to 1.3x slower for 33 to 64 records. An executor of up to _ASYNC_DIRECT records is
# therefore exactly post3. Beyond it the records collect, and a frame repays itself only from _ASYNC_DIRECT + 64 records, 192: an executor of 129 to 191 records collects a few records,
# hands them over one op each and pays the collection cost without a frame, about 0.2 ms more than post3 whatever its size (10% to 15% of its time in the micro). The cost is near
# constant per executor, so the relative slowdown falls as this number rises; 128 was chosen after a direct phase of 96 put the band on the 100-record case, and it is not tuned further.
# The linger thread is now one for the whole process (_Linger, ArcadeData/arcadedb-python#406): an executor starts no thread of its own. Whether that removes the cost of the band (and so
# whether this number can fall or go) is not measured yet; the cost of a copy and a lock per collected record stays. 0 turns the direct phase off.
_ASYNC_DIRECT = 128
# a hand-over of fewer collected records than this goes one op each, as in post3: a columnar frame has a fixed cost per crossing (the untimed micro put it near 270 us on this build,
# against about 12 us per record for the per-record op and about 3 us per record inside a frame, so a frame repays itself from about 30 records), and without this floor an executor of
# 33 to 64 records (with a direct phase of 32) read 1.2x to 1.7x slower than post3 in the same micro. 64 is the threshold that was decided; 0 turns the floor off.
_ASYNC_FRAME_MIN = 64
# the values of a property that cannot change after create_record returns; any other value is copied at the call
_ATOMIC = frozenset((int, float, str, bool, bytes, type(None)))


def _snapshot(props: dict) -> dict:
    return {
        key: value if type(value) in _ATOMIC else copy.deepcopy(value)
        for key, value in props.items()
    }


class _Linger:
    """The one thread of the process that keeps the due times of collected batches (``create_record``) and hands a batch over when
    its time is up.

    An executor starts no thread: the first record of a batch registers the batch here with its due time (:meth:`add`). A flush point
    that hands the batch over earlier leaves the entry to expire; it is dropped, without a thread, when its time comes. When a batch
    is due and still the executor's current one, this thread starts a short-lived thread for the hand-over (``_linger_fire``), so that
    a hand-over that blocks in the engine (a full queue, back pressure) holds back no other executor. The locks have one order: an
    executor's ``_buf_lock``, then this lock. This thread never holds its lock while it touches an executor.
    """

    def __init__(self):
        self._wake = threading.Condition(threading.Lock())
        self._heap: list = (
            []
        )  # (due, serial, executor), the earliest first; the serial keeps the executors from being compared
        self._serial = itertools.count()
        self._thread = None

    def add(self, executor, due: float):
        with self._wake:
            if self._thread is None or not self._thread.is_alive():
                thread = threading.Thread(
                    target=self._run, name="arcadedb-async-linger-timer", daemon=True
                )
                thread.start()
                self._thread = thread
            entry = (due, next(self._serial), executor)
            heapq.heappush(self._heap, entry)
            if self._heap[0] is entry:  # the new earliest: the thread sleeps too long
                self._wake.notify()

    def _run(self):
        while True:
            with self._wake:
                while True:
                    if not self._heap:
                        self._wake.wait()
                        continue
                    left = self._heap[0][0] - time.monotonic()
                    if left > 0:
                        self._wake.wait(left)
                        continue
                    due, _, executor = heapq.heappop(self._heap)
                    break
            if executor._linger_pending(due):
                try:
                    threading.Thread(
                        target=executor._linger_fire,
                        args=(due,),
                        name="arcadedb-async-linger",
                        daemon=True,
                    ).start()
                except (
                    RuntimeError
                ):  # no thread to be had: hand over here, a delay for the others is better than a batch that stays
                    executor._linger_fire(due)
            executor = (
                None  # an executor that is dropped is not kept alive by this frame
            )


_linger = _Linger()


def _linger_after_fork():
    """A forked child has none of the threads of its parent, and the lock of ``_linger`` may be held by one of them: start afresh."""
    global _linger
    _linger = _Linger()


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_linger_after_fork)


class NativeAsyncExecutor:
    """The database's async executor (one per database) with the JPype wrapper's names; callbacks run on the engine's writer
    threads and take the GIL, as the JPype proxies do."""

    def __init__(self, database):
        self._db = database
        self._closed = False
        self._owner = database
        # the ids (extras._callbacks) of the calls that are queued: wait_completion releases the ones that were queued before it
        # started, close releases all of them. on_ok and on_error are executor-wide, so they keep one id each until close.
        self._cb_ids: list = []
        self._on_ok_id = 0
        self._on_error_id = 0
        self._cb_lock = (
            threading.Lock()
        )  # guards the three above; never held across a call into the library
        # the records of create_record that are not handed to the library yet: (properties, callback id, error callback id, the
        # caller's error callback), all of one type and kind (_buf_key). _buf_lock is held while the buffer is handed over, so a
        # flush point that returns has seen every create_record that returned before it.
        self._buf: list = []
        self._buf_key = None
        self._buf_lock = threading.RLock()
        # the linger thread of the process (_Linger) hands a batch over when its first record has waited _ASYNC_LINGER (_linger_due,
        # set with the first record of each batch); a failure it meets is kept and raised by the next call that hands records over
        self._linger_due = 0.0
        self._linger_stop = False
        self._linger_error = None
        self._direct = 0  # the records that went one op each (see _ASYNC_DIRECT)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def is_closed(self) -> bool:
        return self._closed

    def _op(self, op: str, **args) -> dict:
        self._flush()  # every call on the executor goes after the records that were handed to create_record before it
        return self._op_raw(op, **args)

    def _op_raw(self, op: str, **args) -> dict:
        return _call(
            "Async executor failed",
            "arcadedbpy_async",
            self._db._h,
            lib.b(op),
            lib.b(_enc(args)),
        )

    def _settings(self) -> dict:
        return self._op("get")

    def _set(self, key, value):
        self._op("set", key=key, value=value)
        return self

    # configuration
    def set_parallel_level(self, level: int):
        if level < 1:
            raise ValueError("parallel_level must be at least 1")
        return self._set("parallel", level)

    def set_commit_every(self, count: int):
        if count < 1:
            raise ValueError(
                f"commit_every must be >= 1 (got {count}); the async executor always commits in batches"
            )
        return self._set("commit_every", count)

    def set_transaction_use_wal(self, use_wal: bool):
        return self._set("wal", bool(use_wal))

    def set_transaction_sync(self, sync_mode: str):
        valid = {"no": "NO", "yes_nometadata": "YES_NOMETADATA", "yes_full": "YES_FULL"}
        if sync_mode not in valid:
            raise ValueError(f"sync_mode must be one of {set(valid)}, got {sync_mode}")
        return self._set("sync", valid[sync_mode])

    def set_back_pressure(self, percentage: int):
        if percentage < 0 or percentage > 100:
            raise ValueError("back_pressure must be between 0 and 100")
        return self._set("back_pressure", percentage)

    def get_parallel_level(self) -> int:
        return int(self._settings()["parallel"])

    def get_back_pressure(self) -> int:
        return int(self._settings()["back_pressure"])

    def get_commit_every(self) -> int:
        return int(self._settings()["commit_every"])

    def is_transaction_use_wal(self) -> bool:
        return bool(self._settings()["wal"])

    def get_transaction_sync(self) -> str:
        return self._settings()["sync"].lower()

    def get_thread_count(self) -> int:
        return int(self._settings()["threads"])

    def is_processing(self) -> bool:
        return bool(self._settings()["processing"])

    def is_pending(self) -> bool:
        return self.is_processing()

    def kill(self):
        self._op("kill")

    # work
    def _queue(self, op: str, **args):
        """Queue an async call whose callbacks (``cb``, ``ok``, ``err``) are already registered.

        The library keeps those ids until the writers have run the call, which only ``wait_completion`` and ``close`` know. So a
        call that was queued puts its ids on the list that they release, and a call that the library refuses gives them back
        at once, as no callback of it will ever run. The ids go on the list after the call is queued, not before, so the list
        holds only calls that ``wait_completion`` can wait for.
        """
        ids = [args[k] for k in ("cb", "ok", "err") if args.get(k)]
        try:
            self._op(op, **args)
        except BaseException:
            for cid in ids:
                _forget(cid)
            raise
        with self._cb_lock:
            self._cb_ids.extend(ids)

    def _record_callback(self, callback, kind="d"):
        from .records import _wrap_dict

        def handler(message):
            callback(_wrap_dict(self._db, message["rec"], kind))

        return _register(handler)

    def _error_callback(self, callback):
        return _register(lambda message: callback(_error_from(message)))

    def create_record(self, document, callback=None, error_callback=None):
        """Queue ``document`` for an async writer; ``callback(record)`` runs on the writer once it is stored, ``error_callback(error)``
        when the engine refuses it.

        The first ``_ASYNC_DIRECT`` (128) records of an executor go one op each, exactly as in 26.11.1.post3 (an executor that creates a few
        records pays nothing for collecting). From the next record on the records of one type and kind are collected (a copy of their properties, so a document that the caller changes or reuses
        afterwards is stored as it was at this call) and cross the library boundary ``_ASYNC_BATCH`` at a time, as one columnar frame with the callback ids of each record (not one JSON op per record) when at least ``_ASYNC_FRAME_MIN`` (64)
        of them are handed over together, else one op each as in post3. Every other call on the executor (``wait_completion``,
        ``is_processing``, ``query``, ``command``, ``kill``, ``close``, ...) hands the collected records over first, so the engine
        queue keeps the order of the calls and a record is never held back from a ``wait_completion`` that follows its call. A thread
        that the process shares between its executors (``_Linger``) hands a batch over when its first record has waited ``_ASYNC_LINGER`` (50 ms), so a caller that waits for a
        callback or reads after a pause, with no other call, is not kept waiting; a failure that thread meets is raised by the next
        call that hands records over. Records
        whose shape the frame cannot carry (different keys, nested values, numpy scalars, mixed-type columns, integers beyond 64 bits)
        and a batch of one cross as the per-record op they always did. A record that the library refuses before it is queued (the frame is checked
        before the first record is handed over; a record that cannot be built) reaches its own ``error_callback`` when one was given,
        else it is raised by the call that hands the batch over, after the records around it were handed over.
        """
        kind = "v" if hasattr(document, "get_out_edges") else "d"
        if self._closed or self._direct < _ASYNC_DIRECT:
            self._direct += 1
            self._queue_record(
                document._type, kind, document._props, callback, error_callback
            )
            return
        cb = self._record_callback(callback, kind) if callback is not None else 0
        err = self._error_callback(error_callback) if error_callback is not None else 0
        entry = (_snapshot(document._props), cb, err, error_callback)
        key = (document._type, kind)
        with self._buf_lock:
            if self._buf and self._buf_key != key:
                self._flush()
            self._buf_key = key
            self._buf.append(entry)
            if len(self._buf) >= _ASYNC_BATCH:
                self._flush()
            elif (
                len(self._buf) == 1
            ):  # the first record of a batch: its hand-over is due after the linger time
                self._start_linger()

    def _start_linger(self):
        """Under ``_buf_lock``: the batch that has just got its first record is handed over at the latest after ``_ASYNC_LINGER``."""
        self._linger_due = time.monotonic() + _ASYNC_LINGER
        _linger.add(self, self._linger_due)

    def _linger_pending(self, due):
        """Without the lock, for the thread of the process: is the batch that was registered with ``due`` still waiting? A false answer
        is final (the batch was handed over, a later batch has its own entry, or the executor is closed); a true one is checked again
        under the lock by :meth:`_linger_fire`."""
        return self._linger_due == due and bool(self._buf) and not self._linger_stop

    def _linger_fire(self, due):
        """The hand-over of the batch that was registered with ``due``, on a thread of its own (see :class:`_Linger`)."""
        with self._buf_lock:
            if self._linger_stop or not self._buf or self._linger_due != due:
                return
            try:
                self._flush_buffer()
            except (
                BaseException
            ) as e:  # no caller to raise it to: the next call that hands records over raises it
                self._linger_error = e

    def _stop_linger(self):
        with self._buf_lock:
            self._linger_stop = True

    def _queue_record(self, type_name, kind, props, callback, error_callback):
        cb = self._record_callback(callback, kind) if callback is not None else 0
        err = self._error_callback(error_callback) if error_callback is not None else 0
        self._queue(
            "create_record", type=type_name, kind=kind, props=props, cb=cb, err=err
        )

    def _flush(self):
        """Hand the collected ``create_record`` calls to the library, in order, and raise what the linger thread's hand-over met."""
        if not self._buf and self._linger_error is None:
            return
        with self._buf_lock:
            self._flush_buffer()
            error, self._linger_error = self._linger_error, None
            if error is not None:
                raise error

    def _flush_buffer(self):
        """Hand the collected ``create_record`` calls to the library, in order; see :meth:`create_record`."""
        if not self._buf:
            return
        with self._buf_lock:
            batch, self._buf = self._buf, []
            if not batch:
                return
            type_name, kind = self._buf_key
            problems = []
            state = [0]  # the records of the batch that are handed over or failed
            try:
                while state[0] < len(batch):
                    error = self._hand(type_name, kind, batch, state)
                    if error is None:
                        continue
                    failed = batch[state[0]]
                    state[0] += 1
                    _forget(
                        failed[1]
                    )  # no callback of a record that was not queued will ever run
                    _forget(failed[2])
                    if failed[3] is None:
                        problems.append(error)
                        continue
                    try:
                        failed[3](error)
                    except (
                        Exception
                    ):  # the batch goes on, as an async writer goes on after a failing handler
                        logging.getLogger(__name__).exception(
                            "the error callback of an async create_record failed"
                        )
            except BaseException:
                for entry in batch[state[0] :]:
                    _forget(entry[1])
                    _forget(entry[2])
                raise
            if problems:
                raise problems[0]

    def _remember(self, entries):
        with self._cb_lock:
            for entry in entries:
                self._cb_ids.extend(i for i in (entry[1], entry[2]) if i)

    def _hand(self, type_name, kind, batch, state):
        """Hand ``batch[state[0]:]`` over until one record is refused; returns that record's error, or None when all went.

        ``state[0]`` is the index of the first record that is neither handed over nor failed, updated as records go, so that a
        caller that sees an exception (an interrupt) knows which records the engine holds.
        """
        part = batch[state[0] :]
        if len(part) > 1 and len(part) >= _ASYNC_FRAME_MIN and bulk._usable():
            reply = self._send_frame(type_name, kind, part)
            if reply is not None:
                handed = int(reply["n"])
                self._remember(part[:handed])
                state[0] += handed
                return None if reply.get("err") is None else _error_from(reply)
        # one op per record: fewer than _ASYNC_FRAME_MIN records (a frame of one is not cheaper, a small one does not repay its fixed cost) or a shape the frame cannot carry
        for entry in part:
            try:
                self._op_raw(
                    "create_record",
                    type=type_name,
                    kind=kind,
                    props=entry[0],
                    cb=entry[1],
                    err=entry[2],
                )
            except ArcadeDBError as e:
                return e
            self._remember([entry])
            state[0] += 1
        return None

    def _send_frame(self, type_name, kind, part):
        """The records of ``part`` as one columnar frame (``arcadedbpy_async_bin``, op ``create_records``), or None when a column
        cannot be sent that way. The reply says how many records the library handed over and, when it stopped, the error of the next one.
        """
        columns = columnar.rows_to_columns([entry[0] for entry in part])
        if columns is None:
            return None
        packed = columnar.pack(columns, columnar.Declared(self._db, type_name))
        if packed is None:
            return None
        rows, cols = packed
        if rows != len(part):
            return None
        spec = columnar.spec_of(cols)
        header = {
            "type": type_name,
            "kind": kind,
            "n": rows,
            "commit": 0,
            "cols": [[c.name, c.kind, c.dim] for c in cols],
            "cbs": [entry[1] for entry in part],
            "errs": [entry[2] for entry in part],
        }
        return _call(
            "Async executor failed",
            "arcadedbpy_async_bin",
            self._db._h,
            b"create_records",
            lib.b(_enc(header)),
            spec,  # `cols` holds the arrays that the addresses point into until the call returns
            len(spec),
        )

    def _statement(self, op, language, text, callback, args, params, error_callback):
        from .database import NativeResultSet

        args = tuple(args or ())
        if args and params:
            raise ValueError("Use either positional args or named params, not both")
        if params:
            values = dict(params)
        elif args:
            values = (
                dict(args[0])
                if len(args) == 1 and isinstance(args[0], Mapping)
                else list(args)
            )
        else:
            values = None
        cb = 0
        if callback is not None:

            def on_result(message):
                # the JPype wrapper calls the callback once per row of the completed statement
                for row in NativeResultSet(self._db, message["reply"]):
                    callback(row)

            cb = _register(on_result)
        err = self._error_callback(error_callback) if error_callback is not None else 0
        self._queue(op, lang=language, text=text, params=values, cb=cb, err=err)

    def query(
        self, language, query_text, callback, args=None, error_callback=None, **params
    ):
        self._statement(
            "query", language, query_text, callback, args, params, error_callback
        )

    def command(
        self,
        language,
        command_text,
        callback=None,
        args=None,
        error_callback=None,
        **params,
    ):
        self._statement(
            "command", language, command_text, callback, args, params, error_callback
        )

    def append_samples(
        self, type_name, timestamps, *column_values, primitive: bool = False
    ):
        """Columnar bulk append into a TIMESERIES type, the same call as on the JVM build.

        Columns follow the type's declaration order (tags first, then fields); call wait_completion() before reading the samples back.

        What to pass to get the fast path: NumPy arrays, not lists. A one-dimensional, non-empty int, uint (uint64 only inside the int64
        range) or bool array, or a datetime64[ns] array without NaT, as the timestamps, and an int, uint, bool or float array (float32 and
        float64; not long double) as a numeric column, each of the length of the timestamps, cross by address, with no JSON text (an array
        that is not already contiguous int64 or float64 is converted first, which copies it). A list, a tuple, an ndarray subclass, a 2-D
        or empty array, a float array as timestamps, another datetime64 unit, a string or tag column and a column of another length keep
        the text path, which stores the same values. One call can mix both.
        ARCADEDB_NATIVE_TS_BIN=0 turns the address path off.

        Measured on this package (laptop A/B, 2,000,000 points of 100 hosts in chunks of 100,000: an int64 timestamp array, a list of host
        names and three float64 arrays; whole ingest in seconds including wait_completion(), new build over old, below 1 is faster):
        0.370 (95% interval 0.362 to 0.390, median of 11 clean paired runs). The figure is for that shape.
        """

        self._flush()  # the address-table call below does not go through _op

        def plain(values):
            kind = getattr(getattr(values, "dtype", None), "kind", None)
            if (
                kind == "b"
            ):  # a numpy bool array is a 0/1 numeric column (a list of bools is not: the engine refuses it)
                values = values.astype("int64")
            return values.tolist() if hasattr(values, "tolist") else list(values)

        # numpy int and float columns (and an integer timestamp array) cross by address, the rest as the JSON text they always had
        ts_array = sample_array(timestamps, True) if lib.TS_BIN else None
        if ts_array is not None:
            stamps, count = None, len(ts_array)
        else:
            stamps = [int(t) for t in plain(timestamps)]
            count = len(stamps)
        if primitive:
            # the engine's primitive TimeSeriesBatch is a JVM-boundary optimisation (no boxing per value); here the columns
            # take the same path as without it, with the primitive path's length check
            for index, values in enumerate(column_values):
                if len(values) != count:
                    raise ValueError(
                        f"column {index} has {len(values)} values for {count} timestamps"
                    )
        arrays = []
        if lib.TS_BIN:
            for values in column_values:
                array = sample_array(values)
                # a column of another length stays text: the engine pads or cuts it as it always did
                arrays.append(
                    array if array is not None and len(array) == count else None
                )
        if ts_array is None and not any(a is not None for a in arrays):
            self._op(
                "append_samples",
                type=type_name,
                ts=stamps,
                cols=[plain(c) for c in column_values],
            )
            return
        # the address table: per slot (0 the timestamps, 1 + i the column i) the data address and the element count of an array that
        # stays alive until the call returns; a column that is text has no entry (zeros) and its values are in the JSON
        table = _np.zeros(2 * (1 + len(column_values)), dtype=_np.int64)
        if ts_array is not None:
            table[0], table[1] = ts_array.ctypes.data, count
        cols = []
        for index, (values, array) in enumerate(zip(column_values, arrays)):
            if array is None:
                cols.append(plain(values))
            else:
                table[2 * (index + 1)], table[2 * (index + 1) + 1] = (
                    array.ctypes.data,
                    count,
                )
                cols.append("d" if array.dtype.kind == "f" else "q")
        _call(
            "Async executor failed",
            "arcadedbpy_async_bin",
            self._db._h,
            lib.b("append_samples"),
            lib.b(
                _enc(
                    {
                        "type": type_name,
                        "n": count,
                        "ts": "q" if stamps is None else stamps,
                        "cols": cols,
                    }
                )
            ),
            table.ctypes.data,
            len(table),
        )

    def _edge_callback(self, callback):
        """The handler of an edge-created event: ``callback(edge, created_source, created_destination)``."""
        from .records import _wrap_dict

        def handler(message):
            callback(
                _wrap_dict(self._db, message["edge"], "e"),
                bool(message["src"]),
                bool(message["dst"]),
            )

        return _register(handler)

    def new_edge(
        self,
        source_vertex,
        edge_type: str,
        destination_vertex_or_rid,
        light: bool = False,
        callback=None,
        **properties,
    ):
        src, dst = _rid_of(source_vertex), _rid_of(destination_vertex_or_rid)
        cb = self._edge_callback(callback) if callback is not None else 0
        self._queue(
            "new_edge",
            src=src,
            type=edge_type,
            dst=dst,
            light=bool(light),
            props=properties,
            cb=cb,
        )

    def new_edge_by_keys(
        self,
        source_vertex_type: str,
        source_key_names,
        source_key_values,
        destination_vertex_type: str,
        destination_key_names,
        destination_key_values,
        create_vertex_if_not_exist: bool,
        edge_type: str,
        bidirectional: bool,
        light: bool,
        callback=None,
        **properties,
    ):
        def listed(names, values, what):
            if isinstance(names, str):
                names = [names]
                values = list(values) if isinstance(values, (list, tuple)) else [values]
            names, values = list(names), list(values)
            if len(names) != len(values):
                raise ValueError(
                    f"{what}_key_names and {what}_key_values must have same size"
                )
            return names, values

        src_names, src_values = listed(source_key_names, source_key_values, "source")
        dst_names, dst_values = listed(
            destination_key_names, destination_key_values, "destination"
        )
        cb = self._edge_callback(callback) if callback is not None else 0
        self._queue(
            "new_edge_by_keys",
            src_type=source_vertex_type,
            src_names=src_names,
            src_values=src_values,
            dst_type=destination_vertex_type,
            dst_names=dst_names,
            dst_values=dst_values,
            create=bool(create_vertex_if_not_exist),
            type=edge_type,
            bidirectional=bool(bidirectional),
            light=bool(light),
            props=properties,
            cb=cb,
        )

    def scan_type(
        self,
        type_name: str,
        callback,
        polymorphic: bool = True,
        error_callback=None,
    ):
        """Scan every record of a type on the writer threads: ``callback(record) -> bool`` (False stops the scan; None goes on)."""
        from .records import _wrap_dict

        def on_record(message):
            result = callback(_wrap_dict(self._db, message["rec"], "d"))
            return {"v": True if result is None else bool(result)}

        cb = _register(on_record)
        err = 0
        if error_callback is not None:

            def on_error(message):
                result = error_callback(
                    message.get("rid"), _error_from({"err": message.get("err")})
                )
                return {"v": True if result is None else bool(result)}

            err = _register(on_error)
        self._queue(
            "scan_type", type=type_name, polymorphic=bool(polymorphic), cb=cb, err=err
        )

    def transaction(
        self,
        tx_block: Callable[[], None],
        retries: Optional[int] = None,
        ok_callback: Optional[Callable[[], None]] = None,
        error_callback: Optional[Callable[[Exception], None]] = None,
        slot: Optional[int] = None,
    ):
        """Run ``tx_block`` on an async writer inside a transaction (the engine begins it and commits or rolls it back, retrying a conflict ``retries`` times)."""

        def run(message):
            tx_block()
            # the engine commits only on this reply: no reply (a callback that failed before it wrote) rolls back
            return {"ok": True}

        args = {"cb": _register(run)}
        if retries is not None:
            args["retries"] = int(retries)
        if ok_callback is not None:
            args["ok"] = _register(lambda message: ok_callback())
        if error_callback is not None:
            args["err"] = self._error_callback(error_callback)
        # a retry calls the block again, so the callbacks live until the executor has finished its work (wait_completion, close)
        if slot is not None:
            args["slot"] = int(slot)
        self._queue("transaction", **args)

    def _release_callbacks(self, ids=None):
        """Forget the callbacks of calls that have finished (``ids``), or all that the executor holds (on close)."""
        if ids is None:
            with self._cb_lock:
                ids, self._cb_ids = self._cb_ids, []
                ids += [self._on_ok_id, self._on_error_id]
                self._on_ok_id = self._on_error_id = 0
        for cid in ids:
            _forget(cid)

    def wait_completion(self, timeout_ms: Optional[int] = None):
        if timeout_ms is not None and timeout_ms < 0:
            raise ValueError(f"timeout_ms must be None or >= 0, got {timeout_ms}")
        self._flush()  # first, so that the ids of the collected records are among the ones this call releases
        # the calls queued so far: a call that another thread queues while this one waits keeps its callbacks
        with self._cb_lock:
            finished, self._cb_ids = self._cb_ids, []
        try:
            if timeout_ms is None:
                self._op("wait")
            elif timeout_ms == 0:
                if self.is_processing():
                    raise TimeoutError("Async operations have not completed (0ms poll)")
            elif not self._op("wait", timeout_ms=timeout_ms)["done"]:
                raise TimeoutError(
                    f"Async operations did not complete within {timeout_ms}ms"
                )
        except BaseException:
            with self._cb_lock:  # still pending: the callbacks may still run
                self._cb_ids[:0] = finished
            raise
        self._release_callbacks(finished)

    def _set_handler(self, op: str, slot: str, cid: int):
        """Install an executor-wide handler; it replaces the earlier one, whose id goes back."""
        try:
            self._op(op, cb=cid)
        except BaseException:
            _forget(cid)
            raise
        with self._cb_lock:
            replaced = getattr(self, slot)
            setattr(self, slot, cid)
        _forget(replaced)

    def on_ok(self, callback: Callable[[], None]):
        self._set_handler("on_ok", "_on_ok_id", _register(lambda message: callback()))
        return self

    def on_error(self, callback: Callable[[Exception], None]):
        self._set_handler("on_error", "_on_error_id", self._error_callback(callback))
        return self

    def close(self):
        if self._closed:
            return
        pending = None
        try:
            try:
                self._flush()
            except BaseException as e:  # the engine's executor is closed all the same
                pending = e
            self._op_raw("close")
            if pending is not None:
                raise pending
        finally:
            self._closed = True
            self._stop_linger()
            self._release_callbacks()
            owner, self._owner = self._owner, None
            if owner is not None:
                owner._discard_async_executor(self)


def insert_parallel(database, type_name: str, rows, narrow: bool = False) -> dict:
    """Hand ``rows`` (a list of dicts) to the async writers; returns the failure token for :func:`failures`. ``narrow``
    (insert_many): a whole number that fits an int is stored as an Integer.
    """
    return _call(
        "Failed to bulk-insert",
        "arcadedbpy_async",
        database._h,
        b"insert_parallel",
        lib.b(_enc({"type": type_name, "rows": rows, "narrow": narrow})),
    )


def failure_token(database) -> int:
    """A new failure token for one parallel load: the caller makes it before the load, hands its id to the load and reads it with
    :func:`failures` after the final wait, so it holds the id whatever happens to the load (an interrupt included).
    """
    return _call(
        "Failed to make a failure token",
        "arcadedbpy_async",
        database._h,
        b"token",
        lib.b(_enc({})),
    )["fid"]


def failures(database, token: int) -> dict:
    return _call(
        "Failed to read the parallel writers",
        "arcadedbpy_async",
        database._h,
        b"failures",
        lib.b(_enc({"fid": token})),
    )


# -------------------------------------------------------------------------------------------------------- settings


def db_set(database, op: str, value: str = "") -> dict:
    return _call(
        f"Failed to set {op}", "arcadedbpy_dbset", database._h, lib.b(op), lib.b(value)
    )


# -------------------------------------------------------------------------------------------------------- import / export


def import_documents(database, settings: dict) -> Optional[dict]:
    from ..importer import _stringify_import_setting

    text = json.dumps({k: _stringify_import_setting(v) for k, v in settings.items()})
    return _call("Failed to import", "arcadedbpy_import", database._h, lib.b(text))[
        "stats"
    ]


def run_import(database, settings: dict, parallel, commit_every, wal) -> Optional[dict]:
    """The importer with the async executor's settings overridden for the run and restored after it (as the JPype path does)."""
    executor = database._async()
    saved = executor._settings()
    saved_ryw = database.is_read_your_writes()
    try:
        database.set_read_your_writes(False)
        if parallel is not None:
            executor.set_parallel_level(parallel)
        if commit_every is not None:
            executor.set_commit_every(commit_every)
        if wal is not None:
            executor.set_transaction_use_wal(wal)
        return import_documents(database, settings)
    finally:
        try:
            executor.wait_completion()
        finally:
            database.set_read_your_writes(saved_ryw)
            executor._set("parallel", saved["parallel"])
            executor._set("commit_every", saved["commit_every"])
            executor._set("wal", saved["wal"])


def export_database(
    database, path: str, fmt: str, overwrite: bool, settings: dict
) -> dict:
    return _call(
        "Database export failed",
        "arcadedbpy_export",
        database._h,
        lib.b(path),
        lib.b(fmt),
        1 if overwrite else 0,
        lib.b(json.dumps(settings)),
    )["stats"]


# -------------------------------------------------------------------------------------------------------- Python functions in SQL and record events

_MAX_LONG = 2**63


def _check_result(value) -> None:
    """A function result the engine can carry: an int past a Java long is an OverflowError, as on the JPype path."""
    t = type(value)
    if t is int:
        if not -_MAX_LONG <= value < _MAX_LONG:
            raise OverflowError("Python int too large to convert to Java long")
    elif t is list or t is tuple:
        for item in value:
            _check_result(item)
    elif t is dict:
        for item in value.values():
            _check_result(item)


def _record_or_value(database, value):
    """A record the engine sent as a dict with ``@rid``, ``@type`` and ``@cat`` becomes a Document, Vertex or Edge."""
    if type(value) is dict and "@type" in value and "@cat" in value:
        from .records import _wrap_dict

        return _wrap_dict(database, value)
    return value


def _function_handler(fn: Callable, database_ref) -> Callable:
    def handler(message):
        database = database_ref()
        result = fn(*[_record_or_value(database, a) for a in message.get("args", [])])
        _check_result(result)
        return {"v": result}

    return handler


_veto = threading.local()


def veto_count() -> int:
    """How many ``before_*`` callbacks vetoed a change on this thread so far (``save`` tells a veto from a failure by it)."""
    return getattr(_veto, "count", 0)


def _event_handler(event: str, fn: Callable, database_ref) -> Callable:
    is_before = event.startswith("before_")

    def handler(message):
        from .records import _wrap_dict

        result = fn(_wrap_dict(database_ref(), message["rec"]))
        vetoed = is_before and result is False
        if vetoed:
            _veto.count = veto_count() + 1
        return {"v": not vetoed}

    return handler


class NativeEventHandle(_BaseEventHandle):
    """A registered record event callback; ``remove()`` stops it (also a context manager, as on the JPype backend)."""

    def __init__(self, registrations, event, type_name, handle, cid):
        super().__init__(None, event, type_name, handle, None)
        self._registrations = registrations
        self._cid = cid

    def remove(self) -> None:
        if not self._active:
            return
        self._active = False
        self._registrations._events.discard(self)
        try:
            _call(
                f"Failed to remove '{self.event}' callback",
                "arcadedbpy_cb",
                lib.b("ev_remove"),
                lib.b(json.dumps({"h": self._java_handle})),
            )
        finally:
            _forget(self._cid)


class Registrations:
    """The Python functions and event callbacks one ``NativeDatabase`` registered, to remove them when it closes.

    The engine keeps functions for the whole process, so each database removes its own; the checks and the replies are those
    of the JPype backend (``arcadedb.callbacks``), the engine side is ``arcadedbpy_cb`` in ``NativeExtras.java``.
    """

    def __init__(self, database):
        # weak: the callbacks hold the database only for wrapping records, and the registry must not keep it alive
        self._database_ref = weakref.ref(database)
        self._h = database._h
        self._functions: dict = {}  # lower-case name -> (engine handle, callback id)
        self._events: set = set()

    def _cb(self, prefix: str, op: str, **args) -> dict:
        reply = _call(prefix, "arcadedbpy_cb", lib.b(op), lib.b(json.dumps(args)))
        if "refused" in reply:
            raise ArcadeDBError(reply["refused"])
        return reply

    def register_function(
        self, name, fn, min_args, max_args, deterministic, replace
    ) -> None:
        min_args, max_args = check_function(name, fn, min_args, max_args)
        cid = _register(_function_handler(fn, self._database_ref))
        try:
            reply = self._cb(
                f"Failed to register function '{name}'",
                "fn_register",
                name=name,
                cb=cid,
                min=min_args,
                max=min(max_args, 2**31 - 1),
                det=bool(deterministic),
                replace=bool(replace),
            )
        except BaseException:
            _forget(cid)
            raise
        _forget(reply.get("dropped"))  # the function this one replaced
        self._functions[name.lower()] = (reply["h"], cid)

    def unregister_function(self, name: str) -> None:
        entry = self._functions.pop(str(name).lower(), None)
        if entry is None:
            raise ArcadeDBError(
                f"No Python function '{name}' is registered through this database"
            )
        try:
            self._cb(f"Failed to unregister '{name}'", "fn_unregister", h=entry[0])
        finally:
            _forget(entry[1])

    def on(self, event: str, fn: Callable, type_name: Optional[str]):
        check_event(event, fn)
        cid = _register(_event_handler(event, fn, self._database_ref))
        try:
            reply = self._cb(
                f"Failed to register '{event}' callback",
                "ev_register",
                db=self._h,
                type=type_name,
                event=event,
                cb=cid,
            )
        except BaseException:
            _forget(cid)
            raise
        handle = NativeEventHandle(self, event, type_name, reply["h"], cid)
        self._events.add(handle)
        return handle

    def clear(self) -> None:
        """Remove everything this database registered (called when it closes); a failure here must not stop the close."""
        functions, self._functions = self._functions, {}
        events, self._events = self._events, set()
        for handle, cid in functions.values():
            try:
                self._cb("", "fn_unregister", h=handle)
            except Exception:  # nosec B110 - the library may be shutting down
                pass
            _forget(cid)
        for event in events:
            try:
                event.remove()
            except Exception:  # nosec B110
                pass
