"""Prototype: a ctypes backend on ArcadeData/libarcadedb (ABI version 1, header ``include/arcadedb.h``).

Opt-in and standalone, and kept out of the package (no wheel carries it): nothing there imports this module, and it imports nothing from the package, so it can be tried on its own
(ArcadeData/arcadedb-python#656). Point ``ARCADEDB_LIBARCADEDB`` at the unpacked release (the directory that holds ``lib/``, or the ``lib``
directory, or ``libarcadedb.so`` itself) and call :func:`open_database`.

Covered: open and close (create, read-only), query and command with typed parameters, explicit transactions, results as Python values
(the same types as the native wheel: int, float, str, bytes, bool, Decimal, date, datetime, time, timedelta, lists, dicts, RID text),
record rows (document, vertex, edge) with their RID, type and edge ends, and errors with the engine's category.
The mapping and what is missing are in ``docs/libarcadedb-gap.md``.
"""

import array
import atexit
import calendar
import ctypes
import datetime
import json
import os
import sys
import threading
from decimal import Decimal
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

ABI_VERSION = 1
OPEN_CREATE = 1
OPEN_READ_ONLY = 2

(
    KIND_NULL,
    KIND_BOOL,
    KIND_INT,
    KIND_FLOAT,
    KIND_DECIMAL,
    KIND_STRING,
    KIND_BYTES,
    KIND_DATE,
    KIND_DATETIME,
    KIND_TIME,
    KIND_DURATION,
    KIND_RID,
    KIND_RECORD,
    KIND_LIST,
    KIND_MAP,
    KIND_VECTOR,
    KIND_OTHER,
) = range(17)
RECORD_KINDS = {0: "document", 1: "vertex", 2: "edge"}

_ENV = "ARCADEDB_LIBARCADEDB"
_lib = None
_lib_lock = threading.Lock()
_open_databases = set()


class LibArcadeDBError(Exception):
    """An error of libarcadedb. ``category`` is the engine's (RETRY, DUPLICATED_KEY, PARSING, ARGUMENT, ...), ``retryable`` is true for RETRY."""

    def __init__(self, message, category="INTERNAL", retryable=False, exception=""):
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.exception = exception


class RID:
    """A record id passed as a parameter (a plain ``str`` stays a string)."""

    __slots__ = ("bucket", "position")

    def __init__(self, bucket, position=None):
        if position is None:  # "#12:34"
            bucket, position = (int(x) for x in str(bucket).lstrip("#").split(":"))
        self.bucket, self.position = int(bucket), int(position)

    def __str__(self):
        return f"#{self.bucket}:{self.position}"

    __repr__ = __str__

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))


class Vector:
    """A float32 embedding passed as a parameter (a plain list of floats is a list)."""

    __slots__ = ("values",)

    def __init__(self, values):
        self.values = array.array("f", values)


def _library_file(spec):
    p = Path(spec)
    names = {"linux": "libarcadedb.so", "darwin": "libarcadedb.dylib"}
    name = names.get(sys.platform, "libarcadedb.dll")
    for candidate in (p, p / name, p / "lib" / name, p / "bin" / name):
        if candidate.is_file():
            return candidate
    return None


def library_available():
    """True when ``ARCADEDB_LIBARCADEDB`` names a library that exists."""
    spec = os.environ.get(_ENV)
    return bool(spec) and _library_file(spec) is not None


def _load():
    global _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        spec = os.environ.get(_ENV)
        path = _library_file(spec) if spec else None
        if path is None:
            raise LibArcadeDBError(
                f"libarcadedb not found: set {_ENV} to the unpacked release directory"
            )
        lib = ctypes.CDLL(str(path))
        V, S, U, L = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int64
        E = ctypes.POINTER(ctypes.c_void_p)  # char **error_json
        i32, u8, f64 = ctypes.c_int32, ctypes.c_uint8, ctypes.c_double
        p = ctypes.POINTER
        sigs = {
            "arcadedb_abi_version": ([], ctypes.c_int),
            "arcadedb_free_string": ([V], None),
            "arcadedb_shutdown": ([], None),
            "arcadedb_thread_release": ([], None),
            "arcadedb_database_open": ([S, ctypes.c_int, p(U), E], ctypes.c_int),
            "arcadedb_database_close": ([U, E], ctypes.c_int),
            "arcadedb_session_open": ([U, p(U), E], ctypes.c_int),
            "arcadedb_session_close": ([U, E], ctypes.c_int),
            "arcadedb_begin": ([U, E], ctypes.c_int),
            "arcadedb_commit": ([U, E], ctypes.c_int),
            "arcadedb_rollback": ([U, E], ctypes.c_int),
            "arcadedb_query": ([U, S, S, U, p(U), E], ctypes.c_int),
            "arcadedb_command": ([U, S, S, U, p(U), E], ctypes.c_int),
            "arcadedb_result_next": ([U, p(U), E], ctypes.c_int),
            "arcadedb_result_close": ([U], None),
            "arcadedb_value_kind": ([U], ctypes.c_int),
            "arcadedb_value_bool": ([U, p(u8), E], ctypes.c_int),
            "arcadedb_value_int": ([U, p(L), E], ctypes.c_int),
            "arcadedb_value_float": ([U, p(f64), E], ctypes.c_int),
            "arcadedb_value_string": ([U, p(ctypes.c_size_t)], V),
            "arcadedb_value_bytes": ([U, p(ctypes.c_size_t)], V),
            "arcadedb_value_date": ([U, p(i32), p(i32), p(i32), E], ctypes.c_int),
            "arcadedb_value_datetime": (
                [U, p(L), p(i32), p(i32), p(u8), E],
                ctypes.c_int,
            ),
            "arcadedb_value_zone": ([U], S),
            "arcadedb_value_time": ([U, p(L), p(i32), p(u8), E], ctypes.c_int),
            "arcadedb_value_duration": ([U, p(L), p(i32), E], ctypes.c_int),
            "arcadedb_value_rid": ([U, p(i32), p(L), E], ctypes.c_int),
            "arcadedb_value_record_type": ([U], S),
            "arcadedb_value_record_kind": ([U], ctypes.c_int),
            "arcadedb_value_record_properties": ([U], U),
            "arcadedb_value_edge_out": ([U, p(i32), p(L), E], ctypes.c_int),
            "arcadedb_value_edge_in": ([U, p(i32), p(L), E], ctypes.c_int),
            "arcadedb_value_list_len": ([U], ctypes.c_size_t),
            "arcadedb_value_list_get": ([U, ctypes.c_size_t], U),
            "arcadedb_value_map_len": ([U], ctypes.c_size_t),
            "arcadedb_value_map_key": ([U, ctypes.c_size_t, p(ctypes.c_size_t)], V),
            "arcadedb_value_map_value": ([U, ctypes.c_size_t], U),
            "arcadedb_value_vector_dim": ([U], ctypes.c_size_t),
            "arcadedb_value_vector_copy": (
                [U, p(ctypes.c_float), ctypes.c_size_t, E],
                ctypes.c_int,
            ),
            "arcadedb_params_new": ([], U),
            "arcadedb_params_free": ([U], None),
            "arcadedb_params_put_null": ([U, S, E], ctypes.c_int),
            "arcadedb_params_put_bool": ([U, S, u8, E], ctypes.c_int),
            "arcadedb_params_put_int": ([U, S, L, E], ctypes.c_int),
            "arcadedb_params_put_float": ([U, S, f64, E], ctypes.c_int),
            "arcadedb_params_put_decimal": ([U, S, S, E], ctypes.c_int),
            "arcadedb_params_put_string": (
                [U, S, V, ctypes.c_size_t, E],
                ctypes.c_int,
            ),
            "arcadedb_params_put_bytes": ([U, S, V, ctypes.c_size_t, E], ctypes.c_int),
            "arcadedb_params_put_date": ([U, S, i32, i32, i32, E], ctypes.c_int),
            "arcadedb_params_put_datetime": (
                [U, S, L, i32, i32, u8, S, E],
                ctypes.c_int,
            ),
            "arcadedb_params_put_rid": ([U, S, i32, L, E], ctypes.c_int),
            "arcadedb_params_put_vector": (
                [U, S, p(ctypes.c_float), ctypes.c_size_t, E],
                ctypes.c_int,
            ),
            "arcadedb_params_put_list": ([U, S, p(U), E], ctypes.c_int),
            "arcadedb_params_put_map": ([U, S, p(U), E], ctypes.c_int),
        }
        for name, (argtypes, restype) in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
        version = lib.arcadedb_abi_version()
        if version != ABI_VERSION:
            raise LibArcadeDBError(
                f"libarcadedb ABI version {version}, this module speaks {ABI_VERSION}"
            )
        _lib = lib
        return lib


def _check(status, err):
    """Raise the error behind a non-zero status (``err`` is the ``c_void_p`` the call filled)."""
    if status == 0:
        return
    lib = _lib
    detail = {}
    if err.value:
        try:
            detail = json.loads(ctypes.string_at(err.value).decode("utf-8"))
        finally:
            lib.arcadedb_free_string(err.value)
    raise LibArcadeDBError(
        detail.get("message") or "libarcadedb call failed",
        detail.get("category", "INTERNAL"),
        bool(detail.get("retryable", False)),
        detail.get("exception", ""),
    )


def _call(name, *args):
    """Call a status function that takes a trailing ``error_json``."""
    err = ctypes.c_void_p()
    status = getattr(_lib, name)(*args, ctypes.byref(err))
    _check(status, err)


def _out(ctype, name, v, count=1):
    """Call a status accessor with ``count`` out-parameters of ``ctype``; return their values."""
    outs = [ctype() for _ in range(count)]
    _call(name, v, *[ctypes.byref(o) for o in outs])
    return [o.value for o in outs]


# ---------------------------------------------------------------- values


def _text(ptr, length):
    return ctypes.string_at(ptr, length.value).decode("utf-8") if ptr else ""


def _datetime(seconds, nanos, offset, has_offset, zone):
    base = datetime.datetime(1970, 1, 1) + datetime.timedelta(
        seconds=seconds, microseconds=nanos // 1000
    )
    if not has_offset:
        return base  # a local date-time: wall time, no zone
    if zone and ZoneInfo is not None:
        try:
            return base.replace(tzinfo=datetime.timezone.utc).astimezone(ZoneInfo(zone))
        except Exception:  # nosec B110 - unknown zone id: keep the offset
            pass
    return base.replace(tzinfo=datetime.timezone.utc).astimezone(
        datetime.timezone(datetime.timedelta(seconds=offset))
    )


def _decode(v, hide_meta=True):
    """The Python value of value handle ``v``. Valid only until the next row; everything is copied here."""
    lib = _lib
    kind = lib.arcadedb_value_kind(v)
    if kind == KIND_NULL:
        return None
    if kind == KIND_BOOL:
        return bool(_out(ctypes.c_uint8, "arcadedb_value_bool", v)[0])
    if kind == KIND_INT:
        return _out(ctypes.c_int64, "arcadedb_value_int", v)[0]
    if kind == KIND_FLOAT:
        return _out(ctypes.c_double, "arcadedb_value_float", v)[0]
    if kind in (KIND_DECIMAL, KIND_STRING, KIND_OTHER):
        n = ctypes.c_size_t()
        text = _text(lib.arcadedb_value_string(v, ctypes.byref(n)), n)
        return Decimal(text) if kind == KIND_DECIMAL else text
    if kind == KIND_BYTES:
        n = ctypes.c_size_t()
        ptr = lib.arcadedb_value_bytes(v, ctypes.byref(n))
        return ctypes.string_at(ptr, n.value) if ptr else b""
    if kind == KIND_DATE:
        y, m, d = _out(ctypes.c_int32, "arcadedb_value_date", v, 3)
        return datetime.date(y, m, d)
    if kind == KIND_DATETIME:
        sec = ctypes.c_int64()
        nanos, off, has = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_uint8()
        _call(
            "arcadedb_value_datetime",
            v,
            ctypes.byref(sec),
            ctypes.byref(nanos),
            ctypes.byref(off),
            ctypes.byref(has),
        )
        zone = lib.arcadedb_value_zone(v)
        return _datetime(
            sec.value,
            nanos.value,
            off.value,
            has.value,
            zone.decode() if zone else None,
        )
    if kind == KIND_TIME:
        nod = ctypes.c_int64()
        off, has = ctypes.c_int32(), ctypes.c_uint8()
        _call(
            "arcadedb_value_time",
            v,
            ctypes.byref(nod),
            ctypes.byref(off),
            ctypes.byref(has),
        )
        micros = (
            nod.value // 1000
        )  # nanoseconds are truncated to datetime's microseconds
        t = (datetime.datetime.min + datetime.timedelta(microseconds=micros)).time()
        if has.value:
            t = t.replace(
                tzinfo=datetime.timezone(datetime.timedelta(seconds=off.value))
            )
        return t
    if kind == KIND_DURATION:
        sec = ctypes.c_int64()
        nanos = ctypes.c_int32()
        _call("arcadedb_value_duration", v, ctypes.byref(sec), ctypes.byref(nanos))
        return datetime.timedelta(seconds=sec.value, microseconds=nanos.value // 1000)
    if kind == KIND_RID:
        b, p = _rid(v, "arcadedb_value_rid")
        return f"#{b}:{p}"
    if kind == KIND_RECORD:
        props = lib.arcadedb_value_record_properties(v)
        return _decode(props) if props else {}
    if kind == KIND_LIST:
        return [
            _decode(lib.arcadedb_value_list_get(v, i))
            for i in range(lib.arcadedb_value_list_len(v))
        ]
    if kind == KIND_MAP:
        out = {}
        for i in range(lib.arcadedb_value_map_len(v)):
            n = ctypes.c_size_t()
            key = _text(lib.arcadedb_value_map_key(v, i, ctypes.byref(n)), n)
            out[key] = _decode(lib.arcadedb_value_map_value(v, i))
        return out
    if kind == KIND_VECTOR:
        dim = lib.arcadedb_value_vector_dim(v)
        buf = (ctypes.c_float * dim)()
        _call("arcadedb_value_vector_copy", v, buf, dim)
        return list(buf)
    raise LibArcadeDBError(f"unknown value kind {kind}", "INTERNAL")


def _rid(v, name):
    bucket, pos = ctypes.c_int32(), ctypes.c_int64()
    _call(name, v, ctypes.byref(bucket), ctypes.byref(pos))
    return bucket.value, pos.value


class LibResult:
    """One row: a projection (``MAP``) or a bare record. ``get``/``to_dict``/``get_rid`` as the native wheel's ``Result``."""

    __slots__ = ("_props", "_rid", "_type", "_record_kind", "_out", "_in")

    def __init__(self, props, rid=None, type_name=None, record_kind=None, ends=None):
        self._props = props
        self._rid = rid
        self._type = type_name
        self._record_kind = record_kind
        self._out, self._in = ends or (None, None)

    def get(self, name, convert_types=True):
        return self._props.get(name)

    def has_property(self, name):
        return name in self._props

    def get_property_names(self):
        return list(self._props)

    def to_dict(self, convert_types=True):
        return dict(self._props)

    def get_rid(self):
        return self._rid or self._props.get("@rid")

    def get_type_name(self):
        return self._type

    def is_vertex(self):
        return self._record_kind == "vertex"

    def is_edge(self):
        return self._record_kind == "edge"

    def edge_ends(self):
        """``(out, in)`` RID text of an edge row, else ``(None, None)``."""
        return self._out, self._in

    def __getitem__(self, name):
        return self._props[name]

    def __repr__(self):
        return f"LibResult({self._props!r})"


def _row(v):
    kind = _lib.arcadedb_value_kind(v)
    if kind != KIND_RECORD:
        value = _decode(v)
        return LibResult(value if isinstance(value, dict) else {"value": value})
    props = _decode(v)
    b, p = _rid(v, "arcadedb_value_rid")
    record_kind = RECORD_KINDS.get(_lib.arcadedb_value_record_kind(v))
    type_name = _lib.arcadedb_value_record_type(v)
    ends = None
    if record_kind == "edge":
        ends = (
            "#%d:%d" % _rid(v, "arcadedb_value_edge_out"),
            "#%d:%d" % _rid(v, "arcadedb_value_edge_in"),
        )
    return LibResult(
        props, f"#{b}:{p}", type_name.decode() if type_name else None, record_kind, ends
    )


class LibResultSet:
    """A forward-only cursor. Rows are decoded one at a time (the C row is released by the next call), so iterate it on the session's thread."""

    def __init__(self, handle):
        self._h = handle
        self._done = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        row = ctypes.c_uint64()
        try:
            _call("arcadedb_result_next", self._h, ctypes.byref(row))
        except BaseException:
            self.close()
            raise
        if not row.value:
            self.close()
            raise StopIteration
        return _row(row.value)

    def close(self):
        if not self._done:
            self._done = True
            _lib.arcadedb_result_close(self._h)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def to_list(self, convert_types=True):
        with self:
            return [r.to_dict() for r in self]

    def first(self):
        with self:
            return next(self, None)

    def one(self):
        rows = list(self)
        if len(rows) != 1:
            raise LibArcadeDBError(f"expected one row, got {len(rows)}", "ARGUMENT")
        return rows[0]

    def __del__(self):
        try:
            self.close()
        except Exception:  # nosec B110 - interpreter shutdown
            pass


# ---------------------------------------------------------------- parameters


def _rewrite_positional(command, count):
    """libarcadedb has no positional ``?`` in ABI 1: rewrite each ``?`` outside quotes to ``:_p<i>``. Returns ``(text, n)``."""
    out, i, n, k = [], 0, len(command), 0
    while i < n:
        ch = command[i]
        if ch in "'\"`":
            j = i + 1
            while j < n and command[j] != ch:
                j += 2 if command[j] == "\\" and ch != "`" else 1
            out.append(command[i : j + 1])
            i = j + 1
            continue
        if ch == "?":
            out.append(f":_p{k}")
            k += 1
        else:
            out.append(ch)
        i += 1
    if k != count:
        raise LibArcadeDBError(
            f"{count} positional values for {k} placeholders", "ARGUMENT"
        )
    return "".join(out), k


def _put(p, name, value):
    """Put a Python value under ``name`` (``None`` for a list element) into params builder ``p``."""
    n = name.encode("utf-8") if name is not None else None
    if value is None:
        _call("arcadedb_params_put_null", p, n)
    elif isinstance(value, bool):
        _call("arcadedb_params_put_bool", p, n, 1 if value else 0)
    elif isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            raise LibArcadeDBError("integer does not fit in 64 bits", "ARGUMENT")
        _call("arcadedb_params_put_int", p, n, value)
    elif isinstance(value, float):
        _call("arcadedb_params_put_float", p, n, value)
    elif isinstance(value, Decimal):
        _call("arcadedb_params_put_decimal", p, n, str(value).encode())
    elif isinstance(value, str):
        data = value.encode("utf-8")
        _call("arcadedb_params_put_string", p, n, data, len(data))
    elif isinstance(value, (bytes, bytearray)):
        _call("arcadedb_params_put_bytes", p, n, bytes(value), len(value))
    elif isinstance(value, datetime.datetime):
        zone = getattr(value.tzinfo, "key", None)
        if value.tzinfo is None:
            seconds = calendar.timegm(value.timetuple())
            offset, has = 0, 0
        else:
            seconds = calendar.timegm(value.utctimetuple())
            offset, has = int(value.utcoffset().total_seconds()), 1
        _call(
            "arcadedb_params_put_datetime",
            p,
            n,
            seconds,
            value.microsecond * 1000,
            offset,
            has,
            zone.encode() if zone else None,
        )
    elif isinstance(value, datetime.date):
        _call("arcadedb_params_put_date", p, n, value.year, value.month, value.day)
    elif isinstance(value, RID):
        _call("arcadedb_params_put_rid", p, n, value.bucket, value.position)
    elif isinstance(value, Vector):
        arr = value.values
        buf = (ctypes.c_float * len(arr)).from_buffer(arr) if len(arr) else None
        _call("arcadedb_params_put_vector", p, n, buf, len(arr))
    elif isinstance(value, dict):
        child = ctypes.c_uint64()
        _call("arcadedb_params_put_map", p, n, ctypes.byref(child))
        for k, item in value.items():
            _put(child.value, str(k), item)
    elif isinstance(value, (list, tuple)):
        child = ctypes.c_uint64()
        _call("arcadedb_params_put_list", p, n, ctypes.byref(child))
        for item in value:
            _put(child.value, None, item)
    else:
        # no put_time, put_duration or numpy scalar in ABI 1: the caller converts first
        raise LibArcadeDBError(
            f"cannot pass {type(value).__name__} as a parameter", "ARGUMENT"
        )


def _build_params(command, args):
    """``(command, params_handle or 0)`` for the ``*args`` of query/command: one dict (named) or positional values (``?``)."""
    if not args:
        return command, 0
    if len(args) == 1 and isinstance(args[0], dict):
        named = args[0]
    elif len(args) == 1 and isinstance(args[0], (list, tuple)):
        command, _ = _rewrite_positional(command, len(args[0]))
        named = {f"_p{i}": x for i, x in enumerate(args[0])}
    else:
        command, _ = _rewrite_positional(command, len(args))
        named = {f"_p{i}": x for i, x in enumerate(args)}
    p = _lib.arcadedb_params_new()
    if not p:
        raise LibArcadeDBError("arcadedb_params_new failed")
    try:
        for k, x in named.items():
            _put(p, str(k), x)
    except BaseException:
        _lib.arcadedb_params_free(p)
        raise
    return command, p


# ---------------------------------------------------------------- database


class LibDatabase:
    """A database on libarcadedb. One session per OS thread (the library binds a session, its results and values to the thread that opened it)."""

    def __init__(self, handle):
        self._h = handle
        self._local = threading.local()
        self._sessions = []
        self._closed = False
        _open_databases.add(self)

    def _session(self):
        if self._closed:
            raise LibArcadeDBError("database is closed", "ARGUMENT")
        s = getattr(self._local, "s", None)
        if s is None:
            out = ctypes.c_uint64()
            _call("arcadedb_session_open", self._h, ctypes.byref(out))
            s = self._local.s = out.value
            self._sessions.append(s)
        return s

    def _run(self, fn, language, command, args):
        session = self._session()
        command, params = _build_params(command, args)
        try:
            out = ctypes.c_uint64()
            _call(
                fn,
                session,
                language.encode(),
                command.encode("utf-8"),
                params,
                ctypes.byref(out),
            )
        finally:
            _lib.arcadedb_params_free(params)
        return LibResultSet(out.value)

    def query(self, language, command, *args):
        """Run a read-only statement (the engine refuses writes)."""
        return self._run("arcadedb_query", language, command, args)

    def command(self, language, command, *args):
        """Run a statement that may write; outside ``begin()`` it commits on return."""
        return self._run("arcadedb_command", language, command, args)

    def begin(self):
        _call("arcadedb_begin", self._session())

    def commit(self):
        _call("arcadedb_commit", self._session())

    def rollback(self):
        _call("arcadedb_rollback", self._session())

    def transaction(self):
        """``with db.transaction():`` commits on success and rolls back on an exception."""
        return _Transaction(self)

    def run_in_transaction(self, fn, retries=12):
        """Run ``fn(db)`` in a transaction; retry on the engine's RETRY category (``retryable``)."""
        for attempt in range(retries + 1):
            self.begin()
            try:
                result = fn(self)
                self.commit()
                return result
            except LibArcadeDBError as e:
                self.rollback()
                if not e.retryable or attempt == retries:
                    raise
            except BaseException:
                self.rollback()
                raise

    def close(self):
        if self._closed:
            return
        s = getattr(self._local, "s", None)
        if s is not None:  # only the calling thread's session can be closed from here
            _call("arcadedb_session_close", s)
            self._local.s = None
        self._closed = True
        _open_databases.discard(self)
        _call("arcadedb_database_close", self._h)

    def is_open(self):
        return not self._closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Transaction:
    def __init__(self, db):
        self._db = db

    def __enter__(self):
        self._db.begin()
        return self._db

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._db.commit()
        else:
            self._db.rollback()


def open_database(path, create=False, read_only=False):
    """Open (and with ``create=True`` create) the database at ``path``."""
    lib = _load()
    flags = (OPEN_CREATE if create else 0) | (OPEN_READ_ONLY if read_only else 0)
    out = ctypes.c_uint64()
    err = ctypes.c_void_p()
    status = lib.arcadedb_database_open(
        os.fspath(path).encode("utf-8"), flags, ctypes.byref(out), ctypes.byref(err)
    )
    _check(status, err)
    return LibDatabase(out.value)


def create_database(path):
    return open_database(path, create=True)


def shutdown():
    """Close every open database and tear the runtime down (once, last; the library cannot restart in this process)."""
    if _lib is None:
        return
    for db in list(_open_databases):
        try:
            db.close()
        except LibArcadeDBError:
            pass
    _lib.arcadedb_shutdown()


atexit.register(shutdown)
