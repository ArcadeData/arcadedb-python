"""NativeDatabase, NativeDatabaseFactory, NativeResultSet and NativeResult: the DSL-first core over libarcadedb."""

import itertools
import json
import math
import os
import re
import time as _time
import uuid
from collections import deque
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Dict, Iterator, List, Optional

from .. import _columnar
from .._open_or_create import open_or_create
from .._params import refuse_surplus_positionals
from .._paths import absolute_path
from ..exceptions import ArcadeDBError, _duplicated_key_of, _partial_commit_error
from ..transactions import TransactionContext
from ..type_conversion import bulk_row_ok, json_bulk_dumps_tagged
from . import interrupts, lib, needs_jvm
from .bulk import insert_rows_columnar
from .codec import _prep as _prep_row
from .codec import (
    encode_lookup,
    encode_params,
    json_native,
    loads,
    loads_tagged,
    row_default,
)
from .columnar import declared_for

_LAZY_COMMAND_ROWS = os.environ.get("ARCADEDB_NATIVE_LAZY_CMD", "1") != "0"
_BINARY_REPLY = os.environ.get("ARCADEDB_NATIVE_BIN_REPLY", "1") != "0"
_INSERT_MANY_CHUNK = 10_000
# rows per transaction when insert_many gets no commit_every: 1000 on the native build (laptop A/B, smaller commits copy less in the
# young GC and ran faster); the JVM build keeps 10,000 (core.py), which is not measured
DEFAULT_INSERT_MANY_COMMIT_EVERY = 1000
_XML_LIMIT_ERROR = re.compile(r"JAXP0001000[134]")  # the JDK's XML entity limits
_XML_LIMIT_HINT = (
    " The JDK's XML entity limits stopped this import. Pass disable_xml_limits=True to import_documents to lift them for this"
    " call only."
)
_RID_RE = re.compile(r"#?-?\d+:-?\d+")
# Result.to_json() writes text as the JVM build does (the engine's writer): a character outside ASCII as it is, and a \u escape only
# for a control character and for U+2028 and U+2029. json.dumps(ensure_ascii=False) leaves those two as they are, and a lone
# surrogate too, which has no UTF-8 form, so these three kinds are escaped after it.
_JSON_TEXT_ESCAPED = re.compile(r"[\u2028\u2029\ud800-\udfff]")
_FIRST_BATCH = 16  # small: first() and one() on a long result pay only for these rows; the rest comes 2048 at a time (#381)
_EPOCH_DAY_ORDINAL = date(1970, 1, 1).toordinal()
_NEXT_BATCH = 2048
_EAGER = 8  # a flag of _exec that never reaches the library: the statement's first rows come back in its own reply
_wrap_record = None
_KIND = {"v": "v", "e": "e", "d": "d"}


def _json_u_escape(match) -> str:
    return "\\u%04x" % ord(match.group())


def _float32_text(value: float) -> str:
    """The text the engine's JSON writer gives a float32 (Java ``Float.toString``): the shortest digits that read back as the same float32,
    plain decimal from 1e-3 up to 1e7 and ``d.dddE-n`` outside it; null for an infinity or a NaN, as the engine writes them. ``value`` is
    the double that the float32 widens to."""
    if value != value or value in (math.inf, -math.inf):
        return "null"
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    size = abs(value)
    # the float32 rounding interval around size: half an ulp each way, a quarter below a power of two
    mantissa, exponent = math.frexp(size)
    ulp = 2.0 ** (max(exponent, -125) - 24)
    below = ulp / 4 if mantissa == 0.5 and exponent > -125 else ulp / 2
    low, high = size - below, size + ulp / 2
    tie = (
        int(size / ulp) % 2 == 0
    )  # a text exactly between two float32 reads as the one with the even significand
    for digits in range(9):
        text = "%.*e" % (digits, size)
        parsed = float(text)
        if low < parsed < high or (tie and parsed in (low, high)):
            break
    mantissa, exponent = text.split("e")
    exponent = int(exponent)
    digits = mantissa.replace(".", "")
    if 1e-3 <= size < 1e7:
        if exponent >= 0:
            whole = digits[: exponent + 1].ljust(exponent + 1, "0")
            fraction = digits[exponent + 1 :] or "0"
        else:
            whole = "0"
            fraction = "0" * (-exponent - 1) + digits
        body = whole + "." + fraction
    else:
        body = digits[0] + "." + (digits[1:] or "0") + "E" + str(exponent)
    return "-" + body if value < 0 else body


def _double_text(value: float) -> str:
    """The text the engine's JSON writer gives a finite double (Java ``Double.toString``): the shortest digits that read back as the same
    double, plain decimal from 1e-3 up to 1e7 and ``d.dddE-n`` outside it. Python's ``repr`` has the same digits but switches to an
    exponent at other sizes and writes ``1e-05``."""
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    if abs(value) == 5e-324:
        return (
            "-4.9E-324" if value < 0 else "4.9E-324"
        )  # Double.MIN_VALUE: Java keeps two digits where repr has one
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0") or "0"
    point = len(digit_tuple) + exponent - 1  # the decimal exponent of the first digit
    if 1e-3 <= abs(value) < 1e7:
        if point >= 0:
            whole = digits[: point + 1].ljust(point + 1, "0")
            fraction = digits[point + 1 :] or "0"
        else:
            whole = "0"
            fraction = "0" * (-point - 1) + digits
        body = whole + "." + fraction
    else:
        body = digits[0] + "." + (digits[1:] or "0") + "E" + str(point)
    return "-" + body if value < 0 else body


def _tokenize_doubles(value, raw: dict):
    """``value`` with each finite double whose Java text differs from the text ``json.dumps`` writes replaced by a placeholder string;
    ``raw`` maps the dumped placeholder to the Java text."""
    if type(value) is float:
        if math.isfinite(value):
            text = _double_text(value)
            if text != repr(value):
                token = "\u0000" + uuid.uuid4().hex + str(len(raw))
                raw[json.dumps(token)] = text
                return token
        return value
    if type(value) is list:
        return [_tokenize_doubles(v, raw) for v in value]
    if type(value) is dict:
        return {k: _tokenize_doubles(v, raw) for k, v in value.items()}
    return value


def _null_nonfinite(value):
    """``value`` with every infinity and NaN inside a list or a map as None, which is how the engine's JSON writer writes one there."""
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is list:
        return [_null_nonfinite(v) for v in value]
    if type(value) is dict:
        return {k: _null_nonfinite(v) for k, v in value.items()}
    return value


class _HintedRow(dict):
    """A row whose reply named float32 values: ``f32`` is the set of paths (tuples of property names and list indexes) of a ``FLOAT``
    property, or of a ``float[]`` inside a map or a list. Only ``to_json()`` reads it: a JSON number does not tell a float32 from a
    double. A plain ``dict`` copy (``to_dict()``) drops it."""

    __slots__ = ("f32",)


def _hint_rows(reply: dict) -> None:
    """Attach the ``fh`` hints of a reply (one entry per row: 0, or the list of paths) to its rows."""
    hints = reply.get("fh")
    if hints:
        rows = reply["rows"]
        for index, paths in enumerate(hints):
            if paths:
                row = _HintedRow(rows[index])
                row.f32 = {tuple(path) for path in paths}
                rows[index] = row


def _f32_tokens(value, path: tuple, targets: set, raw: dict):
    """``value`` with each float32 named in ``targets`` (a finite ``FLOAT``, or a whole ``float[]``) replaced by a placeholder string;
    ``raw`` maps the dumped placeholder to the float32 text (Java ``Float.toString``).
    """
    if path in targets:
        if type(value) is float and math.isfinite(value):
            text = _float32_text(value)
        elif type(value) is list:
            text = "[" + ",".join(_float32_text(v) for v in value) + "]"
        else:
            return value
        token = "\u0000" + uuid.uuid4().hex + str(len(raw))
        raw[json.dumps(token)] = text
        return token
    if type(value) is list:
        return [_f32_tokens(v, path + (i,), targets, raw) for i, v in enumerate(value)]
    if type(value) is dict:
        return {k: _f32_tokens(v, path + (k,), targets, raw) for k, v in value.items()}
    return value


def _error(prefix: str, reply: dict) -> ArcadeDBError:
    """The ArcadeDBError for a failed reply, worded like the JPype path (``prefix: java.class: message``)."""
    chain = reply.get("chain") or []
    head = f"{reply.get('cls')}: {reply.get('error')}"
    # classified from the chain of the reply: the class and the code are the ones the JVM build gives for the same failure
    exc = ArcadeDBError._classified(f"{prefix}: {head}" if prefix else head, chain)
    exc.native = reply
    exc.java_chain = chain
    return interrupts.convert(
        exc
    )  # a Ctrl-C in a Python function is a KeyboardInterrupt chained from this error


def _is_conflict(failure) -> bool:
    """Whether a conflict that a rerun could absorb is ``failure`` or sits in its cause chain, as ``_retry_verdict`` looks for one."""
    seen = set()
    while failure is not None and id(failure) not in seen:
        seen.add(id(failure))
        reply = getattr(failure, "native", None)
        if reply and reply.get("retry"):
            return reply["retry"] == "need_retry"
        failure = failure.__cause__
    return False


def _read_error(reply: dict) -> ArcadeDBError:
    chain = reply.get("chain") or []
    exc = ArcadeDBError._classified(
        f"Reading the result set failed: {reply.get('cls')}: {reply.get('error')}",
        chain,
    )
    exc.native = reply
    exc.java_chain = chain
    return interrupts.convert(exc)


def _call(prefix: str, name: str, *args) -> dict:
    reply = json.loads(lib.call(name, *args))
    if not reply.get("ok"):
        raise _error(prefix, reply)
    return reply


# ``arcadedbpy_tx`` answers with the transaction state after the call as one int (``ArcadeNative.tx``, no reply text to copy, free or
# decode): bit 0 is ``active``, bits 1 to 31 the nesting ``depth``, bits 32 to 62 the ``commits`` of the transaction context (its low 31
# bits: callers compare two of them for equality). Callers read the fields inline: ``state & 1``, ``(state >> 1) & 0x7FFFFFFF``,
# ``state >> 32``. -1 is an error: its text, the ``{"ok":false,...}`` reply of every other entry point, is ``lib.last_error()``.

# The two operations beside begin (0), commit (1), rollback (2) and mark (3), for a block that begins inside a caller's transaction
_REMEMBER_NESTED = 4  # remember the context begin() pushed, for its depth
_NESTED_COMMITS = (
    5  # ``| depth << 8``: that context's commit count, in the ``commits`` field
)


def _first_row(database, reply: dict):
    """``NativeResultSet(database, reply).first()`` for a reply that holds the whole result: the first row as a ``NativeResult``, with no
    cursor object built to hand out one row and be closed. A reply with more rows to fetch, or with a pending read error, takes the cursor.
    """
    rows = reply["rows"]
    if rows and reply["drained"] and not reply.get("rerr") and not database._closed:
        _hint_rows(reply)
        vectors = {name: "f" for name in reply.get("fv", ())}
        return NativeResult(rows[0], reply["meta"][0], database, vectors)
    return NativeResultSet(database, reply).first()


def _element_of(database, row):
    """``row.get_element()`` for a row that only the caller holds: the record takes the row's properties as they are (no copy)."""
    global _wrap_record
    if row is None:
        return None
    if _wrap_record is None:
        from .records import _wrap as _wrap_record
    row._check_open()
    if not row._meta or row._meta[2] not in "vde":
        return None
    return _wrap_record(database, row, True)


class NativeResult:
    """One row. Values are already Python types (datetime, Decimal, lists, dicts, RID text)."""

    __slots__ = ("_props", "_meta", "_database", "_vectors", "_f32")

    def __init__(self, props: Dict[str, Any], meta, database=None, vectors=None):
        self._props = props
        self._meta = meta or None
        self._database = database
        # the properties that were float[] ("f") in the rows of this row's result: only to_json() needs it, to write them as float32
        self._vectors = vectors
        # the paths of the float32 values the reply named (``_HintedRow``), kept apart so that the row is a plain dict
        self._f32 = None
        if type(props) is _HintedRow:
            self._f32 = props.f32
            self._props = dict(props)

    def _check_open(self) -> None:
        database = self._database
        if database is not None and database._closed and self._meta is not None:
            raise ArcadeDBError(
                "Database is closed: a record row cannot be read after its database was closed. "
                "Read what you need before closing it."
            )

    def has_property(self, name: str) -> bool:
        self._check_open()
        return name in self._props

    def get(self, name: str, convert_types: bool = True) -> Any:
        self._check_open()
        return self._props.get(name)

    def get_raw(self, name: str) -> Any:
        return self.get(name)

    def get_rid(self) -> Optional[str]:
        if self._meta:
            return self._meta[0]
        # a projection of @rid (not an alias of it) is a row with that identity, as on the JVM build
        rid = self._props.get("@rid")
        return None if rid is None else str(rid)

    def _record(self, kinds):
        global _wrap_record
        # records.py imports this module: looked up on first use, then kept (an import statement per call costs about 0.4 us)
        if _wrap_record is None:
            from .records import _wrap as _wrap_record
        self._check_open()
        if not self._meta or self._meta[2] not in kinds:
            return None
        return _wrap_record(self._database, self)

    def get_vertex(self):
        return self._record("v")

    def get_edge(self):
        return self._record("e")

    def get_element(self):
        return self._record("vde")

    def get_property_names(self) -> List[str]:
        self._check_open()
        return list(self._props)

    @property
    def property_names(self) -> List[str]:
        return self.get_property_names()

    def to_dict(self, convert_types: bool = True) -> Dict[str, Any]:
        self._check_open()
        return dict(self._props)

    def to_json(self) -> str:
        """The engine's JSON of the row, as ``arcadedb-jvm`` returns it: an infinity or a NaN is null in a projection row and in a list or a
        map, and the property is left out of a record row; a ``FLOAT`` property and a ``float[]`` are written as float32 text (``0.1``). ``to_list()`` and
        ``to_json_list()`` keep the float value."""
        self._check_open()
        out = json_native(self._props)
        for key, value in self._props.items():
            if isinstance(value, date) and not isinstance(value, datetime):
                out[key] = (
                    value.toordinal() - _EPOCH_DAY_ORDINAL
                )  # as the engine writes a DATE property: days since the epoch
        record = bool(self._meta)
        vectors = self._vectors
        raw = (
            {}
        )  # a placeholder in the dumped text -> the number list of a float[] property
        engine = {}
        f32 = self._f32
        for key, value in out.items():
            if f32:
                value = _f32_tokens(value, (key,), f32, raw)
            if type(value) is float:
                if not math.isfinite(value):
                    if record:
                        continue  # the engine leaves a non-finite property out of a record's JSON
                    value = None
            elif type(value) is list:
                if vectors and vectors.get(key) == "f":
                    token = "\u0000" + uuid.uuid4().hex + str(len(raw))
                    raw[json.dumps(token)] = (
                        "[" + ",".join(_float32_text(v) for v in value) + "]"
                    )
                    value = token
                else:
                    value = _null_nonfinite(value)
            elif type(value) is dict:
                value = _null_nonfinite(value)
            engine[key] = _tokenize_doubles(value, raw)
        out = engine
        if record:
            rid, type_name, kind = self._meta
            out["@cat"] = kind
            out["@type"] = type_name
            out["@rid"] = rid
        text = json.dumps(out, default=str, separators=(",", ":"), ensure_ascii=False)
        for placeholder, numbers in raw.items():
            text = text.replace(placeholder, numbers)
        if text.isascii():
            return text
        return _JSON_TEXT_ESCAPED.sub(_json_u_escape, text)

    def __repr__(self) -> str:
        names = list(self._props)
        preview = ", ".join(repr(n) for n in names[:3]) + (
            ", ..." if len(names) > 3 else ""
        )
        rid = self.get_rid()
        return (
            f"Result(rid={rid!r}, properties=[{preview}])"
            if rid
            else f"Result(properties=[{preview}])"
        )


_FACETS_WORD = re.compile(r"\bfacets\b", re.IGNORECASE)


def _mentions_facets(command) -> bool:
    """Whether a statement's text holds the word FACETS (any case, a string literal included: a false positive only costs speed)."""
    return isinstance(command, str) and _FACETS_WORD.search(command) is not None


class NativeResultSet:
    """Cursor over a statement's rows, fetched in batches through ``arcadedbpy_next``."""

    # a result of a statement that may have a FACETS clause: the facets ride on the reply that drains the cursor, so count() reads
    # such a result row by row and does not drain it in the library with arcadedbpy_count (set by Database._exec)
    _may_have_facets = False

    def __init__(self, database, reply: dict, tagged: bool = True):
        self._database = database  # strong reference: a result keeps its database alive
        # whether a reply of this result carried a restored tagged value (codec.loads_tagged), so a row may hold a value that is not
        # JSON-native; to_json_list walks the rows only then. True is the safe answer for a caller that does not know
        self._tagged = tagged
        self._rs = reply["rs"]
        _hint_rows(reply)
        self._buf = deque(zip(reply["rows"], reply["meta"]))
        self._more = not reply["drained"]
        # the properties that were float[] ("f") or double[] ("d") in the rows read so far: a JSON row cannot tell them from a list of
        # doubles, and a columnar read types them as vector columns (colframes.py)
        self._vectors: Dict[str, str] = {}
        self._note_vectors(reply)
        self._closed = False
        self._exhausted = False
        # the engine computes lazily: an error met while the first rows were read is raised when the rows before it
        # have been consumed, as it is on the JPype path (the cursor is already finished on the Java side)
        self._pending_error = reply.get("rerr")
        # the facets of a FACETS query ride on the reply that drains the cursor (the engine computes them when its rows end, and the
        # cursor is closed with that reply); ferr is the error of computing them, raised when they are read
        self._facets = reply.get("facets")
        self._facets_error = reply.get("ferr")

    @classmethod
    def _lazy(cls, database, rs_id: int) -> "NativeResultSet":
        """The result of arcadedbpy_cmd: a cursor id and nothing read yet (id 0: no cursor)."""
        self = cls.__new__(cls)
        self._database = database
        self._rs = rs_id
        self._buf = deque()
        self._tagged = False
        self._vectors = {}
        self._more = rs_id > 0
        self._closed = False
        self._exhausted = False
        self._pending_error = None
        self._facets = None
        self._facets_error = None
        return self

    # -- state

    def _readable(self) -> bool:
        database = self._database
        if database is not None and database._closed and not self._exhausted:
            raise ArcadeDBError(
                "Database is closed: the rows of this result set cannot be read after their database was closed. "
                "Read them before closing the database."
            )
        if not self._closed:
            return True
        if self._exhausted:
            return False
        raise ArcadeDBError(
            "This result set was closed before all its rows were read (by first(), one(), close(), or leaving its "
            "with block), so the rows it had not returned are gone. Run the query again to read them."
        )

    def _fill(self, into: Optional[list] = None) -> bool:
        """Fetch the next batch into the buffer; False once the cursor is drained.

        ``into``: a list that takes the rows (without their meta) of the batch when the buffer is empty, so a drain that
        wants only the rows does not build one tuple per row to take them apart again. The buffer then stays empty, and the
        answer is the same: whether the batch had a row (or an error is pending).
        """
        if self._pending_error is not None:
            err, self._pending_error = self._pending_error, None
            self._more = False
            self._closed = True
            self._exhausted = True
            raise _read_error(err)
        if not self._more:
            return False
        try:
            if lib.NEXT_BIN and _BINARY_REPLY:
                reply, tagged = loads_tagged(
                    *lib.call_bin("arcadedbpy_next_bin", self._rs, _NEXT_BATCH)
                )
            else:
                reply, tagged = loads_tagged(
                    lib.call("arcadedbpy_next", self._rs, _NEXT_BATCH)
                )
        except ArcadeDBError:
            raise
        if tagged:
            self._tagged = True
        if not reply.get("ok"):
            self._more = False
            self._closed = True
            self._exhausted = True
            self._rs = 0
            raise ArcadeDBError(
                f"Reading the result set failed: {reply.get('cls')}: {reply.get('error')}"
            )
        _hint_rows(reply)
        if into is not None and not self._buf:
            batch = reply["rows"]
            into.extend(batch)
            has_rows = bool(batch)
        else:
            self._buf.extend(zip(reply["rows"], reply["meta"]))
            has_rows = bool(self._buf)
        self._more = not reply["drained"]
        self._pending_error = reply.get("rerr")
        if "facets" in reply:
            self._facets = reply["facets"]
        if "ferr" in reply:
            self._facets_error = reply["ferr"]
        self._note_vectors(reply)
        return has_rows or self._pending_error is not None

    @property
    def facets(self) -> Optional[Dict[str, Any]]:
        """The facets of a ``SELECT ... FACETS`` query, or None for a statement without a ``FACETS`` clause.

        A plain dict. ``meta`` holds ``exact`` (False when the counts may lag the committed data), ``patched`` (records read from
        the record itself to correct the projection) and ``lag_ms``. Every other key is a facet, by its alias (the property name
        when none is written), in the order of the clause. A facet has ``type`` (``terms``, ``range``, ``histogram``,
        ``hierarchy``, ``distinct`` or ``stats``) and ``source`` (``index``, ``scan`` or ``unavailable``). An unavailable facet
        (for example one that needed a fallback scan the database refused) has a ``reason`` and nothing else, it is not dropped.
        Terms, hierarchy, range and histogram facets have ``buckets``, a list of dicts with ``count`` and ``value`` (terms), or
        ``key`` with ``from`` and ``to`` (an unbounded end is left out), or ``key`` with ``default`` (the values in no range); the
        bucket of the records without a value has ``value`` None and ``missing`` True. Terms and hierarchy facets add
        ``other_count`` (the records of the values not returned); every facet but a stats one has ``missing`` (the records
        without a value). A stats facet has ``count``, ``missing``, ``min``, ``max``, ``sum`` and ``avg``, a distinct facet
        ``value`` and ``exact``, and a facet with an ``AFTER`` cursor has ``after``. Values are the Python values a row holds, so
        NaN and the infinities are floats.

        The shape of each kind:

        - ``hierarchy``: a flat list of buckets, not a nested one. A bucket has ``value`` (the path of the tag), ``count`` (the
          records under it, a record counted once however many of its tags share the ancestor), ``parent`` (the value of its first
          parent, None for a root) and ``depth``; a value no vertex of the hierarchy has is its own root with ``orphan`` True.
          ``other_count`` is the sum of the counts of the buckets ``TOP`` left out, so it can exceed the matches.
        - ``distinct``: ``value`` (an int) and ``exact`` (False for ``PRECISION n``, which also sets ``meta["exact"]`` False), and
          ``missing``.
        - ``stats``: ``min`` and ``max`` are values of the column as a row holds them (a datetime or a date for a temporal column,
          where ``sum`` and ``avg`` are None; a float for a FLOAT or DOUBLE column, NaN and the infinities included); ``min``,
          ``max`` and ``avg`` are None when no record has a value. The extremes of a negative zero come back as 0.0.
        - ``after``: a terms facet ordered by value (``ORDER BY VALUE``) or with ``AFTER`` has the key ``after``, the cursor of the
          next page: the last value of the page as a row holds it, to pass back as ``AFTER :c`` or ``AFTER ?``, or None on the last
          page (where the bucket of ``MISSING`` comes, once, outside ``TOP``). A facet not ordered by value has no ``after``.

        Parameters (named ``:x`` or positional ``?``) are taken by the bounds of ``RANGES`` and ``HISTOGRAM``, the values of
        ``INCLUDE``, the cursor of ``AFTER`` and the condition of ``FILTER``; ``TOP``, ``MIN_COUNT`` and ``PRECISION`` take an
        integer literal. The typeahead function ``facet.searchValues(type, property, prefix, limit)`` is an ordinary SQL function
        (``SELECT expand(facet.searchValues(?, ?, ?, ?))``) whose rows are ``{value, count}``.

        The facets cover every record the ``WHERE`` clause matched, whatever ``SKIP`` and ``LIMIT`` kept. The engine computes them
        when the rows are exhausted, so read the rows first if you need both. Reading ``facets`` before the rows works and gives the
        same facets, but it makes the engine compute them over the matches the rows did not reach, and whether rows that were not
        fetched yet can still be read afterwards is unspecified. The facets stay available after the rows are read or the result
        set is exhausted.

        Raises ArcadeDBError for a result set closed before its end, and for one whose database was closed before its end.
        """
        if self._facets_error is not None:
            raise _read_error(self._facets_error)
        if self._facets is not None:
            return self._facets
        if not self._readable():
            return None  # read to the end: the last reply carried the facets, and a statement without them has none
        if not (self._more and self._rs):
            return None  # every row is fetched and no cursor is left to ask
        reply, _ = loads_tagged(lib.call("arcadedbpy_facets", self._rs))
        if not reply.get("ok"):
            # the cursor is gone on the Java side
            self._more = False
            self._rs = 0
            self._closed = True
            self._exhausted = True
            self._buf.clear()
            raise _read_error(reply)
        facets = reply.get("facets")
        if facets is None:
            return (
                None  # no FACETS clause: the cursor stays open, the rows are untouched
            )
        # the facets are computed and the engine ended the rows: the cursor was closed with the call
        self._facets = facets
        self._more = False
        self._rs = 0
        self._finish()
        return facets

    def _note_vectors(self, reply: dict) -> None:
        for name in reply.get("fv", ()):
            self._vectors[name] = "f"
        for name in reply.get("dv", ()):
            self._vectors[name] = "d"

    def _finish(self) -> None:
        self._exhausted = True
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._more and self._rs:
            try:
                lib.close_rs(self._rs)
            except Exception:  # nosec B110 - best effort
                pass
        self._more = False
        self._buf.clear()

    # -- reading

    def __iter__(self) -> Iterator[NativeResult]:
        return self

    def __next__(self) -> NativeResult:
        if self._readable():
            while True:
                if self._buf:
                    props, meta = self._buf.popleft()
                    return NativeResult(props, meta, self._database, self._vectors)
                if not self._fill():
                    break
        if not self._closed:
            self._finish()
        raise StopIteration

    def _drain_pairs(self) -> list:
        """The ``(props, meta)`` of every row, read as :meth:`_drain_dicts` reads them, for a caller that builds its own objects."""
        out: list = []
        if not self._readable():
            return out
        while True:
            out.extend(self._buf)
            self._buf.clear()
            if not self._fill():
                break
        self._finish()
        return out

    def _drain_dicts(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self._readable():
            return out
        buf = self._buf
        if (
            buf
        ):  # rows read ahead (the first reply, or rows a caller has not taken): the only rows that carry a tuple
            out.extend([p for p, _ in buf])
            buf.clear()
        while self._fill(out):
            pass
        self._finish()
        return out

    def _iter_dict_batches(self, size: int) -> Iterator[List[Dict[str, Any]]]:
        """The rows as lists of ``size`` dicts (the last may be shorter), reading the cursor one batch at a time: at most one reply
        (``_NEXT_BATCH`` rows) and one output batch are held, where ``_drain_dicts`` holds the whole result. The cursor is read
        when the next batch is asked for, so a result closed between two batches raises the closed-before-read error.
        """
        if not self._readable():
            return
        out: List[Dict[str, Any]] = []
        while True:
            buf = self._buf
            while buf:
                need = size - len(out)
                if len(buf) <= need:
                    out.extend([p for p, _ in buf])
                    buf.clear()
                else:
                    out.extend([buf.popleft()[0] for _ in range(need)])
                if len(out) >= size:
                    full, out = out, []
                    if not buf and not self._more and self._pending_error is None:
                        self._finish()  # this batch is the last row: the cursor is finished before it is handed over
                    yield full
                    if not self._readable():
                        return
            if not self._fill():
                break
        self._finish()
        if out:
            yield out

    def to_list(self, convert_types: bool = True) -> List[Dict[str, Any]]:
        return self._drain_dicts()

    def iter_dicts(self, convert_types: bool = True) -> Iterator[Dict[str, Any]]:
        for row in self:
            yield row.to_dict()

    def to_json_list(self, batch_size: int = 10_000) -> List[Dict[str, Any]]:
        """JSON-native rows as on the JVM build (:meth:`arcadedb.results.ResultSet.to_json_list`). The walk that converts DATE, DATETIME,
        DECIMAL, sets and record ids runs only when a reply of this result carried such a value; otherwise the rows are returned as
        parsed.
        """
        if int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1")
        rows = self._drain_dicts()
        if not self._tagged:
            # no reply of this result restored a tagged value: every value is a json.loads type, which json_native returns as it is
            return rows
        return [json_native(row) for row in rows]

    def iter_json_batches(self, batch_size: int = 10_000, **kwargs):
        """Yield the rows as lists of JSON-native dicts, ``batch_size`` rows per list (the last may be shorter).

        The values are those of :meth:`to_json_list`. ``batch_size`` bounds memory: one reply of the cursor (``_NEXT_BATCH`` rows)
        and one batch are held, and the cursor is read when the next batch is asked for.

        In a study on the native build that read 1,000,000 rows with ``batch_size=10_000``, this change against the previous behaviour lowered the peak RSS to less than a third, made the first batch arrive about a hundred times sooner, and left the time of the whole read about the same. This is one machine and one result shape, not a speed promise.
        """
        if int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1")
        for batch in self._iter_dict_batches(int(batch_size)):
            # as to_json_list: no reply read so far restored a tagged value, so every value is a json.loads type that json_native
            # returns as it is. The flag is read after the batch is built, so it covers every reply the batch's rows came from
            yield [json_native(row) for row in batch] if self._tagged else batch

    def _read_frames(self, batch_size, columns, decode, flags=0):
        """The rows still to be read, in the two forms a result has: ``(head_rows, batches)``.

        ``head_rows`` are the rows this object holds as dicts (the first reply, and any reply the caller read by row): they are
        not in the cursor any more. ``batches`` is the list of ``(count, parts)`` that ``decode(frame_bytes)`` makes of each column
        frame the cursor yields (about 1 MiB of values each, ``batch_size`` rows at most; ``flags`` 1 asks for datetimes as
        microseconds). The result is finished when this returns.
        """
        size = _columnar.frame_rows(batch_size)
        head_rows: list = []
        batches: list = []
        if not self._readable():
            return head_rows, batches
        spec = json.dumps(list(columns)).encode("utf-8") if columns is not None else b""
        head_rows = [props for props, _ in self._buf]
        self._buf.clear()
        if self._pending_error is not None:
            self._fill()  # the rows before the error are consumed: raise it
        batches = list(self._frames(size, spec, decode, flags))
        self._finish()
        return head_rows, batches

    def _frames(self, size, spec, decode, flags):
        """``(count, parts)`` of each column frame the cursor yields, read as the caller asks; ``decode(frame_bytes)`` makes the parts."""
        while self._more and self._rs:
            self._readable()  # raises when the database was closed since the last frame
            try:
                raw = lib.call_frame(self._rs, size, spec, flags)
            except lib.ColumnFrameError as exc:
                # the library closed the cursor
                self._more = False
                self._rs = 0
                self._closed = True
                self._exhausted = True
                raise _read_error(exc.reply) from None
            count, parts, header = decode(raw)
            if header.get("done"):
                self._more = False  # the library closed the cursor with the frame that ended the rows
                self._rs = 0
                # the facets of a FACETS query ride on that frame (the cursor is gone, so they cannot be asked for later)
                if "facets" in header:
                    self._facets = loads_tagged(header["facets"])[0]
                if "ferr" in header:
                    self._facets_error = loads_tagged(header["ferr"])[0]
            elif count == 0:
                # an open cursor must give a row per frame: never loop on a library that does not
                self._more = False
                self.close()
                raise ArcadeDBError(
                    "The native library returned an empty column frame for a cursor with rows left (frame row limit "
                    f"{size}). This is a bug in the library or in the wheel."
                )
            if count:
                yield count, parts

    def _arrow_batches(self, size, spec, columns):
        """``(count, chunks)`` of the rest of the result as Arrow chunks: the rows this object holds as dicts first (one frame), then
        each column frame of the cursor. The result is finished when the frames end."""
        from . import colframes

        head_rows = [props for props, _ in self._buf]
        self._buf.clear()
        if self._pending_error is not None:
            self._fill()  # the rows before the error are consumed: raise it
        if head_rows:
            frame, side = colframes._head_frame(
                head_rows, columns, self._vectors, False
            )
            count, chunks, _ = _columnar.decode_arrow_frame(
                frame, side, colframes._head_json_values
            )
            yield count, chunks
        yield from self._frames(size, spec, colframes.decode_arrow, 0)
        self._finish()

    def to_arrow_reader(self, batch_size: int = 25_000, columns=None):
        """The rest of the result as a ``pyarrow.RecordBatchReader``, one record batch per frame (the rows of the first reply as one,
        then at most ``batch_size`` rows each), read from the library only when the next batch is asked for. The types are those of
        :meth:`to_arrow`, but the schema is fixed by the first batch: a later batch that lacks a column adds nulls, a lossless cast is
        applied, and anything else (a column that first appears later) raises ``ArcadeDBError`` naming the column. Use :meth:`to_arrow`
        for a result whose columns vary by row. The result is closed when the reader has been read to its end or closed. None when
        pyarrow or numpy is missing."""
        try:
            __import__("numpy")  # availability check
            __import__("pyarrow")
        except ImportError:
            return None
        size = _columnar.frame_rows(batch_size)
        if not self._readable():
            return _columnar.arrow_batch_reader(iter(()), columns, self.close)
        spec = json.dumps(list(columns)).encode("utf-8") if columns is not None else b""
        return _columnar.arrow_batch_reader(
            self._arrow_batches(size, spec, columns), columns, self.close
        )

    def __arrow_c_stream__(self, requested_schema=None):
        """The Arrow C Stream interface: ``pyarrow.table(result)``, ``polars.from_arrow(result)`` and DuckDB read the rest of the
        result through :meth:`to_arrow_reader`. Raises ``ImportError`` when pyarrow or numpy is missing.
        """
        reader = self.to_arrow_reader()
        if reader is None:
            raise ImportError(
                "The Arrow C Stream interface needs pyarrow and numpy. Install with: uv add 'arcadedb[arrow]'"
            )
        return reader.__arrow_c_stream__(requested_schema)

    def to_dataframe(self, convert_types: bool = True):
        """The rows as a ``pandas.DataFrame``, read as column frames (no dict per row). The values are the ones ``to_list()`` returns,
        with two exceptions that are the same on both builds. A DATETIME keeps its microseconds (a ``datetime64[us]`` column, where
        ``to_columns()`` and ``to_arrow()`` carry milliseconds), a DATE is a ``datetime.date`` in an object column, and a ``Decimal``
        stays one. A column of ``float[]`` vectors holds one numpy ``float32`` array per cell (a row of the matrix ``to_columns()``
        returns, not a Python list per row) and None for a null; ``to_list()`` gives lists of floats. A column that holds an integer
        beyond +-2**53 next to a float is an ``object`` column of the exact Python values (``float64`` would round the integer), as
        ``to_columns()`` returns them; ``to_arrow()`` gives the exact text.
        """
        # availability check: a missing pandas raises before the cursor is read
        __import__("pandas")
        return _columnar.dataframe_from_columns(
            *self._columns_counted(25_000, None, True)
        )

    def _columns(self, batch_size, columns, micros):
        return self._columns_counted(batch_size, columns, micros)[0]

    def _columns_counted(self, batch_size, columns, micros):
        """``(columns, rows)``: the ``to_columns()`` dict and the row count of the result, which the dict cannot carry when the rows
        have no property (#429)."""
        from . import colframes

        head_rows, batches = self._read_frames(
            batch_size,
            columns,
            lambda raw: colframes.decode_columns(raw, micros),
            1 if micros else 0,
        )
        rows = len(head_rows) + _columnar.frame_row_total(batches)
        return (
            colframes.columns_result(
                head_rows, columns, micros, batches, self._vectors
            ),
            rows,
        )

    def to_columns(self, batch_size: int = 25_000, columns=None):
        """Columns as the JVM build returns them (numpy int64/float64/bool/datetime64[ms] arrays, lists for text and JSON-typed
        values, an object array of Decimal), decoded from column frames by the decoder both builds share. The arrays are writable,
        and a column's type belongs to the whole result, not to where a batch ends. A column is a float32 matrix when the property is
        a ``float[]`` (ARRAY_OF_FLOATS), and a list of lists when it is a LIST of numbers whatever the values; a null vector is a row of
        NaN in the matrix (``to_dataframe()`` and ``to_arrow()`` keep it a null). Rows that have no property are ``{}`` as well: a
        dict of columns has no place for a row count, so read such a result with ``to_arrow()``, ``to_dataframe()`` or ``count()``. An empty result is
        ``{}``, or the ``columns`` asked for as empty lists. None when numpy is missing.
        """
        try:
            __import__("numpy")  # availability check
        except ImportError:
            return None
        return self._columns(batch_size, columns, False)

    def to_arrow(self, batch_size: int = 25_000, columns=None):
        """A ``pyarrow.Table`` with the types of :meth:`to_columns` but nulls kept (None when pyarrow is missing), decoded from
        column frames by the decoder both builds share."""
        try:
            __import__("numpy")  # availability check
            __import__("pyarrow")
        except ImportError:
            return None
        from . import colframes

        head_rows, batches = self._read_frames(
            batch_size, columns, colframes.decode_arrow
        )
        return colframes.arrow_result(head_rows, columns, batches, self._vectors)

    def to_polars(self, batch_size: int = 25_000, columns=None):
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "polars is required for to_polars(). "
                "Install with: uv add 'arcadedb[polars]'"
            ) from exc
        table = self.to_arrow(batch_size, columns)
        if table is None:
            raise ImportError(
                "to_polars() reads through Arrow, which needs pyarrow and numpy. "
                "Install with: uv add 'arcadedb[polars]'"
            )
        return pl.from_arrow(table)

    def iter_chunks(self, size: int = 1000, convert_types: bool = True):
        chunk = []
        for row in self.iter_dicts(convert_types=convert_types):
            chunk.append(row)
            if len(chunk) >= size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    def count(self) -> int:
        """The number of rows still to be read; the result is finished. The rows already in this object (the first reply) are counted
        as ``len``, the rows still in the library by one crossing, ``arcadedbpy_count``, which returns a long: the library drains and
        closes the cursor and encodes no row, and no ``NativeResult`` or dict is built for a counted row. A result of a statement that
        may have a FACETS clause is counted row by row instead: its facets come with the reply that drains the cursor, and a drain
        in the library would lose them.
        """
        if self._may_have_facets:
            n = 0
            for _ in self:
                n += 1
            return n
        if not self._readable():
            return 0
        buf = self._buf
        n = len(buf)
        buf.clear()
        if self._pending_error is not None:
            self._fill()  # the error of the first reply: raised, as reading the rows before it would
        if self._more and self._rs:
            rows = lib.count(self._rs)
            # the library closed the cursor, on success and on an error alike: this object holds no cursor any more
            self._more = False
            self._rs = 0
            if rows < 0:
                self._closed = True
                self._exhausted = True
                raise _read_error(json.loads(lib.last_error()))
            n += rows
        self._finish()
        return n

    def first(self) -> Optional[NativeResult]:
        buf = self._buf
        database = self._database
        if buf and not self._closed and (database is None or not database._closed):
            # the usual point read: the first row is already here and the result is readable (what __next__ checks): take it and close
            props, meta = buf.popleft()
            row = NativeResult(props, meta, database, self._vectors)
            self.close()
            return row
        try:
            return next(iter(self))
        except StopIteration:
            return None
        finally:
            self.close()

    def one(self) -> NativeResult:
        iterator = iter(self)
        try:
            try:
                result = next(iterator)
            except StopIteration as exc:
                raise ValueError("Query returned no results") from exc
            try:
                next(iterator)
                raise ValueError("Query returned multiple results")
            except StopIteration:
                return result
        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # nosec B110
            pass


class NativeDatabase:
    """The DSL-first database handle: statements, transactions, lifecycle. See the package docstring for the rest."""

    def __init__(self, handle: int, owned_by_server: bool = False):
        self._h = handle
        self._closed = False
        self._server_owned = owned_by_server
        self._async_executors: list = []
        self._registry = None  # Python functions and event callbacks, once one is registered (extras.Registrations)
        self._vector_meta: dict = {}
        self._vector_dimensions: dict = {}
        self._vector_id_properties: dict = {}
        self._auto_transaction = False  # the engine's own default; _opened() and set_auto_transaction() are the only ways it changes
        # statements run through command() on this handle: what columnar.Declared keeps the declared property types against (a schema
        # change made on this handle is one of them); a query, a transaction call or a bulk crossing does not move it
        self._command_count = 0

    @classmethod
    def _opened(cls, handle: int, owned_by_server: bool = False):
        """The handle of a database that was just created or opened, with the default of this package: auto-transaction on.

        The engine's own default is off. Every database that the bindings hand out goes through here, so a write outside a
        transaction commits on its own, as on the JVM build. ``set_auto_transaction(False)`` brings the strict mode back.
        """
        db = cls(handle, owned_by_server)
        try:
            db.set_auto_transaction(True)
        except BaseException:
            try:
                db.close()
            except Exception:  # nosec B110 - the first error is the one to raise
                pass
            raise
        return db

    # -- lifecycle

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _check_not_closed(self):
        if self._closed:
            raise ArcadeDBError("Database is closed")

    def close(self):
        if self._closed:
            return
        self._close_async_executors()
        if self._registry is not None:
            self._registry.clear()  # before the engine closes: the functions are process-wide, the listeners die with the database
        if self._server_owned:
            # owned by the server: the engine refuses the close, and this handle is done either way
            self._closed = True
            return
        try:
            lib.flush_closes()
            _call("Failed to close database", "arcadedbpy_close", self._h, 0)
        finally:
            self._closed = True

    def _discard_async_executor(self, executor) -> None:
        try:
            self._async_executors.remove(executor)
        except ValueError:
            pass

    def _close_async_executors(self):
        first_error = None
        while self._async_executors:
            executor = self._async_executors.pop()
            try:
                executor.close()
            except Exception as e:
                first_error = first_error or ArcadeDBError(
                    f"Failed to close async executor: {e}"
                )
        if first_error is not None:
            raise first_error

    def drop(self):
        self._check_not_closed()
        lib.flush_closes()
        try:
            _call("Failed to drop database", "arcadedbpy_close", self._h, 1)
        except ArcadeDBError:
            # engine 26.12.1: drop() closes the database, deletes the files and then throws when one stays (#554); the library
            # forgets a handle whose database is closed, so a handle it still knows is a drop that failed before the close
            try:
                still_open = self._info()["open"]
            except ArcadeDBError:
                still_open = False
            if not still_open:
                self._closed = True
            raise
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:  # nosec B110
            return

    def _info(self) -> dict:
        return _call("Failed to read the database", "arcadedbpy_info", self._h)

    def is_open(self) -> bool:
        return not self._closed and self._info()["open"]

    def get_name(self) -> str:
        self._check_not_closed()
        return self._info()["name"]

    def get_database_path(self) -> str:
        self._check_not_closed()
        return self._info()["path"]

    def is_read_only(self) -> bool:
        self._check_not_closed()
        return self._info()["mode"] == "READ_ONLY"

    # -- statements

    def _exec(
        self, flags: int, prefix: str, language: str, command: str, args
    ) -> NativeResultSet:
        self._check_not_closed()
        eager = flags & _EAGER
        flags &= ~_EAGER
        if flags & 1:
            self._command_count += 1
        if args:
            refuse_surplus_positionals(
                "command" if flags & 1 else "query", language, command, args
            )
        interrupts.clear()
        if flags & 1 and _LAZY_COMMAND_ROWS and lib.CMD_PATH and not eager:
            # phase 8: the cursor id comes back as a long (no reply text to free and decode); the rows are read late or never
            text, buf, count = encode_params(args, binary=True)
            rid = lib.cmd(
                self._h,
                1,
                lib.bc(language),
                lib.bc(command),
                lib.b(text),
                buf,
                count,
                _FIRST_BATCH,
            )
            if rid < 0:
                raise _error(prefix, json.loads(lib.last_error()))
            rs = NativeResultSet._lazy(self, rid)
            rs._may_have_facets = _mentions_facets(command)
            return rs
        # phase 7 (arcadedbpy_exec flags): 2 = a command's rows are pulled but encoded only when read, 4 = float arrays come back as a float32 tail
        if flags & 1 and _LAZY_COMMAND_ROWS and not eager:
            flags |= 2
        if _BINARY_REPLY:
            flags |= 4
        if lib.BINARY_PARAMS:
            text, buf, count = encode_params(args, binary=True)
            if buf is not None:
                raw, floats = lib.call_bin(
                    "arcadedbpy_exec_bin",
                    self._h,
                    flags,
                    lib.b(language),
                    lib.b(command),
                    lib.b(text),
                    _FIRST_BATCH,
                    buf,
                    count,
                )
            else:
                raw, floats = lib.exec_query(
                    self._h,
                    flags,
                    lib.bc(language),
                    lib.bc(command),
                    lib.b(text),
                    _FIRST_BATCH,
                )
        else:
            raw, floats = lib.call_bin(
                "arcadedbpy_exec",
                self._h,
                flags,
                lib.b(language),
                lib.b(command),
                lib.b(encode_params(args)),
                _FIRST_BATCH,
            )
        reply, tagged = loads_tagged(raw, floats)
        if not reply.get("ok"):
            raise _error(prefix, reply)
        rs = NativeResultSet(self, reply, tagged)
        rs._may_have_facets = _mentions_facets(command)
        return rs

    def query(self, language: str, command: str, *args) -> NativeResultSet:
        """Run a read statement. Parameters bind as on the JPype path (``?`` positional, ``:name`` from one dict)."""
        return self._exec(0, "Query failed", language, command, args)

    def command(self, language: str, command: str, *args) -> NativeResultSet:
        """Run a statement that may write."""
        return self._exec(1, "Command failed", language, command, args)

    def _command_first_row(self, language: str, command: str, *args) -> NativeResultSet:
        """:meth:`command` for a caller that reads the first row right away (a create or an update that returns its row): the statement runs
        and its first rows come back in the same crossing (``arcadedbpy_exec`` without the lazy bit) instead of a cursor id that a second
        crossing (``arcadedbpy_next_bin``) reads. The rows, the values and the errors are those of :meth:`command`, at the same moment:
        an error the engine raises while it runs the statement (an INSERT or an UPDATE) is raised by this call, as by :meth:`command`;
        one met while rows are computed lazily comes in the reply (``rerr``) and is raised when the row is read, as on the lazy path.
        """
        return self._exec(1 | _EAGER, "Command failed", language, command, args)

    # -- transactions

    def _tx_state(self, op: int, prefix: str) -> int:
        """One ``arcadedbpy_tx`` crossing, one foreign call: the transaction state after the operation as an int (its layout is
        described at the top of this module), an ArcadeDBError for a failure.
        """
        if self._closed:
            raise ArcadeDBError("Database is closed")
        if (op == 1 or op == 2) and lib.CLOSE_BATCH:
            lib.flush_closes()
        state = lib.tx(self._h, op)
        if state < 0:
            raise _error(prefix, json.loads(lib.last_error()))
        return state

    def begin(self):
        self._tx_state(0, "Failed to begin transaction")

    def _begin_state(self) -> int:
        """begin(), and the state right after it: the int of ``arcadedbpy_tx`` carries ``active``, ``depth`` and ``commits``."""
        return self._tx_state(0, "Failed to begin transaction")

    def commit(self):
        self._tx_state(1, "Failed to commit transaction")

    def rollback(self):
        self._tx_state(2, "Failed to rollback transaction")

    def _rollback_state(self) -> int:
        """rollback(), and the state right after it (the int carries it, as begin's does): the unwind reads it instead of asking."""
        return self._tx_state(2, "Failed to rollback transaction")

    def transaction(self) -> TransactionContext:
        return TransactionContext(self)  # type: ignore[arg-type]  # the native database has the Database surface

    def is_transaction_active(self) -> bool:
        return bool(self._tx_state(3, "Failed to check transaction status") & 1)

    def _transaction_stack_mark(self):
        return self._transaction_marks()[0]

    def _transaction_marks(self):
        """The stack mark ``(active, depth)``, and the commit count of the thread's transaction context, in one crossing."""
        state = self._tx_state(3, "Failed to read the transaction state")
        return (bool(state & 1), (state >> 1) & 0x7FFFFFFF), state >> 32

    def _commit_witness(self, mark, commits):
        """What tells later whether a block committed part of its work, taken right after its begin(): ``(depth, commits)``.

        Outside a transaction, begin() reuses the thread's context: ``(0, commits)``, its commit count at the start. Inside one,
        begin() pushed a context of its own, which a commit pops, so the library is asked to remember it (one more crossing)
        and ``depth`` names it.
        """
        if not mark[0]:
            return 0, commits
        state = self._tx_state(_REMEMBER_NESTED, "Failed to read the transaction state")
        return (state >> 1) & 0x7FFFFFFF, 0

    def _partially_committed(self, witness, state=None) -> bool:
        """Whether the block of ``witness`` published part of its work. ``state``: the transaction state after the unwind, when
        the caller has it. Only the READ may fail quietly (no witness: not partial, as before the witness existed).
        """
        depth, commits_at_start = witness
        try:
            if depth:
                state = self._tx_state(
                    _NESTED_COMMITS | depth << 8, "Failed to read the transaction state"
                )
            elif state is None:
                state = self._tx_state(3, "Failed to read the transaction state")
        except ArcadeDBError:
            return False
        return state >> 32 != commits_at_start

    def _partial_commit_refusal(self, failure, witness, block, state=None):
        """The ``PartialCommitError`` to raise instead of ``failure``: a conflict of a block that committed part of its work.

        None for every other failure, and for a block that committed nothing.
        """
        if witness is None or not _is_conflict(failure):
            return None
        if not self._partially_committed(witness, state):
            return None
        return _partial_commit_error(block, failure)

    def _unwind_opened_since(self, mark):
        """Roll back every level opened since ``mark``, and no other; returns ``(state, first_error)``.

        ``state`` is the transaction state int after the last crossing (every rollback carries it, so no read sits between two
        steps), or None when that crossing failed. A level the caller held at the mark is theirs, as in the JPype ``Database``.
        """
        was_active, depth_before = mark
        first_error = None
        state = self._tx_state(3, "Failed to read the transaction state")
        for _ in range(((state >> 1) & 0x7FFFFFFF) - depth_before):
            if state is None:
                state = self._tx_state(3, "Failed to check transaction status")
            if not state & 1:
                break
            try:
                state = self._rollback_state()
            except Exception as e:
                state = None
                first_error = first_error or e
        if not was_active:
            if state is None:
                state = self._tx_state(3, "Failed to check transaction status")
            if state & 1:
                try:
                    state = self._rollback_state()
                except Exception as e:
                    state = None
                    first_error = first_error or e
        return state, first_error

    def _end_transactions_opened_since(self, mark):
        _, first_error = self._unwind_opened_since(mark)
        if first_error is not None:
            raise first_error

    def run_in_transaction(self, fn, retries: int = 12, backoff_s: float = 0.005):
        """``fn`` inside a transaction, retried on NeedRetry conflicts (see the JPype ``Database.run_in_transaction``).

        Three crossings on the happy path: the mark before begin (what this call owns), begin (its reply is the commit-count
        witness) and commit; inside a caller's transaction, one more for the witness. The mark must stay before begin: a mark
        read after it would count the level begin pushed as the caller's.
        """
        duplicated_keys_retried = set()
        for attempt in range(retries + 1):
            mark = self._transaction_stack_mark()
            witness = None
            try:
                witness = self._commit_witness(mark, self._begin_state() >> 32)
                result = fn()
                self.commit()
                return result
            except BaseException as e:
                state = None
                try:
                    state, _ = self._unwind_opened_since(mark)
                except Exception:  # nosec B110
                    pass
                if not isinstance(e, Exception):
                    raise
                # the rollback above cannot take back what a BATCH boundary or a commit() inside fn already made durable, and a
                # replay would apply it twice: such a conflict is not retryable for anyone, on the last attempt too (#504)
                refusal = self._partial_commit_refusal(
                    e, witness, "run_in_transaction block", state
                )
                if refusal is not None:
                    raise refusal
                if attempt >= retries:
                    raise
                reply = getattr(e, "native", None) or {}
                kind = reply.get("retry")
                if kind is None:
                    raise
                if kind == "duplicated_key":
                    # once per key, as the engine does (ArcadeData/arcadedb#14189); an unreadable key counts as one key
                    key = _duplicated_key_of(e)
                    if key in duplicated_keys_retried:
                        raise
                    duplicated_keys_retried.add(key)
                    # a duplicated key after a commit is raised as it is, as the engine does, and not replayed
                    if witness is not None and self._partially_committed(
                        witness, state
                    ):
                        raise
                _time.sleep(
                    max(backoff_s * (attempt + 1), reply.get("retry_ms", 0) / 1000.0)
                )

    # -- small helpers over statements (DSL-first: no Java record objects)

    def count_type(self, type_name: str) -> int:
        self._check_not_closed()
        try:
            count_sql = f"SELECT count(*) AS c FROM `{type_name}`"  # nosec B608 - backtick-quoted schema identifier, no values
            row = self.query("sql", count_sql).first()
        except ArcadeDBError as e:
            if "was not found" in str(e):
                return 0
            raise ArcadeDBError(f"Failed to count type '{type_name}': {e}") from e
        return int(row.get("c")) if row is not None else 0

    def lookup_by_rid(self, rid: str):
        """The record at ``rid`` as a Document, Vertex or Edge wrapper."""
        self._check_not_closed()
        if not _RID_RE.fullmatch(str(rid)):
            raise ArcadeDBError(f"Failed to lookup RID '{rid}': not a record id")
        rid_sql = f"SELECT FROM {rid}"  # nosec B608 - rid matched _RID_RE above
        row = self.query("sql", rid_sql).first()
        if row is None:
            raise ArcadeDBError(f"Failed to lookup RID '{rid}': record not found")
        return _element_of(self, row)

    def lookup_by_key(self, type_name: str, keys: List[str], values: List[Any]):
        """The first record of ``type_name`` whose ``keys`` properties equal ``values``, wrapped, or None.

        Index-based, as on the JVM build: the engine's own ``lookupByKey`` runs in the image, so ``keys`` must be exactly the properties of
        a LSM_TREE or HASH index of the type or one of its supertypes, in the index's order. Anything else raises ``ArcadeDBError``
        (a scan is ``query()`` with a ``WHERE``). No statement has that rule, hence this op and not a ``SELECT``.
        """
        self._check_not_closed()
        reply = loads(
            lib.call(
                "arcadedbpy_lookup",
                self._h,
                lib.b(type_name),
                lib.b(encode_lookup(keys, values)),
            )
        )
        if not reply.get("ok"):
            raise _error(f"Failed to lookup by key in '{type_name}'", reply)
        return _element_of(self, _first_row(self, reply))

    def insert_many(
        self,
        type_name: str,
        rows,
        commit_every: int = DEFAULT_INSERT_MANY_COMMIT_EVERY,
        parallel: bool = False,
    ) -> int:
        """Bulk insert. Rows go in chunks of at most 10,000 (a chunk never crosses a commit), one crossing per chunk. A chunk of rows with the same keys whose columns each hold one
        value type (ints, floats, bools, strings, equal-length float lists for an ``ARRAY_OF_FLOATS`` property; None is a null) goes as
        columns by address (``arcadedbpy_insert_colp``, no JSON text); any other chunk goes as one JSON text (``arcadedbpy_insert_rows``:
        a newDocument/set/save loop inside the image, as ``DocumentBatcher.insertManyJson`` on the JPype path). A ``datetime`` (also
        ``pandas.Timestamp`` and ``numpy.datetime64``), ``date``, ``Decimal``, ``bytes``/``bytearray``, numpy scalar, ``pandas.NA`` or
        ``pandas.NaT`` sitting directly in a row crosses in that text as a tagged value (``{"\\u0001": [kind, payload]}``, decoded by
        ``Json.java``), so it does not move the chunk off this path; but when a column holds only date-times, dates, Decimals or
        bytes (None is a null) the chunk goes as columns, the same stored objects. A row with a value the JSON
        text cannot carry unchanged (NaN or Infinity, an integer beyond 64 bits, a date-time or decimal inside a list or map, a non-str
        key, a lone surrogate, a ``datetime.time``) goes through ``INSERT INTO t CONTENT :row`` on its own, in one crossing for a run of
        such rows; the rows around it keep the bulk path and every row is inserted in the order given. Inside the caller's
        transaction nothing is committed; otherwise every ``commit_every`` rows are one transaction (0: all rows in one). The default is 1000 on
        this build (the JVM build's is 10,000). Rows that are already committed stay committed if a later chunk fails, so a smaller
        ``commit_every`` keeps fewer rows of a failed load (only the transaction that was open is rolled back).
        """
        return self._insert_many(type_name, rows, commit_every, parallel, narrow=True)

    def _insert_many(
        self,
        type_name: str,
        rows,
        commit_every: int,
        parallel: bool,
        declared=None,
        narrow: bool = False,
    ) -> int:
        """:meth:`insert_many`, with the call's declared property types when an entry that ran before it already has them
        (``declared``: a ``columnar.Declared`` or a dict, see ``columnar.declared_for``). The chunks of the call share one, so the call
        reads the schema once when a column needs the declared types, not once per chunk; it ends with the call. ``narrow``: the call
        is insert_many, which stores a whole number that fits an int as an Integer (the paths that fall back to this one do not).
        """
        self._check_not_closed()
        if parallel:
            return self._insert_many_parallel(type_name, rows, narrow)
        sql = f"INSERT INTO `{type_name}` CONTENT :row"
        declared = declared_for(self, type_name, declared)
        rows = iter(rows)
        was_active = self.is_transaction_active()
        every = int(commit_every)
        n = 0  # rows handed over: the commit boundaries count these
        stored = 0  # rows written: what the call returns (a before_create listener may veto a row)
        try:
            if not was_active:
                self.begin()
            while True:
                size = _INSERT_MANY_CHUNK
                if not was_active and every > 0:
                    size = min(size, every - n % every)
                chunk = list(itertools.islice(rows, size))
                if not chunk:
                    break
                stored += self._insert_chunk(type_name, sql, declared, narrow, chunk)
                n += len(chunk)
                if not was_active and every > 0 and n % every == 0:
                    self.commit()
                    self.begin()
            if not was_active:
                self.commit()
            return stored
        except BaseException:
            if not was_active:
                try:
                    if self.is_transaction_active():
                        self.rollback()
                except Exception:  # nosec B110 - best-effort rollback
                    pass
            raise

    def _insert_chunk(
        self, type_name: str, sql: str, declared, narrow: bool, chunk
    ) -> int:
        """One chunk of ``insert_many`` inside the open transaction; returns how many rows were stored; see :meth:`insert_many` for the paths. ``declared`` is the
        ``columnar.Declared`` of the call, shared by its chunks. The chunk comes last: the ingest-integrity tests wrap this seam
        as ``(type_name, *lead, chunk)``.

        A row with a value the JSON text cannot carry unchanged (NaN or Infinity, an integer beyond 64 bits, a date-time or decimal inside
        a list or map, a lone surrogate) goes through ``INSERT INTO t CONTENT :row`` on its own; the rows around it still go in bulk, and
        every row is inserted in the order given.
        """
        if lib.INSERT_ROWS:
            stored = insert_rows_columnar(self, type_name, chunk, declared, narrow)
            if stored is not None:
                return stored
            try:
                payload = json_bulk_dumps_tagged(chunk)
            except (TypeError, ValueError):
                return self._insert_chunk_runs(type_name, sql, declared, narrow, chunk)
            return self._insert_rows_json(type_name, payload, narrow)
        return self._insert_chunk_per_row(sql, chunk)

    def _insert_rows_json(self, type_name: str, payload: str, narrow: bool) -> int:
        reply = json.loads(
            lib.call(
                "arcadedbpy_insert_rows",
                self._h,
                lib.b(type_name),
                lib.b(payload),
                int(narrow),
            )
        )
        if not reply.get("ok"):
            raise _error(f"Failed to bulk-insert into '{type_name}'", reply)
        return int(reply["n"])

    def _insert_chunk_runs(
        self, type_name: str, sql: str, declared, narrow: bool, chunk
    ) -> int:
        """A chunk with a row the JSON text cannot carry: runs of carriable rows go in bulk, the other rows one statement each, in order. Returns how many were stored."""
        ok = [bulk_row_ok(row) for row in chunk]
        n = len(chunk)
        start = 0
        stored = 0
        while start < n:
            end = start
            while end < n and ok[end] == ok[start]:
                end += 1
            run = chunk[start:end]
            carriable = ok[start]
            start = end
            if not carriable:
                stored += self._insert_chunk_per_row(sql, run)
                continue
            done = insert_rows_columnar(self, type_name, run, declared, narrow)
            if done is None:
                done = self._insert_rows_json(
                    type_name, json_bulk_dumps_tagged(run), narrow
                )
            stored += done
        return stored

    def _insert_chunk_per_row(self, sql: str, rows) -> int:
        """The INSERT statement per row; returns how many rows were stored (a vetoed insert yields a record without an identity)."""
        if lib.EXEC_MANY:
            # the same statement per row, but all rows in one crossing (arcadedbpy_exec_many), not one call per row
            reply = self._command_many_reply("sql", sql, [{"row": row} for row in rows])
            return int(reply["saved"])
        stored = 0
        for row in rows:
            result = self.command("sql", sql, {"row": row})
            try:
                for record in result:
                    if record.get_rid() is not None:
                        stored += 1
            finally:
                result.close()
        return stored

    def _command_many(self, language: str, command: str, rows) -> int:
        """Experimental (phase 8): the statement once per row of ``rows`` (each a list of positional values or a dict of named values),
        all in one crossing and in the open transaction; the cursors are drained and closed. Not part of the public API.
        """
        return self._command_many_reply(language, command, rows)["n"]

    def _command_many_reply(self, language: str, command: str, rows) -> dict:
        """:meth:`_command_many` with the whole reply: ``n`` statements run, ``saved`` results that carry a record identity."""
        self._check_not_closed()
        payload = json.dumps([_prep_row(r) for r in rows], default=row_default)
        reply = json.loads(
            lib.call(
                "arcadedbpy_exec_many",
                self._h,
                lib.b(language),
                lib.b(command),
                lib.b(payload),
            )
        )
        if not reply.get("ok"):
            raise _error("Command failed", reply)
        return reply

    def _drain_parallel(self, tokens):
        """Waits for the async writers, then reads, and so removes, the failure token of every parallel load handed in. Returns
        ``(problem, failed, first, saved)``: the error of the wait or of a read (or None), the failed records the writers reported on all the
        tokens, the first failure's text and the records the writers stored (a ``before_create`` listener may veto a record). The tokens are read whatever the wait did: an unread token keeps its entries for good.
        """
        from . import extras

        problem = None
        try:
            self._async().wait_completion()
        except Exception as e:
            problem = e
        failed, first, saved = 0, None, 0
        for token in tokens:
            try:
                result = extras.failures(self, token)
            except Exception as e:
                problem = problem or e
                continue
            if result["count"] and first is None:
                first = result["first"]
            failed += result["count"]
            saved += result["saved"]
        return problem, failed, first, saved

    def _abandon_parallel(self, tokens):
        """A parallel load that is being interrupted: waits for the writers (they run on) and removes the tokens; the error that is on its
        way out is the one to report.
        """
        self._drain_parallel(tokens)

    def _parallel_load_failed(self, type_name, error, tokens=()) -> ArcadeDBError:
        """The error for a parallel load that failed while handing rows to the writers: waits for the queue to drain first, so
        the caller sees a final state, and says that the rows handed over before the failure may have been stored.
        """
        _, failed, _, _ = self._drain_parallel(tokens)
        text = str(error)
        prefix = "Failed to bulk-insert: "
        if text.startswith(prefix):
            text = text[len(prefix) :]
        reported = (
            f"; the writers had reported {failed} failed record(s)" if failed else ""
        )
        return ArcadeDBError(
            f"Failed to bulk-insert into '{type_name}': {text}{reported}; the rows handed to the "
            f"parallel writers before the failure may have been stored (the call waited "
            f"for them before raising)"
        )

    def _insert_many_parallel(self, type_name, rows, narrow=False) -> int:
        """insert_many(parallel=True): chunks go to the async writers; the failure count is read after the final wait."""
        import itertools

        from . import extras

        iterator = iter(rows)
        tokens, n = [], 0
        try:
            while True:
                chunk = list(itertools.islice(iterator, 10_000))
                if not chunk:
                    break
                try:
                    reply = extras.insert_parallel(self, type_name, chunk, narrow)
                    tokens.append(reply["fid"])
                except ArcadeDBError as e:
                    # as the JPype path: the rows handed to the writers before the failure are written whatever this call does
                    raise self._parallel_load_failed(type_name, e, tokens) from e
                n += len(chunk)
        except ArcadeDBError:
            raise
        except BaseException:
            self._abandon_parallel(tokens)
            raise
        return self._finish_parallel(type_name, tokens, n)

    def _finish_parallel(self, type_name, tokens, n) -> int:
        """The end of a parallel load: wait for the async writers, then read the failure count of every token and raise when a record failed.
        Returns the number of records the writers stored (``n`` is the number handed over).
        """
        try:
            problem, n_failed, first, saved = self._drain_parallel(tokens)
        except BaseException:
            self._abandon_parallel(
                tokens
            )  # a ^C in the wait: finish it, and remove the tokens
            raise
        if problem is not None:
            raise ArcadeDBError(
                f"Failed to bulk-insert into '{type_name}': {problem}"
            ) from problem
        if n_failed:
            raise ArcadeDBError(
                f"Failed to bulk-insert into '{type_name}': the parallel writers reported {n_failed} failed record(s) "
                f"of {n}; the rest may have been stored (first failure: {first})"
            )
        return saved

    def _kind_of(self, type_name):
        """'v', 'e' or 'd' for a type (cached): which wrapper a record of that type gets."""
        kinds = self.__dict__.setdefault("_type_kinds", {})
        if type_name not in kinds:
            row = self.query(
                "sql", "SELECT type FROM schema:types WHERE name = ?", type_name
            ).first()
            kinds[type_name] = {"vertex": "v", "edge": "e"}.get(
                row.get("type") if row else None, "d"
            )
        return kinds[type_name]

    def _async(self):
        from .extras import NativeAsyncExecutor

        return NativeAsyncExecutor(self)

    # -- not on native yet

    def get_java_database(self):
        needs_jvm("get_java_database")

    def new_vertex(self, type_name: str):
        """A vertex that is created by ``save()`` (``CREATE VERTEX .. CONTENT``)."""
        from .records import Vertex

        self._check_not_closed()
        return Vertex(self, type_name)

    def new_document(self, type_name: str):
        """A document that is created by ``save()`` (``INSERT INTO .. CONTENT``)."""
        from .records import Document

        self._check_not_closed()
        return Document(self, type_name)

    def graph_batch(self, **options):
        """A GraphBatch for bulk graph loads (keywords as :meth:`Database.graph_batch`). ``commit_every`` defaults to 1000 on this build
        (the JVM build leaves it unset: one commit per flush); ``commit_every=0`` gives one commit per flush here too, and an explicit value
        wins. It is also the number of rows ``create_vertices`` sends, and commits, per call into the image.

        Note:
            ``graph_batch()`` is recommended for bulk loads. Before ArcadeDB 26.11.1, calling
            it again and again on types that also see deletes (a sliding window, for
            example) grew the edge bucket by one page per flush, because each flush wrote
            its edge records onto new pages (ArcadeData/arcadedb#10746, fixed in #10836).
            The ``26.11.1.devN`` pre-releases embed engine 26.10.2 and still show it; on
            those, write the edges with SQL ``CREATE EDGE``, or ``Vertex.new_edge`` inside
            ``db.transaction()``. See "Graph batches next to deletes" in
            docs/modules/ROOT/pages/how-to/bulk-loads.adoc.
        """
        from .extras import NativeGraphBatch

        self._check_not_closed()
        return NativeGraphBatch.create(self, **options)

    def async_executor(self):
        """The database's async executor."""
        from .extras import NativeAsyncExecutor

        self._check_not_closed()
        executor = NativeAsyncExecutor(self)
        self._async_executors.append(executor)
        return executor

    def _registrations(self):
        from .extras import Registrations

        if self._registry is None:
            self._registry = Registrations(self)
        return self._registry

    def register_function(
        self,
        name,
        fn,
        *,
        min_args=None,
        max_args=None,
        deterministic=False,
        replace=False,
    ):
        """Make a Python callable available to SQL and openCypher (``Database.register_function``: process-wide, the Python
        function is called from the engine thread that runs the statement)."""
        self._check_not_closed()
        self._registrations().register_function(
            name, fn, min_args, max_args, deterministic, replace
        )

    def unregister_function(self, name):
        """Remove a Python function registered through this database."""
        self._check_not_closed()
        self._registrations().unregister_function(name)

    def on(self, event, fn, type_name=None):
        """Call a Python function when a record is created, updated or deleted (``Database.on``)."""
        self._check_not_closed()
        return self._registrations().on(event, fn, type_name)

    @property
    def schema(self):
        """DDL helpers over SQL statements (the DSL-first subset); everything else is not on native yet."""
        self._check_not_closed()
        return NativeSchema(self)

    def create_vector_index(
        self,
        vertex_type,
        vector_property,
        dimensions,
        id_property=None,
        distance_function="cosine",
        max_connections=32,
        beam_width=100,
        quantization="INT8",
        encoding=None,
        location_cache_size=None,
        graph_build_cache_size=None,
        mutations_before_rebuild=None,
        store_vectors_in_graph=False,
        add_hierarchy=True,
        pq_subspaces=None,
        pq_clusters=None,
        pq_center_globally=None,
        pq_training_limit=None,
        rerank_oversample=None,
        fused_pq=None,
        build_graph_now=True,
    ):
        """A vector index (``CREATE INDEX .. LSM_VECTOR``) and its :class:`VectorIndex` wrapper; arguments as the JPype path."""
        from .schema_objects import create_vector_index

        self._check_not_closed()
        if location_cache_size is not None:
            raise ValueError(
                "location_cache_size is no longer supported (ArcadeDB issues #5559 and #5568): a vector location is the only "
                "mapping from a vector id to its record, so capping the location index drops vectors from searches and from "
                "countEntries() instead of spilling them to disk. Remove the argument and size the heap for the live vector "
                "set instead."
            )
        return create_vector_index(
            self,
            vertex_type,
            vector_property,
            dimensions,
            id_property,
            distance_function,
            max_connections,
            beam_width,
            quantization,
            encoding,
            graph_build_cache_size,
            mutations_before_rebuild,
            store_vectors_in_graph,
            add_hierarchy,
            pq_subspaces,
            pq_clusters,
            pq_center_globally,
            pq_training_limit,
            rerank_oversample,
            fused_pq,
            build_graph_now,
        )

    def import_documents(
        self,
        source,
        document_type: str = "Document",
        *,
        file_type=None,
        delimiter=None,
        header=None,
        skip_entries=None,
        properties_include=None,
        commit_every=None,
        parallel=None,
        wal=None,
        verbose_level=None,
        probe_only=None,
        force_database_create=None,
        trim_text=None,
        on_row_error=None,
        extra_settings=None,
        disable_xml_limits=False,
    ):
        """Import document-shaped files (CSV, JSON, ...) through the engine's importer; same arguments as the JPype path."""
        from ..importer import (
            ImportResult,
            _build_import_settings,
            normalize_import_source,
        )
        from . import extras

        self._check_not_closed()
        source_url = normalize_import_source(source)
        settings = _build_import_settings(
            source_url,
            document_type=document_type,
            file_type=file_type,
            delimiter=delimiter,
            header=header,
            skip_entries=skip_entries,
            properties_include=properties_include,
            commit_every=commit_every,
            parallel=parallel,
            wal=wal,
            verbose_level=verbose_level,
            probe_only=probe_only,
            force_database_create=force_database_create,
            trim_text=trim_text,
            on_row_error=on_row_error,
            extra_settings=extra_settings,
        )
        if disable_xml_limits:
            # the glue lifts the JDK's XML entity limits around this one import and restores them after it
            settings = {**settings, "__disableXmlLimits": "true"}
        try:
            stats = extras.run_import(self, settings, parallel, commit_every, wal)
            return ImportResult(
                result="PROBE_ONLY" if probe_only and stats is None else "OK",
                operation="import documents",
                source_url=source_url,
                statistics=stats or {},
            )
        except Exception as e:
            message = f"Document import failed: {e}"
            if not disable_xml_limits and _XML_LIMIT_ERROR.search(str(e)):
                message += _XML_LIMIT_HINT
            raise ArcadeDBError(message) from e

    def export_database(
        self,
        file_path,
        format: str = "jsonl",
        overwrite: bool = False,
        include_types=None,
        exclude_types=None,
        verbose: int = 1,
    ) -> dict:
        self._check_not_closed()
        from ..exporter import export_database

        return export_database(
            self,  # type: ignore[arg-type]
            file_path,
            format,
            overwrite,
            include_types,
            exclude_types,
            verbose,
        )

    def export_to_csv(
        self, query: str, file_path: str, language: str = "sql", fieldnames=None
    ):
        self._check_not_closed()
        from ..exporter import export_to_csv

        export_to_csv(self.query(language, query), file_path, fieldnames)

    def insert_columns(
        self, type_name, columns, commit_every: int = 10_000, parallel: bool = False
    ) -> int:
        """Bulk insert from whole columns (dict of name -> numpy array or list): columns the buffers can carry cross in one call
        (``arcadedbpy_insert_colp``), any other column set goes as rows through :meth:`insert_many`. With ``parallel=True`` the
        same one call hands the records to the async writers (no transaction, ``commit_every`` does not apply, the call waits for the
        writers and raises when a record failed), as ``insert_many(parallel=True)`` does for rows.
        """
        self._check_not_closed()
        items = list(columns.items()) if hasattr(columns, "items") else None
        if not items:
            raise ValueError("insert_columns needs at least one column")
        for name, values in items:
            if not isinstance(name, str):
                raise ValueError(f"column names must be strings, got {name!r}")
            if isinstance(values, (str, bytes, bytearray)):
                raise TypeError(
                    f"column {name!r} is a {type(values).__name__}, not a sequence of values; "
                    f"wrap a single value in a list"
                )
        known = {n: len(v) for n, v in items if hasattr(v, "__len__")}
        if len(set(known.values())) > 1:
            raise ValueError(f"columns differ in length: {known}")
        # one for the call: the columnar attempt and, when it gives up, every chunk of the row path read the schema once between them
        declared = declared_for(self, type_name)
        if parallel:
            from .bulk import insert_columns_parallel

            done = insert_columns_parallel(self, type_name, columns, declared)
            if done is not None:
                return done
        else:
            from .bulk import insert_columns_fast

            done = insert_columns_fast(self, type_name, columns, commit_every, declared)
            if done is not None:
                return done
        names = [n for n, _ in items]
        data = [_column_values(n, v) for n, v in items]
        lengths = {n: len(c) for n, c in zip(names, data)}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"columns differ in length: {lengths}")
        if not data[0]:
            return 0
        rows = (dict(zip(names, vals)) for vals in zip(*data))
        return self._insert_many(type_name, rows, commit_every, parallel, declared)

    def insert_dataframe(
        self, type_name, df, *, batch_size: int = 10_000, parallel: bool = False
    ) -> int:
        """A pandas or Polars DataFrame into a type, in batches: the strict Arrow loading of ``Database.insert_dataframe``
        (dtype refusals, declared types, NaN rules, the committed-rows message), batches through the columnar insert
        (:meth:`insert_columns`; :meth:`insert_many` for a batch whose columns cannot cross as memory) for a document type and a
        vertex type alike (a vertex load refuses to run inside a transaction the caller opened; ``arcadedb/dataframe.py``).
        """
        from ..dataframe import insert_table, to_arrow_table

        self._check_not_closed()
        table = to_arrow_table(df, what="insert_dataframe()")
        return insert_table(
            self,  # type: ignore[arg-type]
            type_name,
            table,
            batch_size=batch_size,
            parallel=parallel,
            what="insert_dataframe()",
        )

    def insert_arrow(
        self, type_name, table, *, batch_size: int = 10_000, parallel: bool = False
    ) -> int:
        """An Arrow table (or ``RecordBatch``, ``RecordBatchReader``, Arrow PyCapsule object) into a type, in batches; as
        :meth:`insert_dataframe`.
        """
        from ..dataframe import insert_table, to_arrow_table

        self._check_not_closed()
        arrow_table = to_arrow_table(table, what="insert_arrow()")
        return insert_table(
            self,  # type: ignore[arg-type]
            type_name,
            arrow_table,
            batch_size=batch_size,
            parallel=parallel,
            what="insert_arrow()",
        )

    def set_wal_flush(self, mode: str):
        self._check_not_closed()
        valid = {"no": "NO", "yes_nometadata": "YES_NOMETADATA", "yes_full": "YES_FULL"}
        if mode not in valid:
            raise ValueError(
                f"Invalid WAL flush mode: {mode}. Must be one of: {list(valid)}"
            )
        from .extras import db_set

        try:
            db_set(self, "wal_flush", valid[mode])
        except ArcadeDBError as e:
            raise ArcadeDBError(f"Failed to set WAL flush mode: {e}") from e

    def set_read_your_writes(self, enabled: bool):
        self._check_not_closed()
        from .extras import db_set

        db_set(self, "read_your_writes", "true" if enabled else "false")

    def is_read_your_writes(self) -> bool:
        self._check_not_closed()
        from .extras import db_set

        return bool(db_set(self, "read_your_writes")["v"])

    def set_auto_transaction(self, enabled: bool):
        """On by default: each statement outside a transaction runs in a transaction of its own and commits when it ends.
        ``set_auto_transaction(False)`` is the strict mode: a write outside a transaction raises ``ArcadeDBError``
        ("Transaction not begun"). The setting is not persisted: a database that you open starts with it on again.
        """
        self._check_not_closed()
        from .extras import db_set

        db_set(self, "auto_transaction", "true" if enabled else "false")
        self._auto_transaction = bool(enabled)

    def is_auto_transaction(self) -> bool:
        """Return whether auto-transaction is on (the default): a write outside a transaction commits on its own."""
        self._check_not_closed()
        return self._auto_transaction


def _column_values(name, values):
    """One ``insert_columns`` column as a list of Python values, with the JPype path's refusals (a dtype that does not
    cross, a value beyond the 64-bit signed range, a column that is not one-dimensional).
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if hasattr(values, "to_numpy") and not isinstance(values, (list, tuple)):
        dtype = getattr(values, "dtype", None)
        if np is not None and isinstance(dtype, np.dtype):
            values = values.to_numpy()
        else:  # a pandas extension dtype (Int64, string, boolean, category): its <NA> is a null
            values = values.to_numpy(dtype=object, na_value=None)
    if np is not None and isinstance(values, np.ndarray):
        if values.ndim == 2 and values.dtype == np.float32 and values.shape[1] > 0:
            # a column of vectors, as the JPype path takes it; float32 widens to the same doubles in the JSON
            return values.tolist()
        if values.ndim != 1:
            raise ValueError(
                f"column {name!r} is {values.ndim}-dimensional; a column is one-dimensional"
            )
        kind = values.dtype.kind
        if kind == "u" and values.size and int(values.max()) > np.iinfo(np.int64).max:
            raise ValueError(
                f"column {name!r} holds a value beyond the 64-bit signed range"
            )
        if kind in "MmcV":
            raise TypeError(
                f"column {name!r} has dtype {values.dtype}, which does not cross natively; "
                "convert it to Python values or use insert_many"
            )
        return values.tolist()
    return list(values)


class _JavaObject:
    """What the JPype Schema returns where the native one has no Java object: any use says so."""

    def __bool__(self):
        return True

    def __getattr__(self, name):
        needs_jvm(f"the Java object a Schema method returns ({name})")


class NativeSchema:
    """Type, property and index creation as SQL statements. Returns None where the JPype Schema returns a Java object."""

    def __init__(self, db):
        self._db = db

    def _run(self, sql):
        self._db.command("sql", sql).close()

    def _type(self, kind, name, buckets, if_not_exists=False):
        ine = " IF NOT EXISTS" if if_not_exists else ""
        suffix = f" BUCKETS {int(buckets)}" if buckets else ""
        self._run(f"CREATE {kind} TYPE `{name}`{ine}{suffix}")
        return _JavaObject()

    def create_document_type(self, name, buckets=None):
        return self._type("DOCUMENT", name, buckets)

    def create_vertex_type(self, name, buckets=None):
        return self._type("VERTEX", name, buckets)

    def create_edge_type(self, name, buckets=None):
        return self._type("EDGE", name, buckets)

    def get_or_create_document_type(self, name, buckets=None):
        return self._type("DOCUMENT", name, buckets, True)

    def get_or_create_vertex_type(self, name, buckets=None):
        return self._type("VERTEX", name, buckets, True)

    def get_or_create_edge_type(self, name, buckets=None):
        return self._type("EDGE", name, buckets, True)

    def exists_type(self, name):
        rows = self._db.query(
            "sql", "SELECT FROM schema:types WHERE name = ?", name
        ).to_list()
        return bool(rows)

    def drop_type(self, name):
        # UNSAFE: the engine's dropType, which the JPype build calls, drops a type with its records; plain DROP TYPE refuses
        # a vertex or edge type that still holds records
        self._run(f"DROP TYPE `{name}` UNSAFE")

    def create_property(self, type_name, property_name, property_type, of_type=None):
        t = getattr(property_type, "value", property_type)
        o = f" OF {getattr(of_type, 'value', of_type)}" if of_type else ""
        self._run(f"CREATE PROPERTY `{type_name}`.`{property_name}` {t}{o}")
        return _JavaObject()

    def get_or_create_property(
        self, type_name, property_name, property_type, of_type=None
    ):
        t = getattr(property_type, "value", property_type)
        o = f" OF {getattr(of_type, 'value', of_type)}" if of_type else ""
        self._run(
            f"CREATE PROPERTY `{type_name}`.`{property_name}` IF NOT EXISTS {t}{o}"
        )
        return _JavaObject()

    def drop_property(self, type_name, property_name):
        self._run(f"DROP PROPERTY `{type_name}`.`{property_name}`")

    _INDEX_KIND = {
        ("LSM_TREE", True): "UNIQUE",
        ("LSM_TREE", False): "NOTUNIQUE",
        ("HASH", True): "UNIQUE_HASH",
        ("HASH", False): "NOTUNIQUE_HASH",
    }

    # Index types whose engine factory refuses a unique index (LSMTreeFullTextIndex, LSMSparseVectorIndex,
    # LSMTreeGeoIndex: "... cannot be unique"). LSM_TREE and HASH take it; LSM_VECTOR does not check it.
    _NEVER_UNIQUE = frozenset({"FULL_TEXT", "LSM_SPARSE_VECTOR", "GEOSPATIAL"})

    def create_index(
        self, type_name, property_names, unique=False, index_type="LSM_TREE"
    ):
        kind = getattr(index_type, "value", index_type)
        if unique and str(kind).upper() in self._NEVER_UNIQUE:
            # Refuse before any statement runs, as the engine does, and worded like the JPype path
            raise ArcadeDBError(
                f"Failed to create index on '{type_name}[{','.join(property_names)}]': "
                f"{str(kind).upper()} index cannot be unique"
            )
        kind = self._INDEX_KIND.get((kind, bool(unique)), kind)
        cols = ", ".join(f"`{p}`" for p in property_names)
        self._run(f"CREATE INDEX ON `{type_name}` ({cols}) {kind}")
        return _JavaObject()

    def _index_rows(self, where="", *args):
        # From engine 27.1.1 the listing also holds an index that a TRUNCATE TYPE dropped and has not created again
        # (pendingRebuild): it is not there, and the Java schema of the JVM build does not hold it (#780)
        sql = f"SELECT FROM schema:indexes{where}"  # nosec B608 - literal clauses of this class, values are parameters
        rows = self._db.query("sql", sql, *args)
        return [r for r in rows.to_list() if not r.get("pendingRebuild")]

    def exists_index(self, index_name):
        return bool(self._index_rows(" WHERE name = ?", index_name))

    def drop_index(self, index_name, force=False):
        # force skips the existence check, as on the JVM build (a missing index is then a no-op). Without it, a pending
        # index is refused as that build refuses it: DROP INDEX would discard the definition that a rebuild needs (#780).
        # Every other name is the engine's to answer: a missing one, or the one name of an index over several types
        if not force:
            rows = self._db.query(
                "sql", "SELECT FROM schema:indexes WHERE name = ?", index_name
            ).to_list()
            if any(r.get("pendingRebuild") for r in rows):
                raise ArcadeDBError(f"Index '{index_name}' does not exist")
        self._run(f"DROP INDEX `{index_name}`{' IF EXISTS' if force else ''}")

    # -- reads, as small objects with the engine's accessors (schema_objects.py)

    def get_type(self, name):
        from .schema_objects import NativeType

        rows = self._db.query(
            "sql", "SELECT FROM schema:types WHERE name = ?", name
        ).to_list()
        return NativeType(rows[0]) if rows else None

    def get_types(self):
        from .schema_objects import NativeType

        return [
            NativeType(r)
            for r in self._db.query("sql", "SELECT FROM schema:types").to_list()
        ]

    def get_indexes(self):
        from .schema_objects import NativeIndex

        return [NativeIndex(r) for r in self._index_rows()]

    def get_index_by_name(self, index_name):
        from .schema_objects import NativeIndex

        rows = self._index_rows(" WHERE name = ?", index_name)
        return NativeIndex(rows[0]) if rows else None

    def get_or_create_index(
        self, type_name, property_names, unique=False, index_type="LSM_TREE"
    ):
        kind = getattr(index_type, "value", index_type)
        kind = self._INDEX_KIND.get((kind, bool(unique)), kind)
        cols = ", ".join(f"`{p}`" for p in property_names)
        try:
            self._run(f"CREATE INDEX IF NOT EXISTS ON `{type_name}` ({cols}) {kind}")
        except ArcadeDBError as e:
            raise ArcadeDBError(
                f"Failed to get/create index on '{type_name}[{','.join(property_names)}]': {e}"
            ) from e
        name = f"{type_name}[{','.join(property_names)}]"
        return self.get_index_by_name(name) or _JavaObject()

    def _vector_rows(self):
        # the type-level rows, whatever their name (Type[prop] for SQL, the given name for openCypher); the per-bucket rows
        # carry a file id
        rows = self._index_rows(" WHERE indexType = 'LSM_VECTOR'")
        return [r for r in rows if "fileId" not in r]

    def get_vector_index(self, vertex_type, vector_property):
        from .schema_objects import NativeVectorIndex

        for r in self._vector_rows():
            if r["typeName"] == vertex_type and r["properties"] == [[vector_property]]:
                return NativeVectorIndex(
                    self._db, vertex_type, vector_property, r["name"]
                )
        return None

    def list_vector_indexes(self):
        return [r["name"] for r in self._vector_rows()]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        needs_jvm(f"Schema.{name} (returns Java objects)")


class NativeDatabaseFactory:
    """Create/open databases by path."""

    def __init__(self, path: str, jvm_kwargs: Optional[dict] = None):
        if jvm_kwargs:
            import logging

            logging.getLogger("arcadedb").warning(
                "jvm_kwargs %s ignored: the native backend has no JVM",
                sorted(jvm_kwargs),
            )
        self._path = absolute_path(path)

    def create(self) -> NativeDatabase:
        return NativeDatabase._opened(
            _call("Failed to create database", "arcadedbpy_open", lib.b(self._path), 0)[
                "h"
            ]
        )

    def open(self, read_only: bool = False) -> NativeDatabase:
        mode = 2 if read_only else 1
        return NativeDatabase._opened(
            _call(
                "Failed to open database", "arcadedbpy_open", lib.b(self._path), mode
            )["h"]
        )

    def exists(self) -> bool:
        return _call(
            "Failed to check if database exists",
            "arcadedbpy_open",
            lib.b(self._path),
            3,
        )["exists"]

    def open_or_create(self, read_only: bool = False) -> NativeDatabase:
        """Open the database when it exists and create it when it does not (``arcadedb.open_or_create_database``)."""
        return open_or_create(self, read_only=read_only)
