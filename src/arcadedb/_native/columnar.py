"""Packing of whole columns for ``arcadedbpy_insert_colp``: the columnar bulk insert of the native backend.

A column crosses as raw memory, not as JSON text: the image reads each buffer in place and builds the documents without a parser. This
module only decides how a column is laid out and hands the addresses over; it needs no native library, so the layouts are unit-tested
without one. A column that cannot be laid out (a nested value, a mixed-type column, a numpy datetime64, an integer past 64 bits, a string
with a lone surrogate) makes :func:`pack` return ``None`` and the caller uses the JSON path for that call; nothing is half sent.

Kinds (the image's, ``BulkOps.insertColumns``): ``q`` int64, ``d`` float64, ``b`` bool byte, ``i`` int32, ``e`` float32, ``f`` float32
matrix (``dim`` per row), ``s`` UTF-8 string (``int32 offsets[n+1]`` and the bytes they index: Arrow's string layout). A column may
carry a null bitmap (Arrow's: bit ``i`` of byte ``i // 8``, least significant first, 1 = present).

Temporal, decimal and binary kinds (the values the JSON path sends as tagged values, so the stored value is the same object): ``T`` a
date-time, int64 ticks since 1970-01-01T00:00:00 of the UTC wall clock, ``dim`` ticks per second (1, 1000, 10**6 or 10**9: an Arrow
timestamp keeps its unit, a Python ``datetime`` is microseconds), read as ``LocalDateTime``; ``D`` a date, int32 days since the epoch,
read as ``LocalDate``; ``n`` a decimal, the string layout holding ``str(Decimal)``, read as ``BigDecimal``; ``x`` bytes, the string
layout, read as ``byte[]``. A time-zone-aware ``datetime`` or Arrow timestamp is its UTC wall clock and a naive one is taken as it is,
the rule of ``_tag_datetime``; nothing here decides a time zone.

Ragged lists of numbers (``insert_many`` only, see :func:`pack`): ``I`` int32, ``Q`` int64, ``E`` float32 and ``R`` float64 elements lay
out like a string column: ``int32 offsets[n+1]`` counted in elements as the data buffer and the elements they index as the aux buffer; a
null or empty row has equal neighbouring offsets. The image stores ``I`` as ``int[]`` (a property declared ``ARRAY_OF_INTEGERS``),
``E`` as ``float[]`` (declared ``ARRAY_OF_FLOATS``), ``Q`` and ``R`` as a list of Long (an Integer where it fits, for ``insert_many``)
or of Double (undeclared or declared ``LIST``): what the JSON text stores for the same rows. (``D`` is the date kind, hence ``R``.)

``i`` and ``e`` and the float matrix from a list of lists are chosen only for a property declared ``INTEGER``, ``FLOAT`` and
``ARRAY_OF_FLOATS``: the engine would convert to those types anyway, so the stored value is the one the JSON path stores. For an
undeclared property an ``int32`` column crosses as ``q`` (a Long) and a ``float32`` column as ``d`` (a Double), as the JSON path stores
them.
"""

import itertools
from datetime import date, datetime, timezone
from decimal import Decimal

from .._lazy_numpy import lazy_numpy  # noqa: E402
from .schema_objects import (  # the schema-entry reader shared with NativeType (#195)
    _name_type,
)

# None without numpy, else a stand-in that imports it on first use: `import arcadedb` does not pay for numpy (#477)
_np = lazy_numpy()

_INT64_MAX = 2**63 - 1
_INT32_MAX = 2**31 - 1
_NoneType = type(None)
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_UTC = timezone.utc
_BLOB_KINDS = "snxIQER"  # the kinds laid out as int32 offsets[n + 1] plus the bytes (or elements) they index
_INT32_MIN = -(2**31)
_DOUBLE_MIN_NORMAL = 2.2250738585072014e-308
_EMPTY = ()  # stands in for a null row of a list column (the null bitmap says it is absent)
_TICKS = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
# the seconds that java.time.LocalDateTime.ofEpochSecond takes (years -999999999 to 999999999): beyond them it throws in the image, in the
# middle of a batch. Only a timestamp[s] can pass them: an int64 of milliseconds is at most 9.2e15 seconds
_LDT_MIN_SECONDS = -31_557_014_167_219_200
_LDT_MAX_SECONDS = 31_556_889_864_403_199


class Packed:
    """One column laid out for the image: ``data``, ``aux`` and ``nulls`` are ``(address, bytes)``; ``keep`` holds what the addresses point into."""

    __slots__ = ("name", "kind", "dim", "n", "data", "aux", "nulls", "keep")

    def __init__(self, name, kind, dim, array, aux=None, nulls=None, keep=()):
        self.name = name
        self.kind = kind
        self.dim = dim
        self.n = int(array.shape[0]) - (
            1 if kind in _BLOB_KINDS else 0
        )  # a string, decimal, bytes or list column's array is its n + 1 offsets
        self.data = (array.ctypes.data, array.nbytes)
        self.aux = aux or (0, 0)
        self.nulls = (nulls.ctypes.data, nulls.nbytes) if nulls is not None else (0, 0)
        self.keep = (array, nulls, *keep)


class Declared:
    """The declared property types of a type, read only when a column needs them (``INTEGER``, ``FLOAT``, ``ARRAY_OF_FLOATS``).

    One ingest call makes one object (:func:`declared_for`) and every chunk of the call shares it, so the call reads ``schema:types``
    (every type and property in one reply) once, not once per chunk. The object is dropped when the call ends: nothing is kept across
    calls, so a schema change made between two calls is always seen.

    ``known`` (a dict) is the caller's own snapshot and is used as it is. Otherwise ``db`` is asked the first time :meth:`get` is
    called, and again when a statement has run on ``db`` since (its ``_command_count`` moved): a schema change made while the call
    runs (the rows come from a generator that runs a ``CREATE PROPERTY``, say) is a statement on the handle, so the next chunk sees it.
    A read that fails is not kept: the next :meth:`get` asks again.
    """

    def __init__(self, db=None, type_name=None, known=None):
        self._db, self._type, self._known = db, type_name, known
        self._pinned = known is not None
        self._stamp = None

    def get(self, name):
        if not self._pinned:
            stamp = getattr(self._db, "_command_count", None)
            if self._known is None or stamp != self._stamp:
                known = _declared_types(self._db, self._type)
                if known is None:
                    self._known = None
                    return None
                self._known, self._stamp = known, stamp
        return self._known.get(name)


def declared_for(db, type_name, declared=None):
    """The :class:`Declared` of one ingest call: ``declared`` itself when it is one (a call that goes on from one entry to another
    shares it), a dict as the caller's snapshot, None as read from the schema when a column needs it.
    """
    if isinstance(declared, Declared):
        return declared
    return Declared(db, type_name, declared)


def _declared_types(db, type_name):
    """``{property: TYPE}`` of ``type_name`` and its parent types (the nearest declaration wins); None when it cannot be read."""
    try:
        rows = {
            r["name"]: r for r in db.query("sql", "SELECT FROM schema:types").to_list()
        }
    except Exception:  # nosec B110 - the insert reports the real error
        return None
    out, seen, queue = {}, set(), [type_name]
    while queue:
        current = queue.pop(0)
        if current in seen or current not in rows:
            continue
        seen.add(current)
        for entry in rows[current].get("properties") or []:
            name, kind = _name_type(entry)  # a dict since #195, the text form before
            if name and kind:
                out.setdefault(name, str(kind))
        queue.extend(rows[current].get("parentTypes") or [])
    return out


def _bitmap(present):
    """Arrow validity bitmap of a bool array (True = present)."""
    return _np.packbits(present, bitorder="little")


def _numpy_column(name, values, declared, nulls=None):
    """A 1-D or 2-D numpy array as a column, or None."""
    k = values.dtype.kind
    if (
        values.ndim == 2
        and values.dtype
        == _np.float32  # only a float32 matrix is a column of vectors, as on the JPype path
        and values.shape[1] > 0
        and nulls is None
    ):
        arr = _np.ascontiguousarray(values, dtype=_np.float32)
        return Packed(name, "f", int(values.shape[1]), arr)
    if values.ndim != 1:
        return None
    if k == "b":
        return Packed(
            name, "b", 0, _np.ascontiguousarray(values).view(_np.uint8), nulls=nulls
        )
    if k in "iu":
        if (
            k == "u"
            and values.dtype.itemsize == 8
            and values.size
            and int(values.max()) > _INT64_MAX
        ):
            return None
        if k == "i" and values.dtype.itemsize <= 4 and declared.get(name) == "INTEGER":
            return Packed(
                name,
                "i",
                0,
                _np.ascontiguousarray(values, dtype=_np.int32),
                nulls=nulls,
            )
        return Packed(
            name, "q", 0, _np.ascontiguousarray(values, dtype=_np.int64), nulls=nulls
        )
    if k == "f":
        if values.dtype.itemsize == 4 and declared.get(name) == "FLOAT":
            return Packed(
                name,
                "e",
                0,
                _np.ascontiguousarray(values, dtype=_np.float32),
                nulls=nulls,
            )
        return Packed(
            name, "d", 0, _np.ascontiguousarray(values, dtype=_np.float64), nulls=nulls
        )
    return None


def _string_column(name, texts, nulls=None):
    """A list of str (a null already replaced by '') as a string column, or None (a lone surrogate, or 2 GiB of text)."""
    n = len(texts)
    blob = "".join(texts)
    if blob.isascii():
        data = blob.encode("ascii")
        lengths = _np.fromiter(map(len, texts), dtype=_np.int64, count=n)
    else:
        try:
            encoded = [t.encode("utf-8") for t in texts]
        except UnicodeEncodeError:
            return None  # a lone surrogate: the JSON path decides what happens to it
        data = b"".join(encoded)
        lengths = _np.fromiter(map(len, encoded), dtype=_np.int64, count=n)
    if len(data) > _INT32_MAX:
        return None
    offsets = _np.zeros(n + 1, dtype=_np.int32)
    _np.cumsum(lengths, out=offsets[1:], dtype=_np.int32)
    blob_array = (
        _np.frombuffer(data, dtype=_np.uint8) if data else _np.zeros(0, dtype=_np.uint8)
    )
    aux = (blob_array.ctypes.data, blob_array.nbytes) if data else (0, 0)
    return Packed(name, "s", 0, offsets, aux=aux, nulls=nulls, keep=(blob_array, data))


def _blob_column(name, kind, items, nulls=None):
    """A list of bytes (a null already replaced by b'') as an offsets-plus-bytes column of ``kind``, or None past 2 GiB."""
    n = len(items)
    data = b"".join(items)
    if len(data) > _INT32_MAX:
        return None
    lengths = _np.fromiter(map(len, items), dtype=_np.int64, count=n)
    offsets = _np.zeros(n + 1, dtype=_np.int32)
    _np.cumsum(lengths, out=offsets[1:], dtype=_np.int32)
    blob_array = (
        _np.frombuffer(data, dtype=_np.uint8) if data else _np.zeros(0, dtype=_np.uint8)
    )
    aux = (blob_array.ctypes.data, blob_array.nbytes) if data else (0, 0)
    return Packed(name, kind, 0, offsets, aux=aux, nulls=nulls, keep=(blob_array, data))


def _epoch_micros(value):
    """Microseconds since 1970-01-01T00:00:00 of the UTC wall clock of a ``datetime`` (a naive one is taken as it is, as ``_tag_datetime``)."""
    if value.utcoffset() is not None:
        value = value.astimezone(_UTC)
    seconds = (
        (value.toordinal() - _EPOCH_ORDINAL) * 86400
        + value.hour * 3600
        + value.minute * 60
        + value.second
    )
    return seconds * 1_000_000 + value.microsecond


def _list_column(name, values, declared, exact_nanos=False, lists=False):
    """A list or tuple of Python values as a column: one type (None allowed) or a list of equal-length float arrays; else None."""
    n = len(values)
    types = set(map(type, values))
    present = None
    if _NoneType in types:
        types.discard(_NoneType)
        present = _np.fromiter((v is not None for v in values), dtype=bool, count=n)
        nulls = _bitmap(present)
    else:
        nulls = None
    if not types:  # every value is None
        return _string_column(name, [""] * n, nulls)
    if len(types) != 1:
        return None
    (only,) = types
    if only is str:
        texts = (
            values if present is None else [v if v is not None else "" for v in values]
        )
        return _string_column(name, texts, nulls)
    if only is int or only is float or only is bool:
        filler = 0 if only is int else 0.0 if only is float else False
        vals = (
            values
            if present is None
            else [v if v is not None else filler for v in values]
        )
        dtype = (
            _np.int64 if only is int else _np.float64 if only is float else _np.uint8
        )
        try:
            arr = _np.array(vals, dtype=dtype)
        except OverflowError:
            return None  # an integer beyond 64 bits
        kind = "q" if only is int else "d" if only is float else "b"
        return Packed(name, kind, 0, arr, nulls=nulls)
    if issubclass(only, datetime):
        if only.__name__ == "NaTType":
            return None  # the JSON path stores it as a null
        if (
            exact_nanos
            and only is not datetime
            and any(getattr(v, "nanosecond", 0) for v in values if v is not None)
        ):
            return None  # a pandas Timestamp with nanoseconds, for a caller whose JSON route keeps them (insert_many's keeps microseconds)
        try:
            ticks = [0 if v is None else _epoch_micros(v) for v in values]
        except (OverflowError, ValueError):
            return None  # the JSON path raises what it raised before
        return Packed(
            name, "T", 1_000_000, _np.array(ticks, dtype=_np.int64), nulls=nulls
        )
    if only is date:
        days = [0 if v is None else v.toordinal() - _EPOCH_ORDINAL for v in values]
        return Packed(name, "D", 0, _np.array(days, dtype=_np.int32), nulls=nulls)
    if only is Decimal:
        texts = []
        for v in values:
            if v is None:
                texts.append(b"")
            elif v.is_finite():
                texts.append(str(v).encode("ascii"))
            else:
                return None  # the JSON path sends a non-finite Decimal down the per-row path
        return _blob_column(name, "n", texts, nulls)
    if only is bytes or only is bytearray:
        return _blob_column(
            name, "x", values if present is None else [v or b"" for v in values], nulls
        )
    if only is list and declared.get(name) == "ARRAY_OF_FLOATS" and present is None:
        try:
            arr = _np.array(values, dtype=_np.float32)
        except (ValueError, TypeError):
            arr = None  # ragged, or not numbers
        if (
            arr is not None
            and arr.ndim == 2
            and arr.shape[1] > 0
            and not (
                # numpy reads None as NaN: a None inside a vector is left to the per-row path, which refuses it as the JVM build does (#693)
                _np.isnan(arr).any()
                and any(x is None for row in values for x in row)
            )
        ):
            return Packed(name, "f", int(arr.shape[1]), arr)
    if only is list and lists:
        return _ragged_column(name, values, declared, present, nulls)
    if (
        only is _np.ndarray
        and present is None
        and all(
            v.ndim == 1 and v.dtype == _np.float32 and v.shape == values[0].shape
            for v in values
        )
        and values[0].shape[0] > 0
    ):
        return Packed(
            name,
            "f",
            int(values[0].shape[0]),
            _np.ascontiguousarray(_np.stack(values), dtype=_np.float32),
        )
    return None


def _ragged_column(name, values, declared, present, nulls):
    """A list of lists of ints or of floats (ragged, empty rows and None rows allowed) as an offsets-plus-elements column, or None.

    The kind follows the declared property type so that the engine stores what the JSON text stores: ``ARRAY_OF_INTEGERS`` takes ints
    in int32 range as ``I``, ``ARRAY_OF_FLOATS`` takes Python floats as ``E`` (float32, as the engine converts a list of doubles), an
    undeclared or ``LIST`` property takes ``Q`` (ints) or ``R`` (floats). Anything else (another declared type, bools, strings, nested
    lists, mixed ints and floats, an int past 64 bits, a NaN, an infinity or a subnormal float, which the JSON text cannot carry, more than
    2**31 - 1 elements) returns None and the chunk goes the JSON way.
    """
    rows = (
        values if present is None else [v if v is not None else _EMPTY for v in values]
    )
    n = len(rows)
    decl = declared.get(name)
    if decl not in (None, "LIST", "ARRAY_OF_INTEGERS", "ARRAY_OF_FLOATS"):
        return None
    counts = _np.fromiter(map(len, rows), dtype=_np.int64, count=n)
    total = int(counts.sum())
    if total > _INT32_MAX:
        return None
    if (
        total == 0
    ):  # only empty rows: the engine stores an empty list or array whatever the element type
        kind = {"ARRAY_OF_INTEGERS": "I", "ARRAY_OF_FLOATS": "E"}.get(decl, "Q")
        elements = None
    else:
        flat = list(itertools.chain.from_iterable(rows))
        element_types = set(map(type, flat))
        if len(element_types) != 1:
            return None
        (element,) = element_types
        if element is int and decl in (None, "LIST", "ARRAY_OF_INTEGERS"):
            try:
                elements = _np.array(flat, dtype=_np.int64)
            except OverflowError:
                return None  # an integer beyond 64 bits
            if decl == "ARRAY_OF_INTEGERS":
                if int(elements.min()) < _INT32_MIN or int(elements.max()) > _INT32_MAX:
                    return None  # the engine refuses such a value for the property: leave the error to the JSON path
                kind, elements = "I", elements.astype(_np.int32)
            else:
                kind = "Q"
        elif element is float and decl in (None, "LIST", "ARRAY_OF_FLOATS"):
            elements = _np.array(flat, dtype=_np.float64)
            if not _np.isfinite(elements).all():
                return None
            magnitude = _np.abs(elements)
            if ((magnitude != 0) & (magnitude < _DOUBLE_MIN_NORMAL)).any():
                return None  # a subnormal: the JSON text cannot carry it
            if decl == "ARRAY_OF_FLOATS":
                with _np.errstate(
                    all="ignore"
                ):  # a double beyond float32 becomes Infinity, as in the engine
                    kind, elements = "E", elements.astype(_np.float32)
            else:
                kind = "R"
        else:
            return None
    offsets = _np.zeros(n + 1, dtype=_np.int32)
    _np.cumsum(counts, out=offsets[1:], dtype=_np.int32)
    if elements is None:
        return Packed(name, kind, 0, offsets, nulls=nulls)
    elements = _np.ascontiguousarray(elements)
    return Packed(
        name,
        kind,
        0,
        offsets,
        aux=(elements.ctypes.data, elements.nbytes),
        nulls=nulls,
        keep=(elements,),
    )


def _arrow_column(name, arr, declared):
    """A ``pyarrow`` array as a column (strings in place), or None."""
    import pyarrow as pa

    types = pa.types
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.chunk(0) if arr.num_chunks == 1 else None
        if arr is None:
            return None
    if types.is_dictionary(arr.type):
        arr = arr.cast(arr.type.value_type)
    t, n = arr.type, len(arr)
    nulls = (
        _bitmap(arr.is_valid().to_numpy(zero_copy_only=False))
        if arr.null_count
        else None
    )
    is_text = types.is_string(t) or types.is_large_string(t)
    if is_text or types.is_binary(t) or types.is_large_binary(t):
        bufs = arr.buffers()
        off_buf, data_buf = bufs[1], bufs[2]
        if types.is_string(t) or types.is_binary(t):
            offsets = _np.frombuffer(off_buf, dtype=_np.int32)[
                arr.offset : arr.offset + n + 1
            ]
        else:
            wide = _np.frombuffer(off_buf, dtype=_np.int64)[
                arr.offset : arr.offset + n + 1
            ]
            if len(wide) and int(wide[-1]) > _INT32_MAX:
                return None
            offsets = wide.astype(_np.int32)
        offsets = _np.ascontiguousarray(offsets)
        size = 0 if data_buf is None else min(data_buf.size, _INT32_MAX)
        aux = (data_buf.address, size) if size else (0, 0)
        return Packed(
            name,
            "s" if is_text else "x",
            0,
            offsets,
            aux=aux,
            nulls=nulls,
            keep=(arr, off_buf, data_buf),
        )
    if types.is_timestamp(t):
        values = arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False)
        if t.unit == "s" and values.size:
            if values.min() < _LDT_MIN_SECONDS or values.max() > _LDT_MAX_SECONDS:
                return None  # the row path raises its usual error for it, before anything is stored
        return Packed(
            name,
            "T",
            _TICKS[t.unit],
            _np.ascontiguousarray(values, dtype=_np.int64),
            nulls=nulls,
        )
    if types.is_date(t):
        if types.is_date64(t):  # milliseconds since the epoch, floor-divided to days
            raw = arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False)
            days = raw // 86_400_000
            if days.size and (
                days.min() < -(_INT32_MAX + 1) or days.max() > _INT32_MAX
            ):
                return None  # int32 days would wrap: the row path raises its usual error for it
        else:
            days = arr.cast(pa.int32()).fill_null(0).to_numpy(zero_copy_only=False)
        return Packed(
            name, "D", 0, _np.ascontiguousarray(days, dtype=_np.int32), nulls=nulls
        )
    if types.is_decimal(t):
        texts = [b"" if v is None else str(v).encode("ascii") for v in arr.to_pylist()]
        return _blob_column(name, "n", texts, nulls)
    if types.is_integer(t) or types.is_floating(t) or types.is_boolean(t):
        if arr.null_count:
            arr = arr.fill_null(False if types.is_boolean(t) else 0)
        return _numpy_column(name, arr.to_numpy(zero_copy_only=False), declared, nulls)
    if (
        (types.is_list(t) or types.is_large_list(t) or types.is_fixed_size_list(t))
        and not arr.null_count
        and n
        and declared.get(name) == "ARRAY_OF_FLOATS"
        and (types.is_floating(t.value_type) or types.is_integer(t.value_type))
    ):
        flat = arr.flatten()
        if flat.null_count or len(flat) % n:
            return None
        dim = len(flat) // n
        if dim == 0:
            return None
        if not types.is_fixed_size_list(t):
            import pyarrow.compute as pc

            lengths = pc.list_value_length(arr)
            if pc.min(lengths).as_py() != dim or pc.max(lengths).as_py() != dim:
                return None
        values = flat.to_numpy(zero_copy_only=False).reshape(n, dim)
        return Packed(name, "f", dim, _np.ascontiguousarray(values, dtype=_np.float32))
    return None


def pack(columns, declared, exact_nanos=False, lists=False):
    """``(rows, [Packed])`` for a dict of name -> column, or None when any column cannot be laid out or the columns differ in length.

    A column is a numpy array (1-D ints, floats and bools, or a 2-D float32 matrix), a list or tuple of Python values of one type (None
    allowed), a list of equal-length 1-D float32 arrays, or a ``pyarrow`` array. ``lists``: a list column whose values are lists of ints or
    of floats (ragged or not) is carried too, as ``I Q E R`` (the ``insert_many`` route, where the image decodes them as the JSON text does).
    """
    items = list(
        columns.items()
    )  # a dict, or a DataFrame (its columns are pandas Series: the row path takes those)
    if _np is None or not items:
        return None
    rows, packed = None, []
    for name, values in items:
        if type(values).__module__.split(".")[0] == "pyarrow":
            col = _arrow_column(name, values, declared)
        elif isinstance(values, _np.ndarray):
            if values.dtype.kind in "OUS":
                col = (
                    _list_column(name, values.tolist(), declared, exact_nanos, lists)
                    if values.ndim == 1
                    else None
                )
            else:
                col = _numpy_column(name, values, declared)
        elif isinstance(values, (list, tuple)) and values:
            col = _list_column(name, values, declared, exact_nanos, lists)
        else:
            col = None  # a pandas Series, a generator, an empty list: the row path handles them
        if col is None:
            return None
        if rows is not None and col.n != rows:
            return None  # the row path reports the ragged columns
        rows = col.n
        packed.append(col)
    return (rows, packed) if rows else None


def spec_of(packed):
    """The address table the image reads: six int64 per column (data, aux and null-bitmap address and byte count)."""
    import ctypes

    flat = []
    for col in packed:
        flat.extend((*col.data, *col.aux, *col.nulls))
    return (ctypes.c_int64 * len(flat))(*flat)


def header_of(rows, commit_every, packed, fid=None, last=(), narrow=False):
    """The JSON header text: row count, commit interval and ``[name, kind, dim]`` per column; with a failure token ``fid`` it also says
    ``"parallel": true``, which hands the records to the async executor (the image then ignores the commit interval and counts the
    failed records on that token). ``narrow`` (insert_many) adds ``"narrow": true``: the image then stores a whole number of an
    int64 column that fits an int as an Integer, as the JVM build does.
    """
    import json

    header = {
        "n": rows,
        "commit": min(int(commit_every), 2**31 - 1),
        "cols": [[c.name, c.kind, c.dim] for c in packed],
    }
    if (
        last
    ):  # create_vertices: the columns the old route appended to the end of each row (float32 array vectors)
        header["last"] = list(last)
    if fid is not None:
        header["parallel"] = True
        header["fid"] = fid
    if narrow:
        header["narrow"] = True
    return json.dumps(header)


def rows_to_columns(rows, same_order=False):
    """A list of dicts with the same keys as a dict of name -> list of values, or None (no rows, different keys, a non-str key).

    ``same_order``: every row must also list its keys in the order of the first row (a row with the same keys in another order gives
    None), for a caller whose stored property order follows the key order of its rows.
    """
    if not rows:
        return None
    try:
        keys = list(rows[0])
        if any(type(key) is not str for key in keys):
            return None
        if set(map(len, rows)) != {len(keys)}:
            return None
        if same_order and not all(map(keys.__eq__, map(list, rows))):
            return None
        return {key: [row[key] for row in rows] for key in keys}
    except (
        KeyError,
        TypeError,
    ):  # same size but different keys, or a row that is not a dict
        return None
