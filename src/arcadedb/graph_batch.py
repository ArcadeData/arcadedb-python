"""
ArcadeDB Python Bindings - GraphBatch wrapper

Pythonic wrapper for ArcadeDB's high-throughput graph ingest API.
"""

import itertools
import operator
from types import TracebackType
from typing import Any, Iterable, Optional, Type

import jpype

from ._logging import get_logger, log_swallowed_exception
from .exceptions import ArcadeDBError
from .graph import Document, Vertex
from .type_conversion import (
    _FLOAT_NORMAL_MIN,
    _np,
    convert_python_to_java,
    declared_float_vectors,
    declared_scalars_ok,
    json_bulk_dumps,
    json_bulk_dumps_tagged,
    json_bulk_scalar_ok,
    json_bulk_shape_ok,
    screen_vertex_rows,
    split_float_vectors,
    vector_width,
)

_LOGGER = get_logger(__name__)

_NONE_KIND = type(None)
# what a masked (null) row of a typed column holds: any value of the column's kind, never read
_FILL = {int: 0, float: 0.0, bool: False}
# A call of fewer rows keeps the old route (the JSON text). The typed route has a fixed cost per call that the text does not have:
# the names array, the columns array, one bridge array per column and a StringColumn per str column, and the engine call is the same
# one. The floors come from a probe of both routes of this change (ArcadeData/arcadedb-python#391, 2026-11-23, one process, the
# efficiency cores 18 and 19 of the mini, a JVM of two processors, 300 to 1,500 calls per size and route in alternating blocks), with
# the typed route forced off by making _scalar_columns answer None. Time of one call on the typed route over the time on the text
# (below 1.00: the typed route is faster):
#
# create_vertices, rows per call:
#                         1     8    16    64   128   256   512  1024  5000
# 2 ints               1.30  1.53  1.34  1.13  1.03  0.96  0.92  0.87  0.84
# l2: 2 int, 2 str     2.72  2.33  1.97  1.34  1.14  1.00  0.91  0.87  0.85
# l2 with nulls        3.15  2.67  2.29  1.49  1.24  1.07  0.97  0.92  0.86
# 7 props, 2 str       2.54  1.98  1.65  1.05  0.88  0.77  0.69  0.65  0.63
# int, int, float[64]  1.21  1.17  1.10  0.99  0.93  0.91  0.87  0.88  0.87
#
# new_edges, edges per call:
#                     1     8    16    32    64   256
# since (int)      1.55  1.11  0.82  0.62  0.45  0.35
# int, float, str  3.79  1.86  1.32  0.87  0.62  0.39
#
# The floor is the first size at which no probed shape is slower on the typed route and none is slower at the sizes above it.
# It counts the rows (edges) of the call, not of a chunk, so a call over the floor crosses every one of its chunks typed.
_TYPED_MIN_VERTICES = 512
_TYPED_MIN_EDGES = 32


# What a typed column can hold, besides None: one of these per column. A value of any other type (a list, a dict, a date-time, a Decimal,
# bytes, a numpy scalar, a subclass) keeps the call on the JSON text path, and the first row is enough to see that for most rows.
_TYPED_VALUE_TYPES = frozenset((int, float, bool, str, _NONE_KIND))


def _column_kind(column):
    """``(kind, has None)`` of one column the typed route can carry, else None, from the types of its values alone: no array is built.

    ``kind`` is ``int``, ``float``, ``bool`` or ``str``, or ``NoneType`` for a column of nothing but ``None``.
    """
    kinds = set(map(type, column))
    has_none = _NONE_KIND in kinds
    kinds.discard(_NONE_KIND)
    if not kinds:
        return _NONE_KIND, has_none
    if len(kinds) != 1:
        return None
    (kind,) = kinds
    return (kind, has_none) if kind in _FILL or kind is str else None


def _build_column(column, kind, has_none):
    """``(bridge column, bridge null flags or None)`` of a column that ``_column_kind`` accepted, or None when its values cannot cross
    unchanged (an integer beyond 64 bits, a NaN, an infinity, a subnormal, a lone surrogate): the JSON text path stores or refuses those.
    """
    n = len(column)
    if kind is _NONE_KIND:
        return jpype.JArray(jpype.JBoolean)(_np.zeros(n, dtype=_np.bool_)), (
            jpype.JArray(jpype.JBoolean)(_np.ones(n, dtype=_np.bool_))
        )
    if kind is str:
        from .core import _string_column

        built = _string_column(column)
        return None if built is None else (built, None)
    mask = None
    if has_none:
        mask = _np.fromiter(
            map(operator.is_, column, itertools.repeat(None)), dtype=_np.bool_, count=n
        )
        fill = _FILL[kind]
        column = [fill if value is None else value for value in column]
    if kind is int:
        try:
            built = jpype.JArray(jpype.JLong)(_np.array(column, dtype=_np.int64))
        except OverflowError:
            return None
    elif kind is float:
        array = _np.array(column, dtype=_np.float64)
        if not _np.isfinite(array).all():
            return None
        nonzero = array[array != 0.0]
        if (_np.abs(nonzero) < _FLOAT_NORMAL_MIN).any():
            return None
        built = jpype.JArray(jpype.JDouble)(array)
    else:
        built = jpype.JArray(jpype.JBoolean)(_np.array(column, dtype=_np.bool_))
    return built, None if mask is None else jpype.JArray(jpype.JBoolean)(mask)


def _scalar_column(column):
    """One column of exact scalars as ``(bridge column, bridge null flags or None)`` for ``VertexBatcher.createVerticesColumns`` and
    ``EdgeBatcher.newEdgesColumns``, or None when the column is not one the typed route carries.

    Carried: every value of one exact type among ``int`` (in 64 bits, a ``long[]``), ``float`` (finite, no subnormal, a ``double[]``),
    ``bool`` (a ``boolean[]``) and ``str`` (a ``StringColumn``, with its own null rows), with ``None`` for a null; a column of nothing
    but ``None``. Anything else (mixed kinds, a bool beside ints, a subclass, a numpy scalar, a list, a date, a lone surrogate, an
    integer beyond 64 bits, a NaN, an infinity or a subnormal) is left to the JSON text path, which stores or refuses it as before.
    """
    decided = _column_kind(column)
    return None if decided is None else _build_column(column, *decided)


def _scalar_columns(rows, reserved=()):
    """The columns of ``rows`` for the typed route as ``(names, columns, null flags)`` (lists, one entry per property), or None.

    Carried: every row an exact ``dict`` with the same keys in the same order (str names, none of ``reserved``) and each column one
    that ``_scalar_column`` carries. A row that is None or has other keys, another key order or any other value keeps the JSON text
    path, which writes each row's own keys in its own order. Needs numpy, as every other typed route of the bindings does.

    A call the typed route cannot carry pays little before it is refused: the first row is looked at first (a value of a type no typed
    column holds, such as a list, refuses the call there), then the types of every column are decided one column after the other, and
    only when all of them are carried is a bridge array built.
    """
    if _np is None or not rows:
        return None
    first = rows[0]
    if type(first) is not dict or not _TYPED_VALUE_TYPES.issuperset(
        map(type, first.values())
    ):
        return None
    if set(map(type, rows)) != {dict}:
        return None
    names = tuple(first)
    if not set(map(type, names)) <= {str} or any(name in reserved for name in names):
        return None
    decided = []
    try:
        for name in names:
            column = list(map(operator.itemgetter(name), rows))
            kind = _column_kind(column)
            if kind is None:
                return None
            decided.append((column, kind))
    except KeyError:  # a row without this key
        return None
    if len(set(map(tuple, rows))) != 1:
        return None
    columns = []
    nulls = []
    for column, (kind, has_none) in decided:
        built = _build_column(column, kind, has_none)
        if built is None:
            return None
        columns.append(built[0])
        nulls.append(built[1])
    return list(names), columns, nulls


def _bridge_columns(names, columns, nulls):
    """``(String[], Object[], Object[] or None)`` for the bridge: the null flags cross only when some column has a null."""
    flags = (
        jpype.JArray(jpype.JObject)(nulls)
        if any(flag is not None for flag in nulls)
        else None
    )
    return (
        jpype.JArray(jpype.JString)(names),
        jpype.JArray(jpype.JObject)(columns),
        flags,
    )


def _rids_from_pairs(packed):
    """The RID texts (``"#12:345"``, what ``str(rid)`` gives) of a ``long[]`` of ``[bucket id, position]`` pairs."""
    numbers = _np.asarray(packed, dtype=_np.int64)
    return list(map("#{}:{}".format, numbers[0::2].tolist(), numbers[1::2].tolist()))


class GraphBatch:
    """Wrapper for Java GraphBatch with builder-backed configuration.

    create_vertices(), flush() and close(), and new_edge()/new_edges() when the
    buffer fills, manage their own transactions. From engine 26.10.1 they refuse
    to run inside a transaction you opened (an ArcadeDBError) and leave it
    untouched; on 26.9.1 and earlier they commit it (ArcadeData/arcadedb#9242).
    Call them outside your own transactions either way. Commit sizes and what
    an interrupted batch leaves behind are in
    docs/modules/ROOT/pages/how-to/bulk-loads.adoc.
    """

    _VALID_WAL_FLUSH_MODES = {
        "no": "NO",
        "yes_nometadata": "YES_NOMETADATA",
        "yes_full": "YES_FULL",
    }

    def __init__(
        self,
        java_database: Any,
        java_graph_batch: Any,
    ):
        self._java_db = java_database
        self._java_graph_batch = java_graph_batch
        self._closed = False

    @classmethod
    def create(
        cls,
        java_database: Any,
        *,
        batch_size: Optional[int] = None,
        expected_edge_count: Optional[int] = None,
        edge_list_initial_size: Optional[int] = None,
        light_edges: Optional[bool] = None,
        bidirectional: Optional[bool] = None,
        commit_every: Optional[int] = None,
        use_wal: Optional[bool] = None,
        wal_flush: Optional[str] = None,
        pre_allocate_edge_chunks: Optional[bool] = None,
        parallel_flush: Optional[bool] = None,
        commit_retries: Optional[int] = None,
        commit_retry_delay_ms: Optional[int] = None,
        chunk_cache_capacity: Optional[int] = None,
        max_deferred_incoming_edges: Optional[int] = None,
    ) -> "GraphBatch":
        """Build a GraphBatch from the Java builder API."""
        try:
            builder = java_database.batch()

            if batch_size is not None:
                builder = builder.withBatchSize(batch_size)
            if expected_edge_count is not None:
                builder = builder.withExpectedEdgeCount(expected_edge_count)
            if edge_list_initial_size is not None:
                builder = builder.withEdgeListInitialSize(edge_list_initial_size)
            if light_edges is not None:
                builder = builder.withLightEdges(light_edges)
            if bidirectional is not None:
                builder = builder.withBidirectional(bidirectional)
            if commit_every is not None:
                builder = builder.withCommitEvery(commit_every)
            if use_wal is not None:
                builder = builder.withWAL(use_wal)
            if wal_flush is not None:
                builder = builder.withWALFlush(cls._to_java_wal_flush(wal_flush))
            if pre_allocate_edge_chunks is not None:
                builder = builder.withPreAllocateEdgeChunks(pre_allocate_edge_chunks)
            if parallel_flush is not None:
                builder = builder.withParallelFlush(parallel_flush)
            if commit_retries is not None:
                builder = builder.withCommitRetries(commit_retries)
            if commit_retry_delay_ms is not None:
                # Java takes a long here; JPype picks the overload from the
                # Python int, but be explicit so a large delay cannot land on
                # an int-typed candidate.
                builder = builder.withCommitRetryDelay(
                    jpype.JLong(commit_retry_delay_ms)
                )
            if chunk_cache_capacity is not None:
                builder = builder.withChunkCacheCapacity(chunk_cache_capacity)
            if max_deferred_incoming_edges is not None:
                builder = builder.withMaxDeferredIncomingEdges(
                    max_deferred_incoming_edges
                )

            return cls(java_database, builder.build())
        except ValueError:
            raise
        except Exception as e:
            raise ArcadeDBError(f"Failed to create GraphBatch: {e}") from e

    def __enter__(self) -> "GraphBatch":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()

    def new_vertex(self, type_name: str) -> Vertex:
        """Create an unsaved vertex through the batch API."""
        self._check_not_closed()
        try:
            return Vertex(self._java_graph_batch.newVertex(type_name))
        except Exception as e:
            raise ArcadeDBError(
                f"Failed to create new batch vertex of type '{type_name}': {e}"
            ) from e

    def create_vertex(self, type_name: str, **properties: Any) -> Vertex:
        """Create and save a single vertex, optionally with properties."""
        self._check_not_closed()
        started_transaction = False
        try:
            if not self._java_db.isTransactionActive():
                # Flag first: an interrupt right after begin() must still roll
                # back; the handler re-checks isTransactionActive() anyway.
                started_transaction = True
                self._java_db.begin()

            if properties:
                java_vertex = self._java_graph_batch.createVertex(
                    type_name, *self._to_java_varargs(properties)
                )
            else:
                java_vertex = self._java_graph_batch.createVertex(type_name)

            if started_transaction:
                self._java_db.commit()

            return Vertex(java_vertex)
        except BaseException as e:
            # BaseException, not Exception: a KeyboardInterrupt/SystemExit
            # between the begin() above and the commit() must not leak the
            # transaction this method started (#7882). Only ordinary failures
            # are translated to ArcadeDBError; the rest propagate unchanged.
            if started_transaction:
                try:
                    if self._java_db.isTransactionActive():
                        self._java_db.rollback()
                except Exception:
                    log_swallowed_exception(_LOGGER, "during batch vertex rollback")
            if not isinstance(e, Exception):
                raise
            raise ArcadeDBError(
                f"Failed to create batch vertex of type '{type_name}': {e}"
            ) from e

    def create_vertices(
        self,
        type_name: str,
        count_or_properties: int | Iterable[Optional[dict[str, Any]]],
    ) -> list[str]:
        """
        Create multiple vertices efficiently and return their RIDs.

        Call it outside your own transactions: from engine 26.10.1 it raises
        ArcadeDBError inside one and leaves it untouched; on 26.9.1 and earlier
        it commits the transaction open on this thread, yours included
        (ArcadeData/arcadedb#9242).

        Args:
            type_name: Vertex type name.
            count_or_properties: Either an integer vertex count or an iterable of
                per-vertex property dictionaries. Use `None` or `{}` for vertices
                without properties when passing an iterable. A property declared
                ``ARRAY_OF_FLOATS`` whose value in every row is a list, a numpy
                array or a Java ``float[]`` or ``double[]`` of numbers of one length
                crosses as one binary float32 matrix instead of JSON text, and so
                does any other property whose value in every row is a float32
                numpy array or a Java ``float[]`` (``to_java_float_array``) of one
                length: one buffer per property and chunk, stored as a ``float[]``.
                A list (not one of only numbers), tuple, dict, date-time, date,
                Decimal or bytes value also stays on the bulk path: it crosses
                inside the JSON as a tagged value and is stored as the
                per-element path stores it. A list of only numbers keeps the
                property-matrix path, which crosses it as one double[].

        In a call of at least 512 rows, rows that are all dicts with the same keys in
        the same order, each property holding one kind of ``int``, ``float``, ``bool``
        or ``str`` (``None`` for a null), plus the float vectors above, cross as one
        typed column per property, and the RIDs come back as one ``long[]``: no JSON
        text on either side. A smaller call keeps the JSON text, which costs less
        than the fixed cost per call of the typed columns. Any other rows (a row that
        is ``None``, rows with other keys, a list, dict, date-time, date, Decimal or
        bytes value, a column of mixed kinds) cross as the JSON text described above.
        The stored values are the same on both routes.

        Large inputs cross in chunks of 100,000 rows on this build. On the native build (the ``arcadedb`` package) the chunk is the
        batch's ``commit_every``, 1000 unless ``graph_batch()`` got another value, and each chunk is its own transaction. Chunks that
        already went in stay stored if a later chunk fails.
        """
        self._check_not_closed()
        # From engine 26.10.1 the engine refuses to run inside a transaction the
        # caller opened and leaves it untouched, so the rollback below is only
        # ever for a transaction this call began. On 26.9.1 and earlier it
        # joined the caller's transaction, committed it with the vertices, and
        # on a retryable error rolled it back before retrying in one of its own
        # (ArcadeData/arcadedb#9242).
        owns_transaction = not self._java_db.isTransactionActive()
        try:
            if isinstance(count_or_properties, int):
                java_rids = self._java_graph_batch.createVertices(
                    type_name, count_or_properties
                )
                return [str(rid) for rid in java_rids]

            rows = list(count_or_properties)
            rids = self._create_vertices_json_bulk(type_name, rows)
            if rids is not None:
                return rids

            java_rids = self._java_graph_batch.createVertices(
                type_name,
                self._to_java_property_matrix(rows),
            )
            return [str(rid) for rid in java_rids]
        except BaseException as e:
            # As in create_vertex: a failure other than a retryable one (a
            # duplicate key, a KeyboardInterrupt) leaves the engine's
            # transaction open, so a later write outside any transaction is
            # accepted and lost at close (#121).
            if owns_transaction:
                try:
                    if self._java_db.isTransactionActive():
                        self._java_db.rollback()
                except Exception:
                    log_swallowed_exception(_LOGGER, "during batch vertices rollback")
            if not isinstance(e, Exception):
                raise
            raise ArcadeDBError(
                f"Failed to create batch vertices for type '{type_name}': {e}"
            ) from e

    _BULK_CHUNK = 100_000  # rows per boundary crossing in bulk paths
    # Rows with vector columns cross in blocks of about this many floats (1 MiB of float32) over all their vector columns, at least
    # _VECTOR_BLOCK_MIN_ROWS rows: 10,000 rows of 96 floats cross in 4 blocks, not in one. The engine builds the vertices of a crossing
    # from the JSON text, one float[] buffer and one copy of every row's vector, and a smaller crossing keeps less of that alive when
    # a collection runs (the peak RSS of a load of Java float[] vectors was 1.1 to 1.3 times the 26.11.1 wheel's, which never copies them).
    _VECTOR_BLOCK_FLOATS = 262_144
    _VECTOR_BLOCK_MIN_ROWS = 512

    def _create_vertices_json_bulk(self, type_name, rows):
        """Bulk path: rows cross as one JSON string, RIDs return as one joined
        string (two bulk copies instead of per-value marshaling, measured
        ~2.4x). The float vectors of ARRAY_OF_FLOATS properties, and the float32
        arrays and Java float[] of any property, cross as one binary matrix
        beside the JSON instead of as text (split_float_vectors).
        A list (not one of only numbers), tuple, dict, date-time, date, Decimal
        or bytes value crosses inside the JSON as the tagged value
        json_bulk_dumps_tagged writes and VertexBatcher decodes (the stored
        value is what the property-matrix path stores). An input whose values
        are all scalars is written by json_bulk_dumps. The values are checked
        by their types and columns, in C (type_conversion.screen_vertex_rows),
        not in a loop over the rows: a scalar the text would change (a NaN, an
        integer beyond 64 bits, a lone surrogate, a subnormal) anywhere in the
        input sends the whole input through the property-matrix path, and
        rows of exact scalars only are then written with no further check.
        Other rows are checked in the one json.dumps pass of each chunk (see
        type_conversion._dumps_once); a chunk holding a date-time inside a
        list, or a vector column the matrix cannot carry, goes through the
        property-matrix path on its own. Returns None when unavailable/unsuitable
        (a property name that is not a str, a type the text does not carry) so
        the caller falls back to the property-matrix path for the whole input."""
        try:
            vertex_batcher = jpype.JClass("com.arcadedb.python.VertexBatcher")
            declared = set(declared_float_vectors(self._java_db, type_name))
        except Exception:
            return None

        verdict = screen_vertex_rows(rows, declared)
        if verdict is None:
            # a property name that is not a str (json.dumps would write 1 as "1" where the matrix path refuses it), or a type the
            # tagged JSON does not carry (a set, a numpy or pandas value, any subclass, a list of only numbers: the matrix path
            # converts those)
            return None
        tagged, vetted = verdict

        if vetted:
            # every value is an exact scalar the text carries unchanged (screened in C above): the chunks are written without a check
            def dumps(chunk_rows):
                return json_bulk_dumps(chunk_rows, vetted=True)

        else:
            dumps = json_bulk_dumps_tagged if tagged else json_bulk_dumps
        # chunked so huge ingests never materialize one giant JSON string; rows that hold vectors cross in blocks of about
        # _VECTOR_BLOCK_FLOATS floats per crossing, so the float[] buffer of a matrix and what the engine builds from it stay small
        step = self._BULK_CHUNK
        width = vector_width(rows, declared)
        if width:
            step = min(
                step,
                max(self._VECTOR_BLOCK_MIN_ROWS, self._VECTOR_BLOCK_FLOATS // width),
            )
        rids = []
        typed_ok = (
            len(rows) >= _TYPED_MIN_VERTICES
        )  # a call below the floor keeps the text route (see _TYPED_MIN_VERTICES)
        for start in range(0, len(rows), step):
            # the previous chunk's rest rows, text and matrices go before this chunk's are built: two float[] buffers were alive at once
            split = rest = text = typed = names = columns = nulls = packed = None
            chunk = rows[start : start + step]
            split = split_float_vectors(
                self._java_db, type_name, chunk, declared, undeclared=True
            )
            rest = split[0] if split else chunk
            typed = _scalar_columns(rest) if typed_ok else None
            if typed is not None:
                # rows of exact scalars and float vectors: one typed column per property, the RIDs back as one long[]
                names, columns, nulls = typed
                if split:
                    names = names + [str(name) for name in split[1]]
                    columns = columns + list(split[2])
                    nulls = nulls + [None] * len(split[2])
                packed = vertex_batcher.createVerticesColumns(
                    self._java_graph_batch,
                    type_name,
                    *_bridge_columns(names, columns, nulls),
                    len(chunk),
                )
                rids.extend(_rids_from_pairs(packed))
                continue
            text = None
            if declared_scalars_ok(rest, declared):
                try:
                    text = dumps([row or {} for row in rest])
                except (TypeError, ValueError):
                    text = None  # a value the text cannot carry, see the docstring
            if text is None:
                # a list the matrix cannot carry (ragged, a null, not numbers)
                # is left in this chunk, or a value the text would change: the
                # property-matrix path takes the chunk
                java_rids = self._java_graph_batch.createVertices(
                    type_name, self._to_java_property_matrix(chunk)
                )
                rids.extend(str(rid) for rid in java_rids)
                continue
            if split:
                joined = vertex_batcher.createVerticesJson(
                    self._java_graph_batch, type_name, text, split[1], split[2]
                )
            else:
                joined = vertex_batcher.createVerticesJson(
                    self._java_graph_batch, type_name, text
                )
            joined = str(joined)
            if joined:
                rids.extend(joined.split(";"))
        return rids

    def new_edge(
        self,
        source_vertex_or_rid: Any,
        edge_type: str,
        destination_vertex_or_rid: Any,
        **properties: Any,
    ) -> "GraphBatch":
        """Buffer an edge for creation during flush or close.

        Both endpoints must be vertices that exist. A RID of no record raises
        RecordNotFoundError and a RID of another kind of record raises
        ArcadeDBError, each naming the RID, and the edge is not buffered.
        """
        self._check_not_closed()
        from .results import _bridge_class

        try:
            source_rid = self._to_java_rid(source_vertex_or_rid)
            destination_rid = self._to_java_rid(destination_vertex_or_rid)
            edge_batcher = _bridge_class("EdgeBatcher")
            if edge_batcher is not None and None not in (source_rid, destination_rid):
                # a record that was never saved has no RID: newEdge() refuses it below
                edge_batcher.requireEndpoints(
                    self._java_db, source_rid, destination_rid
                )
            if properties:
                self._java_graph_batch.newEdge(
                    source_rid,
                    edge_type,
                    destination_rid,
                    *self._to_java_varargs(properties),
                )
            else:
                self._java_graph_batch.newEdge(source_rid, edge_type, destination_rid)
            return self
        except Exception as e:
            raise ArcadeDBError(
                f"Failed to buffer batch edge '{edge_type}': {e}"
            ) from e

    @staticmethod
    def _rid_text(value) -> str:
        """The RID text of a vertex or document (a record wrapper), or the text of a RID given as a string or a Java ``RID``."""
        get_rid = getattr(value, "get_rid", None)
        return get_rid() if get_rid is not None else str(value)

    def new_edges(
        self,
        source_rids: Any,
        edge_type: str,
        destination_rids: Any,
        properties: Optional[Any] = None,
    ) -> "GraphBatch":
        """
        Buffer many edges with one JPype crossing per call.

        The bulk counterpart of :meth:`new_edge` (which costs one boundary
        crossing per edge — measured ~24x slower than Java-native for large
        edge lists). Each source and destination is a RID string ("#1:0"), a
        Java ``RID``, or a vertex or document, as for :meth:`new_edge`.

        Every endpoint of the call is checked before its first edge is
        buffered, as for :meth:`new_edge`: one that is not an existing vertex
        raises, naming the RID, and no edge of the call is buffered.

        Args:
            source_rids: Sequence of source vertex RIDs.
            edge_type: Edge type name.
            destination_rids: Sequence of destination RIDs (same length).
            properties: Optional sequence of per-edge property dicts (same
                length). Scalars and a list (not one of only numbers), tuple,
                dict, date-time, date, Decimal or bytes value take the bulk
                path (the last ones as tagged values inside the JSON). A list
                of only numbers, a value the text cannot carry (a NaN, an
                integer beyond 64 bits, a date-time inside a list or dict, a
                non-str dict key) or any other type sends the whole call to
                per-edge buffering.
        """
        self._check_not_closed()
        from .results import _bridge_class

        # Read once, so the lengths can be compared before anything is
        # buffered and a fallback to per-edge buffering can start over. zip()
        # stops at the shortest sequence without a word, so a properties list
        # one short used to drop the last edge and none of the paths said so.
        source_rids = list(source_rids)
        destination_rids = list(destination_rids)
        if properties is not None:
            properties = list(properties)
        lengths = [len(source_rids), len(destination_rids)]
        if properties is not None:
            lengths.append(len(properties))
        if len(set(lengths)) != 1:
            names = ["source_rids", "destination_rids", "properties"]
            got = ", ".join(f"{n} {k}" for n, k in zip(names, lengths))
            raise ArcadeDBError(
                f"Failed to buffer batch edges '{edge_type}': source_rids, "
                f"destination_rids and properties must have the same length "
                f"({got})"
            )

        # A property name that is not a str is refused on every path, so look
        # for one before the first edge is buffered: the per-edge fallbacks
        # below would otherwise buffer the edges before it and leave them
        # behind for close() to persist after this call raised.
        for p in properties or ():
            for key in p or ():
                if not isinstance(key, str):
                    raise ArcadeDBError(
                        f"Failed to buffer batch edges '{edge_type}': property "
                        f"names must be str, got {key!r}"
                    )

        edge_batcher = _bridge_class("EdgeBatcher")
        if edge_batcher is None:
            # bridge jar unavailable (warned once): per-edge fallback,
            # documented ~24x slower than the bulk path
            props_iter = properties or [None] * len(source_rids)
            for src, dst, p in zip(source_rids, destination_rids, props_iter):
                self.new_edge(src, edge_type, dst, **(p or {}))
            return self

        try:
            sources = [self._rid_text(r) for r in source_rids]
            dests = [self._rid_text(r) for r in destination_rids]
            # all chunks before the first edge is buffered, so a refused call leaves nothing behind
            for start in range(0, len(sources), self._BULK_CHUNK):
                edge_batcher.requireEndpointsJoined(
                    self._java_db,
                    ";".join(sources[start : start + self._BULK_CHUNK]),
                    ";".join(dests[start : start + self._BULK_CHUNK]),
                )
            if properties is not None and not any(properties):
                # no edge has a property: the same call as no properties at all (a plain newEdge per edge)
                properties = None
            if properties is None:
                # One joined string crosses the boundary in a single bulk
                # copy; a Python list of N strings would be converted
                # element-by-element by JPype and eat the batching win.
                # Chunked so huge ingests never build one giant string.
                for start in range(0, len(sources), self._BULK_CHUNK):
                    edge_batcher.newEdgesJoined(
                        self._java_graph_batch,
                        ";".join(sources[start : start + self._BULK_CHUNK]),
                        edge_type,
                        ";".join(dests[start : start + self._BULK_CHUNK]),
                    )
                return self

            typed = (
                self._typed_edge_columns(properties)
                if len(properties) >= _TYPED_MIN_EDGES
                else None
            )
            if typed is not None:
                # properties of exact scalars: the RIDs cross as the joined texts above, the values as typed columns, one per property
                step = self._BULK_CHUNK
                for k, (names, columns, nulls) in enumerate(typed):
                    start = k * step
                    edge_batcher.newEdgesColumns(
                        self._java_graph_batch,
                        ";".join(sources[start : start + step]),
                        edge_type,
                        ";".join(dests[start : start + step]),
                        *_bridge_columns(names, columns, nulls),
                    )
                return self

            rows = []
            tagged = False  # a value that needs the tagged text; False keeps the untagged code of before
            for src, dst, p in zip(source_rids, destination_rids, properties):
                row = {"_src": self._rid_text(src), "_dst": self._rid_text(dst)}
                for key, value in (p or {}).items():
                    ok = type(key) is str and key not in ("_src", "_dst")
                    if ok and not json_bulk_scalar_ok(value):
                        ok = json_bulk_shape_ok(value)
                        tagged = tagged or ok
                    if not ok:
                        # a type the tagged JSON does not carry (a set, a numpy or
                        # pandas value, a list of only numbers), or a scalar JSON
                        # would change (an integer beyond 64 bits, NaN or Infinity,
                        # a lone surrogate), or a property name that is not a str
                        # (JSON would write 1 as "1"): per-edge fallback preserves
                        # types exactly and refuses the name
                        props_iter = properties
                        for s2, d2, p2 in zip(
                            source_rids, destination_rids, props_iter
                        ):
                            self.new_edge(s2, edge_type, d2, **(p2 or {}))
                        return self
                    row[key] = value
                rows.append(row)

            # Every chunk is written before the first one crosses, so a value the
            # text cannot carry (a NaN, an integer beyond 64 bits or a date-time
            # inside a list or map, a subnormal) can still start the per-edge
            # path over with nothing buffered. The engine's JSON parser reads the
            # text of a subnormal as a DECIMAL, so the untagged text is checked
            # for one as well.
            dumps = json_bulk_dumps_tagged if tagged else json_bulk_dumps
            try:
                texts = [
                    dumps(rows[start : start + self._BULK_CHUNK])
                    for start in range(0, len(rows), self._BULK_CHUNK)
                ]
            except (TypeError, ValueError):
                for s2, d2, p2 in zip(source_rids, destination_rids, properties):
                    self.new_edge(s2, edge_type, d2, **(p2 or {}))
                return self
            for text in texts:
                edge_batcher.newEdgesJson(self._java_graph_batch, edge_type, text)
            return self
        except Exception as e:
            raise ArcadeDBError(
                f"Failed to buffer batch edges '{edge_type}': {e}"
            ) from e

    def _typed_edge_columns(self, properties):
        """The typed columns of every chunk of the edge ``properties``, or None when any chunk is not carried.

        Every chunk is built before the first crosses, so a chunk the typed route cannot carry still sends the whole call down the
        JSON text path with nothing buffered (as the tagged text is written before it crosses). A property named ``_src`` or ``_dst``
        stays on that path, where the rows hold the endpoints under those names.
        """
        chunks = []
        for start in range(0, len(properties), self._BULK_CHUNK):
            columns = _scalar_columns(
                properties[start : start + self._BULK_CHUNK], ("_src", "_dst")
            )
            if columns is None:
                return None
            chunks.append(columns)
        return chunks

    def flush(self) -> "GraphBatch":
        """Flush buffered edges to disk.

        Call it outside your own transactions: from engine 26.10.1 it raises
        ArcadeDBError inside one when edges are buffered, leaving the
        transaction and the buffer as they were, and so do new_edge() and
        new_edges() when the buffer fills and flushes. On 26.9.1 and earlier
        they commit the transaction open on this thread, yours included
        (ArcadeData/arcadedb#9242).
        """
        self._check_not_closed()
        try:
            self._java_graph_batch.flush()
            return self
        except Exception as e:
            raise ArcadeDBError(f"Failed to flush GraphBatch: {e}") from e

    def close(self) -> None:
        """Flush remaining work and finalize deferred incoming edges.

        Leaving a ``with`` block calls this. Call it outside your own
        transactions: from engine 26.10.1, inside one with work still pending,
        it raises ArcadeDBError and the batch stays open, so a later close()
        after your transaction ends writes that work. On 26.9.1 and earlier it
        commits the transaction open on this thread, yours included
        (ArcadeData/arcadedb#9242).
        """
        if self._closed:
            return
        refused = False
        try:
            self._java_graph_batch.close()
        except Exception as e:
            # A close the engine refused because of the caller's transaction
            # released nothing: the batch is still open with its work pending,
            # and marking the wrapper closed would make the retry a no-op that
            # drops that work and keeps the database's batch guard held.
            refused = self._is_callers_transaction_refusal(e)
            raise ArcadeDBError(f"Failed to close GraphBatch: {e}") from e
        finally:
            if not refused:
                self._closed = True

    def _is_callers_transaction_refusal(self, error: Exception) -> bool:
        """True when the engine refused a call because the caller has a
        transaction open (IllegalStateException, ArcadeData/arcadedb#9242)."""
        return isinstance(
            error, jpype.JClass("java.lang.IllegalStateException")
        ) and bool(self._java_db.isTransactionActive())

    def get_total_edges_created(self) -> int:
        self._check_not_closed()
        return int(self._java_graph_batch.getTotalEdgesCreated())

    def get_buffered_edge_count(self) -> int:
        self._check_not_closed()
        return int(self._java_graph_batch.getBufferedEdgeCount())

    def get_deferred_incoming_edge_count(self) -> int:
        self._check_not_closed()
        return int(self._java_graph_batch.getDeferredIncomingEdgeCount())

    def _check_not_closed(self):
        if self._closed:
            raise ArcadeDBError("GraphBatch is closed")

    @classmethod
    def _to_java_wal_flush(cls, mode: str):
        normalized_mode = mode.lower()
        if normalized_mode not in cls._VALID_WAL_FLUSH_MODES:
            raise ValueError(
                f"Invalid wal_flush mode: {mode}. Must be one of: "
                f"{list(cls._VALID_WAL_FLUSH_MODES.keys())}"
            )

        FlushType = jpype.JClass("com.arcadedb.engine.WALFile$FlushType")
        return getattr(FlushType, cls._VALID_WAL_FLUSH_MODES[normalized_mode])

    def _unwrap_record(self, record):
        java_document = getattr(record, "_java_document", None)
        return java_document if java_document is not None else record

    def _to_java_varargs(self, properties: dict[str, Any]) -> list[Any]:
        varargs = []
        for key, value in properties.items():
            varargs.append(key)
            varargs.append(convert_python_to_java(value))
        return varargs

    def _to_java_property_matrix(
        self, properties_iterable: Iterable[Optional[dict[str, Any]]]
    ):
        rows = []
        for properties in properties_iterable:
            if properties is None:
                rows.append(None)
                continue
            if not isinstance(properties, dict):
                raise TypeError("create_vertices() property rows must be dicts or None")
            row = self._to_java_varargs(properties)
            rows.append(jpype.JArray(jpype.JObject)(row))

        return jpype.JArray(jpype.JObject[:])(rows)

    def _to_java_rid(self, value):
        value = self._unwrap_record(value)
        if hasattr(value, "getIdentity"):
            return value.getIdentity()
        if isinstance(value, str):
            RID = jpype.JClass("com.arcadedb.database.RID")
            return RID(value)
        if isinstance(value, Document):
            return value.get_identity()
        return value
