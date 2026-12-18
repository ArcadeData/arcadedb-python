"""
ArcadeDB Python Bindings - Graph API Wrappers

Wrappers for Document, Vertex, and Edge objects.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import jpype

from .callbacks import raise_pending_interrupt
from .exceptions import ArcadeDBError
from .type_conversion import convert_java_to_python, convert_python_to_java

if TYPE_CHECKING:
    from .core import Database

_GRAPH_CLASSES = None


def _graph_classes():
    """``(com.arcadedb.graph.Vertex, com.arcadedb.graph.Edge)``, resolved on first use."""
    global _GRAPH_CLASSES
    if _GRAPH_CLASSES is None:
        _GRAPH_CLASSES = (
            jpype.JClass("com.arcadedb.graph.Vertex"),
            jpype.JClass("com.arcadedb.graph.Edge"),
        )
    return _GRAPH_CLASSES


_GRAPH_CALLS = None


def _graph_calls():
    """``com.arcadedb.python.GraphCalls`` from the bridge jar; None (with the
    bridge's usual one warning) when the jar is missing, which sends the caller
    down the plain path."""
    global _GRAPH_CALLS
    if _GRAPH_CALLS is None:
        from .results import _bridge_class

        _GRAPH_CALLS = _bridge_class("GraphCalls") or False
    return _GRAPH_CALLS or None


def _reader_calls():
    """``(ReaderCalls, results)``: the ``com.arcadedb.python.ReaderCalls`` bridge class
    (None, with the bridge's usual one warning, when the jar is missing, which sends the
    caller down the plain path) and the ``results`` module that holds the readers of its
    text. The class is looked up on every call, as ``results._bridge_class`` caches it:
    the JVM may not have started yet, and an answer given then must not stick."""
    from . import results

    return results._bridge_class("ReaderCalls"), results


class Document:
    """Wrapper for ArcadeDB Document.

    A record read from the database keeps the ``Database`` it came from alive:
    the engine loads a record's properties lazily, so the record is only as
    good as its database. Once that database is closed, reading the record
    raises ArcadeDBError instead of returning empty values.
    """

    def __init__(self, java_document: Any, database: Optional["Database"] = None):
        self._java_document = java_document
        self._database = database  # strong reference, see the class docstring
        self._property_names_cache: Optional[Tuple[str, ...]] = None

    def _check_open(self) -> None:
        database = self._database
        if database is not None and database._closed:
            raise ArcadeDBError(
                "Database is closed: a record cannot be read after its "
                "database was closed. Read what you need before closing it."
            )

    def _property_names_tuple(self) -> Tuple[str, ...]:
        self._check_open()
        if self._property_names_cache is None:
            reader, results = _reader_calls()
            if reader is not None:
                # the names as one JSON text instead of one JPype read per name
                self._property_names_cache = results._loads_names(
                    reader.documentNames(self._java_document)
                )
            else:
                self._property_names_cache = tuple(
                    str(name) for name in self._java_document.getPropertyNames()
                )
        return self._property_names_cache

    @staticmethod
    def wrap(
        java_record: Any, database: Optional["Database"] = None
    ) -> Optional["Document"]:
        """
        Wrap a Java Record object in the appropriate Python wrapper.

        Args:
            java_record: Java Record, Vertex, Edge, or Document object
            database: The ``Database`` the record was read from, kept alive by
                the wrapper and checked on every read (None: no check)

        Returns:
            Document, Vertex, or Edge wrapper
        """
        if java_record is None:
            return None

        # Class handles are resolved once: the JClass lookup and the getClass().getName()
        # crossings this used to repeat per record cost more than the wrapping itself.
        # A record that is an instance of the Java interface is a Vertex or an Edge whatever
        # its concrete class is called.
        vertex_class, edge_class = _graph_classes()
        if isinstance(java_record, vertex_class):
            return Vertex(java_record, database)
        if isinstance(java_record, edge_class):
            return Edge(java_record, database)
        return Document(java_record, database)

    def get(self, name: str, convert_types: bool = True) -> Any:
        """Get property value."""
        value = self.get_raw(name)
        if convert_types:
            return convert_java_to_python(value)
        return value

    def get_raw(self, name: str) -> Any:
        """Get property value without Java-to-Python conversion."""
        self._check_open()
        # One crossing and one scan of the record: get() answers null for a property the record
        # does not have, as it does for one set to null, and None is what Python reads either way.
        # (has() then get() was two crossings and two scans; has() still tells the two apart.)
        return self._java_document.get(name)

    def set(self, name: str, value: Any) -> "Document":
        """Set property value. If object is immutable, raises an error."""
        # Check if document is mutable
        if not hasattr(self._java_document, "set"):
            raise AttributeError(
                f"{type(self._java_document).__name__} is immutable. "
                "Call .modify() first to get a mutable version."
            )
        self._java_document.set(name, convert_python_to_java(value))
        # a new property is a new name: the names read before this call are stale
        self._property_names_cache = None
        return self

    def save(self) -> "Document":
        """Save the document.

        Raises:
            ArcadeDBError: If the engine refuses the write (no transaction, a duplicate key,
                a read-only database, a ``before_*`` callback that raised).
            ArcadeDBError: If another transaction changed the record after it was read
                (``ConcurrentModificationException`` in the message; the native build raises the same error).
        """
        try:
            self._java_document.save()
        except jpype.JException as e:
            error = ArcadeDBError(f"Failed to save record: {e}")
            error.__cause__ = e
            raise_pending_interrupt(error, e)
            raise error from e
        return self

    def delete(self) -> None:
        """Delete the record. Like every write, it needs an active transaction.

        A query row is a ``Result``, not a record: reach the record with
        ``result.get_element()`` (or ``db.lookup_by_rid()``) and delete that.

        Raises:
            ArcadeDBError: If the engine refuses the delete (no transaction, a read-only
                database, a ``before_delete`` callback that raised).
        """
        try:
            self._java_document.delete()
        except jpype.JException as e:
            error = ArcadeDBError(f"Failed to delete record: {e}")
            error.__cause__ = e
            raise_pending_interrupt(error, e)
            raise error from e

    def modify(self) -> "Document":
        """Get mutable version for updates."""
        self._check_open()
        return Document(self._java_document.modify(), self._database)

    def has_property(self, name: str) -> bool:
        """Check if property exists."""
        self._check_open()
        return self._java_document.has(name)

    def get_property_names(self) -> List[str]:
        """Get all property names."""
        return list(self._property_names_tuple())

    def get_identity(self) -> Any:
        """Get record identity (RID)."""
        return self._java_document.getIdentity()

    def to_dict(self, convert_types: bool = True) -> Dict[str, Any]:
        """Convert to dictionary."""
        if convert_types:
            reader, results = _reader_calls()
            if reader is not None:
                # One crossing for the whole record, and no JPype read of a name
                # or a value: Java writes it as the typed JSON of TypedRows, the
                # values keep the types convert_java_to_python gives them.
                self._check_open()
                row = results._loads_typed_row(reader.documentJson(self._java_document))
                # the names of this read, so a property set since an earlier
                # read is not missing from get_property_names()
                self._property_names_cache = tuple(row)
                return row
        property_names = self._property_names_tuple()  # checks the database
        if not convert_types:
            return {name: self._java_document.get(name) for name in property_names}
        return {
            name: convert_java_to_python(self._java_document.get(name))
            for name in property_names
        }

    def get_rid(self) -> str:
        """Get Record ID."""
        # Two JPype operations (``getIdentity()``, then ``str()`` of the RID). A bridge call would be two as well (the static call and the
        # conversion of the String it returns) plus the lookup of the bridge class, so there is none here: the timed A/B of a one-call
        # version read 1.6 times slower per call (ArcadeData/arcadedb-python#395, figure ``j_rid_docobj_100k``).
        return str(self._java_document.getIdentity())

    def get_java_document(self) -> Any:
        """Expose the wrapped Java document for internal integrations."""
        return self._java_document

    def get_type_name(self) -> str:
        """Get type name."""
        self._check_open()
        return str(self._java_document.getTypeName())

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} rid={self.get_rid()} "
            f"type={self.get_type_name()}>"
        )


class Vertex(Document):
    """Wrapper for ArcadeDB Vertex."""

    def modify(self) -> "Vertex":
        """Get mutable version for updates."""
        self._check_open()
        return Vertex(self._java_document.modify(), self._database)

    def new_edge(self, label: str, target: "Vertex", **kwargs: Any) -> "Edge":
        """
        Create an edge to another vertex.

        Note: Whether the edge is bidirectional is determined by the EdgeType schema
        definition, not by a per-call parameter. Use schema.create_edge_type() to
        control bidirectionality at the type level.

        Both vertices are resolved by record id inside the active transaction,
        so a vertex object read in an earlier transaction (or before an earlier
        edge was committed) can still create edges; the object itself is not
        refreshed.

        Args:
            label: Edge label (type)
            target: Target vertex (Python Vertex or Java vertex object)
            **kwargs: Edge properties

        Returns:
            The created Edge object

        Example:
            >>> edge = alice.new_edge("Follows", bob, since="2024-01-01")
        """
        self._check_open()
        # Extract Java vertex if Python wrapper is provided
        target_java = (
            target.get_java_document() if isinstance(target, Vertex) else target
        )

        # Convert kwargs to flat list of [key, value, key, value...]
        props = []
        for k, v in kwargs.items():
            props.append(k)
            props.append(convert_python_to_java(v))

        database = self._database
        calls = _graph_calls()
        if calls is not None:
            # One crossing: GraphCalls.newEdge resolves both ends by record id inside the active
            # transaction (see there), and the engine decides bidirectionality from the EdgeType.
            java_edge = calls.newEdge(
                database._java_db if database is not None else None,
                self._java_document,
                label,
                target_java,
                *props,
            )
            return Edge(java_edge, database)
        # The bridge jar is missing (see _graph_calls): the plain path, seven calls. A vertex object
        # is the state it had when it was read. The first edge of a vertex rewrites its record (the
        # head chunk of its edge list), so an object read before that commit would make the engine's
        # update fail with ConcurrentModificationException. Resolve both ends by record id inside
        # the active transaction, as the native build does: the source is looked up (one lookup),
        # the target goes in as its id and the engine loads it.
        source_java = self._java_document
        source_rid = source_java.getIdentity()
        if source_rid is not None and source_rid.isValid() and database is not None:
            source_java = database._java_db.lookupByRID(source_rid, True).asVertex()
        if hasattr(target_java, "getIdentity"):
            target_rid = target_java.getIdentity()
            if target_rid is not None and target_rid.isValid():
                target_java = target_rid
        # bidirectional is determined by the EdgeType schema
        return Edge(source_java.newEdge(label, target_java, *props), database)

    def get_out_edges(self, *labels: str) -> List["Edge"]:
        """Get outgoing edges."""
        self._check_open()
        calls = _graph_calls()
        if calls is not None:
            # every edge in one crossing instead of a hasNext and a next each
            database = self._database
            return [
                Edge(edge, database)
                for edge in calls.outEdges(self._java_document, *labels)
            ]
        direction = jpype.JClass("com.arcadedb.graph.Vertex$DIRECTION").OUT
        java_edges = (
            self._java_document.getEdges(direction, *labels)
            if labels
            else self._java_document.getEdges(direction)
        )
        return [Edge(edge, self._database) for edge in java_edges]

    def get_in_edges(self, *labels: str) -> List["Edge"]:
        """Get incoming edges."""
        self._check_open()
        calls = _graph_calls()
        if calls is not None:
            # every edge in one crossing instead of a hasNext and a next each
            database = self._database
            return [
                Edge(edge, database)
                for edge in calls.inEdges(self._java_document, *labels)
            ]
        direction = jpype.JClass("com.arcadedb.graph.Vertex$DIRECTION").IN
        java_edges = (
            self._java_document.getEdges(direction, *labels)
            if labels
            else self._java_document.getEdges(direction)
        )
        return [Edge(edge, self._database) for edge in java_edges]

    def get_both_edges(self, *labels: str) -> List["Edge"]:
        """Get both incoming and outgoing edges."""
        self._check_open()
        calls = _graph_calls()
        if calls is not None:
            # every edge in one crossing instead of a hasNext and a next each
            database = self._database
            return [
                Edge(edge, database)
                for edge in calls.bothEdges(self._java_document, *labels)
            ]
        direction = jpype.JClass("com.arcadedb.graph.Vertex$DIRECTION").BOTH
        java_edges = (
            self._java_document.getEdges(direction, *labels)
            if labels
            else self._java_document.getEdges(direction)
        )
        return [Edge(edge, self._database) for edge in java_edges]


class Edge(Document):
    """Wrapper for ArcadeDB Edge."""

    def modify(self) -> "Edge":
        """Get mutable version for updates."""
        self._check_open()
        return Edge(self._java_document.modify(), self._database)

    def get_in(self) -> Vertex:
        """Get incoming vertex."""
        self._check_open()
        return Vertex(self._java_document.getInVertex(), self._database)

    def get_out(self) -> Vertex:
        """Get outgoing vertex."""
        self._check_open()
        return Vertex(self._java_document.getOutVertex(), self._database)
