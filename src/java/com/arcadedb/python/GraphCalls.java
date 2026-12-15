/*
 * Python-bindings bridge: per-call glue for graph traversal and vector search results.
 *
 * Same idea as DbCalls: a JPype call costs a few microseconds of dispatch, so the paths that make one call per edge
 * or per hit are dominated by the number of calls. Iterating the Iterable that Vertex.getEdges() returns took a
 * hasNext() and a next() crossing per edge, and wrapping a vector search hit took getFirst(), getSecond(), and the
 * record lookup. These return the same objects in one crossing, as arrays whose elements Python reads without method
 * dispatch.
 *
 * Compiled into arcadedb-python-bridge.jar during the wheel build and consumed by Vertex.get_out_edges() and its
 * siblings and by the vector index search methods in the Python bindings.
 */
package com.arcadedb.python;

import com.arcadedb.database.Database;
import com.arcadedb.database.Identifiable;
import com.arcadedb.database.RID;
import com.arcadedb.exception.RecordNotFoundException;
import com.arcadedb.graph.Edge;
import com.arcadedb.graph.Vertex;
import com.arcadedb.utility.Pair;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public final class GraphCalls {

  private GraphCalls() {
  }

  private static Edge[] drain(final Iterable<Edge> edges) {
    final List<Edge> list = new ArrayList<>();
    for (final Edge edge : edges)
      list.add(edge);
    return list.toArray(new Edge[0]);
  }

  /** The edges of {@code vertex.getEdges(Vertex.DIRECTION.OUT, labels)}, in iteration order. */
  public static Edge[] outEdges(final Vertex vertex, final String... labels) {
    return drain(vertex.getEdges(Vertex.DIRECTION.OUT, labels));
  }

  /** The edges of {@code vertex.getEdges(Vertex.DIRECTION.IN, labels)}, in iteration order. */
  public static Edge[] inEdges(final Vertex vertex, final String... labels) {
    return drain(vertex.getEdges(Vertex.DIRECTION.IN, labels));
  }

  /** The edges of {@code vertex.getEdges(Vertex.DIRECTION.BOTH, labels)}, in iteration order. */
  public static Edge[] bothEdges(final Vertex vertex, final String... labels) {
    return drain(vertex.getEdges(Vertex.DIRECTION.BOTH, labels));
  }

  /**
   * {@code Vertex.new_edge()} in one crossing. Both ends are resolved by record id inside the active transaction: a vertex object is the
   * state it had when it was read, and the first edge of a vertex rewrites its record (the head chunk of its edge list), so an object read
   * before that commit would make the engine's update fail with ConcurrentModificationException. The source is looked up again by its
   * identity (when it has a valid one and a database is given, else it is used as it is), the target goes in as its identity when that is
   * valid and the engine loads it. Whether the edge is bidirectional is the EdgeType's. Python made seven calls for this
   * (getIdentity, isValid, lookupByRID, asVertex, getIdentity, isValid, newEdge).
   */
  public static Edge newEdge(final Database db, final Vertex source, final String label, final Identifiable target, final Object... props) {
    Vertex from = source;
    final RID sourceRid = source.getIdentity();
    if (db != null && sourceRid != null && sourceRid.isValid())
      from = db.lookupByRID(sourceRid, true).asVertex();
    Identifiable to = target;
    if (target != null) {
      final RID targetRid = target.getIdentity();
      if (targetRid != null && targetRid.isValid())
        to = targetRid;
    }
    return from.newEdge(label, to, props);
  }

  /**
   * A set of RIDs from their text, for the {@code allowed_rids} filter of a vector search: building it from Python took a RID
   * constructor call and an {@code add} call per RID (about 5 microseconds each), here the strings cross as one array.
   */
  public static Set<RID> ridSet(final String[] rids) {
    final Set<RID> set = new HashSet<>(Math.max(16, (int) (rids.length / 0.75f) + 1));
    for (final String rid : rids)
      set.add(new RID(rid));
    return set;
  }

  /**
   * {@code LSMVectorIndex.followRankedRecord(Pair)} of an engine with ArcadeData/arcadedb PR 15431, or null on an engine
   * without it (26.12.1 and earlier). Looked up by reflection so the bridge loads on both.
   */
  private static final Method FOLLOW_RANKED_RECORD = followRankedRecordMethod();

  private static Method followRankedRecordMethod() {
    try {
      return Class.forName("com.arcadedb.index.vector.LSMVectorIndex").getMethod("followRankedRecord", Pair.class);
    } catch (final ReflectiveOperationException | LinkageError e) {
      return null;
    }
  }

  /**
   * Whether the record just read at the RID of {@code pair} is the one the search ranked, asked AFTER the read: the answer of
   * {@code LSMVectorIndex.followRankedRecord} is null when a delete freed the RID and another record took it, which the pair
   * alone ({@code (RID, score)}) cannot tell. True on an engine without the method.
   */
  private static boolean stillTheRankedRecord(final Pair<?, ?> pair) {
    if (FOLLOW_RANKED_RECORD == null)
      return true;
    try {
      return FOLLOW_RANKED_RECORD.invoke(null, pair) != null;
    } catch (final ReflectiveOperationException e) {
      throw new IllegalStateException(e);
    }
  }

  /**
   * The records and scores of vector search hits: for each {@code Pair<RID, Float>}, {@code db.lookupByRID(rid, true)}
   * and the score as a double. Returns {@code {Object[] records, double[] scores}}; a record is null where the engine
   * returned null, where the record was deleted since the ranking, or where the record read is not the one the search ranked (a delete freed its RID and an insert took
   * it, ArcadeData/arcadedb#15392), so the caller can name that hit.
   */
  public static Object[] hits(final Database db, final Iterable<?> pairs) {
    final List<Object> records = new ArrayList<>();
    final List<Double> scores = new ArrayList<>();
    for (final Object item : pairs) {
      final Pair<?, ?> pair = (Pair<?, ?>) item;
      Object record;
      try {
        record = db.lookupByRID((RID) pair.getFirst(), true);
      } catch (final RecordNotFoundException e) {
        record = null; // deleted since the ranking: this hit only, the others keep their records
      }
      records.add(record != null && stillTheRankedRecord(pair) ? record : null);
      scores.add(((Number) pair.getSecond()).doubleValue());
    }
    final double[] s = new double[scores.size()];
    for (int i = 0; i < s.length; i++)
      s[i] = scores.get(i);
    return new Object[] { records.toArray(), s };
  }
}
