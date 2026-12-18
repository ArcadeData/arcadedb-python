/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Coverage entry points of the Python native backend that are not the DSL core (ArcadeNative): GraphBatch, the async executor,
 * database settings, import and export, and the Java->Python upcall (async callbacks, Python functions in SQL).
 * Same reply convention as ArcadeNative: a malloc'd JSON text, {"ok":true,...} or {"ok":false,"error":..,"cls":..,"chain":..}.
 *
 * Upcalls. Python registers ONE ctypes function pointer with arcadedbpy_set_upcall: void fn(long id, CCharPointer json, void **out).
 * `id` names a Python-side callback, `json` is the message, the JSON reply is written to *out as memory from arcadedbpy_alloc
 * (left NULL for no reply); Java copies the text and frees it. The call is a transition-to-native C function pointer call, so the
 * isolate can run a safepoint or a GC while the Python callback holds the GIL and calls back into the library on its thread.
 * ctypes takes the GIL itself (PyGILState_Ensure) when a foreign Java thread (an async writer) or the engine thread inside a
 * query calls the pointer.
 */
package org.humemai.nativelib;

import com.arcadedb.database.Database;
import com.arcadedb.database.DatabaseInternal;
import com.arcadedb.database.Document;
import com.arcadedb.database.DocumentCallback;
import com.arcadedb.database.Identifiable;
import com.arcadedb.database.MutableDocument;
import com.arcadedb.database.Record;
import com.arcadedb.database.RecordEvents;
import com.arcadedb.database.RID;
import com.arcadedb.database.async.DatabaseAsyncExecutor;
import com.arcadedb.database.async.ErrorCallback;
import com.arcadedb.database.async.OkCallback;
import com.arcadedb.database.async.NewEdgeCallback;
import com.arcadedb.engine.ErrorRecordCallback;
import com.arcadedb.engine.WALFile;
import com.arcadedb.event.AfterRecordCreateListener;
import com.arcadedb.event.AfterRecordDeleteListener;
import com.arcadedb.event.AfterRecordUpdateListener;
import com.arcadedb.event.BeforeRecordCreateListener;
import com.arcadedb.event.BeforeRecordDeleteListener;
import com.arcadedb.event.BeforeRecordUpdateListener;
import com.arcadedb.exception.DatabaseOperationException;
import com.arcadedb.exception.RecordNotFoundException;
import com.arcadedb.function.CypherBuiltinFunctions;
import com.arcadedb.function.CypherFunctionRegistry;
import com.arcadedb.function.FunctionRegistry;
import com.arcadedb.function.sql.DefaultSQLFunctionFactory;
import com.arcadedb.index.IndexCursor;
import com.arcadedb.index.IndexInternal;
import com.arcadedb.index.TypeIndex;
import com.arcadedb.index.vector.LSMVectorIndex;
import com.arcadedb.schema.LSMVectorIndexMetadata;
import com.arcadedb.serializer.json.JSONObject;
import com.arcadedb.utility.Pair;
import com.arcadedb.function.sql.SQLFunctionAbstract;
import com.arcadedb.graph.Edge;
import com.arcadedb.graph.GraphBatch;
import com.arcadedb.graph.MutableVertex;
import com.arcadedb.graph.Vertex;
import com.arcadedb.integration.exporter.Exporter;
import com.arcadedb.integration.importer.Importer;
import com.arcadedb.query.sql.executor.CommandContext;
import com.arcadedb.query.sql.executor.InternalResultSet;
import com.arcadedb.query.sql.executor.ResultInternal;
import com.arcadedb.query.sql.executor.ResultSet;
import com.arcadedb.schema.DocumentType;
import com.arcadedb.schema.EdgeType;
import com.arcadedb.schema.VertexType;
import org.graalvm.nativeimage.IsolateThread;
import org.graalvm.nativeimage.UnmanagedMemory;
import org.graalvm.nativeimage.c.function.CEntryPoint;
import org.graalvm.nativeimage.c.function.CFunctionPointer;
import org.graalvm.nativeimage.c.function.InvokeCFunctionPointer;
import org.graalvm.nativeimage.c.type.CCharPointer;
import org.graalvm.nativeimage.c.type.CFloatPointer;
import org.graalvm.nativeimage.c.type.CTypeConversion;
import org.graalvm.word.Pointer;
import org.graalvm.word.WordFactory;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;

public final class NativeExtras {
  private NativeExtras() {
  }

  // ---- the upcall

  interface PyCallback extends CFunctionPointer {
    @InvokeCFunctionPointer
    void invoke(long id, CCharPointer json, Pointer out);
  }

  private static volatile long upcallPointer;

  @CEntryPoint(name = "arcadedbpy_set_upcall")
  public static void setUpcall(final IsolateThread thread, final PyCallback fn) {
    upcallPointer = fn.rawValue();
  }

  /** Calls the Python callback `id` with `json`; the reply text, or null when Python returned NULL. */
  static String upcall(final long id, final String json) {
    final long raw = upcallPointer;
    if (raw == 0)
      throw new IllegalStateException("no Python callback is registered (arcadedbpy_set_upcall)");
    final PyCallback fn = WordFactory.pointer(raw);
    // The reply comes back through *out, which is zeroed here, never through the return value of the call: a callback that
    // fails before it writes (a Ctrl-C raised as Python enters it) leaves a NULL, where a C return value would be whatever the
    // return register held.
    final Pointer out = UnmanagedMemory.malloc(8);
    out.writeLong(0, 0L);
    try (CTypeConversion.CCharPointerHolder in = CTypeConversion.toCString(json)) {
      fn.invoke(id, in.get(), out);
      final CCharPointer reply = out.readWord(0);
      if (reply.isNull())
        return null;
      try {
        return CTypeConversion.toJavaString(reply);
      } finally {
        UnmanagedMemory.free(reply); // memory of arcadedbpy_alloc, the only kind Python writes into *out
      }
    } finally {
      UnmanagedMemory.free(out);
    }
  }

  /**
   * Memory for the reply of a Python callback (see upcall: Java copies the text and frees it). Python cannot keep the reply in
   * its own memory: a callback on a Java thread (an async writer) ends its Python thread state when it returns, and that frees
   * what the state held before Java has read the text.
   */
  @CEntryPoint(name = "arcadedbpy_alloc")
  public static CCharPointer alloc(final IsolateThread thread, final long size) {
    return UnmanagedMemory.malloc(WordFactory.unsigned(size));
  }

  /**
   * A callback failure that must not stop an async writer: logged, not lost. It goes through java.util.logging, never to System.err:
   * on Windows the image caches the OS handle of stdout and stderr at start-up, and a host that redirects fd 1 or 2 afterwards (pytest
   * capture, a service) closes that handle, so a database file opened later can get the same handle value and receive the text.
   */
  static void swallowed(final String where, final Throwable t) {
    Logger.getLogger("org.humemai.nativelib").log(Level.WARNING, "[arcadedb-native] " + where + " failed: " + t);
  }

  /** Calls Python with an event whose reply nobody reads; a Python exception (reported in the reply) is logged, not lost. */
  static void fire(final String where, final long cb, final String message) {
    final String reply = upcall(cb, message);
    if (reply != null && reply.startsWith("{\"error\""))
      swallowed(where, new RuntimeException(reply));
  }

  /** Calls Python with an event whose reply is {"v":bool}: true (or no answer) goes on, false stops. */
  @SuppressWarnings("unchecked")
  static boolean goOn(final String where, final long cb, final String message) {
    final String reply = upcall(cb, message);
    if (reply == null)
      return true;
    final Map<String, Object> r = (Map<String, Object>) Json.parse(reply);
    if (r.get("error") != null) {
      swallowed(where, new RuntimeException(reply));
      return false;
    }
    return !Boolean.FALSE.equals(r.get("v"));
  }

  private static String event(final String kind, final String body) {
    return "{\"k\":\"" + kind + "\"" + (body.isEmpty() ? "" : "," + body) + "}";
  }

  private static String errorBody(final Throwable t) {
    final StringBuilder sb = new StringBuilder("\"err\":");
    sb.append(ArcadeNative.errorJson(t));
    return sb.toString();
  }

  // ---- small helpers

  @SuppressWarnings("unchecked")
  private static Map<String, Object> args(final CCharPointer json) {
    final String text = ArcadeNative.str(json);
    if (text == null || text.isEmpty())
      return new HashMap<>();
    return (Map<String, Object>) Json.parse(text);
  }

  private static int intOf(final Object v, final int def) {
    return v instanceof Number n ? n.intValue() : def;
  }

  private static final Object[] NO_PROPS = new Object[0]; // never written to: one shared array for every property-less edge and vertex

  /**
   * Edges without properties from two ';'-joined RID texts ("#12:34;#12:35"), as EdgeBatcher.newEdgesJoined does on the JPype path, but
   * each RID is read straight from the text into the engine's RID(bucket, position): no substring, split array or per-RID String.
   */
  static void newEdgesJoined(final GraphBatch batch, final String src, final String type, final String dst) {
    if (src.isEmpty() && dst.isEmpty())
      return;
    int a = 0, b = 0;
    while (true) {
      int ae = src.indexOf(';', a), be = dst.indexOf(';', b);
      if (ae < 0)
        ae = src.length();
      if (be < 0)
        be = dst.length();
      batch.newEdge(rid(src, a, ae), type, rid(dst, b, be), NO_PROPS);
      final boolean lastSrc = ae >= src.length(), lastDst = be >= dst.length();
      if (lastSrc != lastDst)
        throw new IllegalArgumentException("source_rids and destination_rids differ in length");
      if (lastSrc)
        return;
      a = ae + 1;
      b = be + 1;
    }
  }

  /**
   * Refuses an endpoint that is not an existing vertex, as EdgeBatcher does on the JPype path (ArcadeData/arcadedb-python#506):
   * GraphBatch.newEdge() takes its endpoints on trust, and a flush or close that gets a bad one leaves the whole load unreachable.
   */
  private static void requireVertex(final Database db, final RID rid) {
    if (!db.existsRecord(rid))
      throw new RecordNotFoundException("Vertex " + rid + " does not exist", rid);
    if (!(db.getSchema().getTypeByBucketId(rid.getBucketId()) instanceof VertexType))
      throw new IllegalArgumentException("Record " + rid + " is not a vertex");
  }

  /** requireVertex for every RID of a ';'-joined text. */
  private static void requireVertices(final Database db, final String joined) {
    for (int from = 0; from < joined.length(); ) {
      int to = joined.indexOf(';', from);
      if (to < 0)
        to = joined.length();
      requireVertex(db, rid(joined, from, to));
      from = to + 1;
    }
  }

  /** The RID of "#bucket:position" in text[from, to) (the '#' is optional); anything else goes through RID(String), which refuses it. */
  private static RID rid(final String text, final int from, final int to) {
    int p = from;
    if (p < to && text.charAt(p) == '#')
      p++;
    long bucket = 0, position = 0;
    int digits = p;
    while (p < to && text.charAt(p) >= '0' && text.charAt(p) <= '9' && p - digits < 9)
      bucket = bucket * 10 + (text.charAt(p++) - '0');
    if (p == digits || p >= to || text.charAt(p) != ':')
      return new RID(text.substring(from, to));
    digits = ++p;
    while (p < to && text.charAt(p) >= '0' && text.charAt(p) <= '9' && p - digits < 18)
      position = position * 10 + (text.charAt(p++) - '0');
    if (p == digits || p != to)
      return new RID(text.substring(from, to));
    return new RID((int) bucket, position);
  }

  static Object[] varargs(final Object props) {
    if (!(props instanceof Map<?, ?> m) || m.isEmpty())
      return NO_PROPS;
    final Object[] out = new Object[m.size() * 2];
    int i = 0;
    for (final Map.Entry<?, ?> e : m.entrySet()) {
      out[i++] = e.getKey();
      out[i++] = e.getValue();
    }
    return out;
  }

  /**
   * The float32 vector columns of create_vertices rows: vecs is {"names": [..], "dims": [..], "offs": [..]} and the side buffer holds, for
   * column c, one vector after the other (rows * dims[c] floats) from float offset offs[c]. Row i gets the property names[c] as a float[]
   * of its slice, appended to its property array: the float[] that a {"\u0001":["B",offset,count]} tag per row gave, from one matrix and
   * no tag per row. A null or empty vecs leaves the rows as they are.
   */
  private static void withVectors(final List<Object[]> flats, final Object vecs, final long buf, final long bufFloats) {
    if (!(vecs instanceof Map<?, ?> v))
      return;
    final List<?> names = (List<?>) v.get("names"), dims = (List<?>) v.get("dims"), offs = (List<?>) v.get("offs");
    final int columns = names.size(), rows = flats.size();
    if (columns == 0)
      return;
    if (buf == 0 || dims.size() != columns || offs.size() != columns)
      throw new IllegalArgumentException("vector columns without a matching side buffer");
    final int[] dim = new int[columns];
    final long[] off = new long[columns];
    for (int c = 0; c < columns; c++) {
      dim[c] = ((Number) dims.get(c)).intValue();
      off[c] = ((Number) offs.get(c)).longValue();
      if (dim[c] < 1 || off[c] < 0 || off[c] + (long) rows * dim[c] > bufFloats)
        throw new IllegalArgumentException("vector column outside the side buffer");
    }
    final CFloatPointer fp = WordFactory.pointer(buf);
    for (int i = 0; i < rows; i++) {
      final Object[] row = flats.get(i);
      final Object[] grown = Arrays.copyOf(row, row.length + 2 * columns);
      for (int c = 0; c < columns; c++) {
        final float[] f = new float[dim[c]];
        final int base = (int) (off[c] + (long) i * dim[c]);
        for (int k = 0; k < dim[c]; k++)
          f[k] = fp.read(base + k);
        grown[row.length + 2 * c] = names.get(c);
        grown[row.length + 2 * c + 1] = f;
      }
      flats.set(i, grown);
    }
  }

  static String ridList(final RID[] rids) {
    final StringBuilder sb = new StringBuilder("[");
    for (int i = 0; i < rids.length; i++) {
      if (i > 0)
        sb.append(',');
      sb.append('"').append(rids[i]).append('"');
    }
    return sb.append(']').toString();
  }

  private static WALFile.FlushType flushType(final String name) {
    return WALFile.FlushType.valueOf(name);
  }

  // ---- database settings: op wal_flush | read_your_writes | auto_transaction ; value "" reads (where the engine can)

  @CEntryPoint(name = "arcadedbpy_dbset")
  public static CCharPointer dbSet(final IsolateThread thread, final long h, final CCharPointer op, final CCharPointer value) {
    try {
      final Database db = ArcadeNative.db(h);
      final String o = ArcadeNative.str(op);
      final String v = ArcadeNative.str(value);
      switch (o) {
      case "wal_flush" -> db.setWALFlush(flushType(v));
      case "read_your_writes" -> {
        if (v == null || v.isEmpty())
          return ArcadeNative.out("{\"ok\":true,\"v\":" + db.isReadYourWrites() + "}");
        db.setReadYourWrites(Boolean.parseBoolean(v));
      }
      case "auto_transaction" -> ((DatabaseInternal) db).setAutoTransaction(Boolean.parseBoolean(v));
      default -> throw new IllegalArgumentException("unknown database setting " + o);
      }
      return ArcadeNative.OK();
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  // ---- Database.lookupByKey: no statement raises when no index serves the keys, as the engine's call does

  /**
   * The first record of db.lookupByKey(type, keys, values), as the reply of a statement (none or one row, drained) so that Python reads it
   * with the reader of a SELECT. argsJson: {"keys":[property names],"values":[tagged values]}. The engine's own exceptions are the error
   * reply, as on the JVM build: IllegalArgumentException when no LSM_TREE or HASH index of the type or a supertype is on exactly those
   * properties, SchemaException when the type does not exist.
   */
  @CEntryPoint(name = "arcadedbpy_lookup")
  public static CCharPointer lookup(final IsolateThread thread, final long dbh, final CCharPointer type, final CCharPointer argsJson) {
    try {
      final Database db = ArcadeNative.db(dbh);
      final Map<String, Object> a = args(argsJson);
      final IndexCursor cursor = db.lookupByKey(ArcadeNative.str(type), strings(a.get("keys")), objects(a.get("values")));
      return ArcadeNative.out(
          replyRows(cursor.hasNext() ? new InternalResultSet(new ResultInternal(cursor.next())) : new InternalResultSet()));
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  // ---- vector indexes: what no statement reports (the engine's configuration of an index) and the PQ search no statement runs

  private static String q(final String text) {
    return text == null ? "null" : "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
  }

  /**
   * ops: metadata {type, prop} | approximate {type, prop, vector, k, allowed} | build {type, prop}. The index is the one the type has on the
   * property; its bucket indexes are searched in turn (the caller merges). metadata describes the first bucket index, as the JPype wrapper does.
   * build rebuilds the graph of every bucket index now (buildVectorGraphNow), as the JPype wrapper's build_graph_now() does (#162).
   * approximate has a binary twin, arcadedbpy_vindex_bin (below); this one stays for the queries that entry cannot carry.
   */
  @CEntryPoint(name = "arcadedbpy_vindex")
  @SuppressWarnings("unchecked")
  public static CCharPointer vindex(final IsolateThread thread, final long dbh, final CCharPointer op, final CCharPointer argsJson) {
    try {
      final Database db = ArcadeNative.db(dbh);
      final Map<String, Object> a = args(argsJson);
      final String type = (String) a.get("type"), prop = (String) a.get("prop");
      final List<LSMVectorIndex> parts = vectorParts(db, type, prop);
      final StringBuilder sb = new StringBuilder("{\"ok\":true");
      switch (ArcadeNative.str(op)) {
      case "metadata" -> {
        final LSMVectorIndex first = parts.get(0);
        final LSMVectorIndexMetadata m = first.getMetadata();
        sb.append(",\"bucket\":").append(q(first.getName())).append(",\"type_name\":").append(q(first.getTypeName()));
        sb.append(",\"dimensions\":").append(m.dimensions).append(",\"similarity_function\":").append(q(String.valueOf(m.similarityFunction)));
        sb.append(",\"id_property\":").append(q(m.idPropertyName)).append(",\"quantization\":").append(q(String.valueOf(m.quantizationType)));
        sb.append(",\"max_connections\":").append(m.maxConnections).append(",\"beam_width\":").append(m.beamWidth);
        sb.append(",\"ef_search\":").append(m.efSearch).append(",\"graph_build_cache_size\":").append(m.graphBuildCacheSize);
        sb.append(",\"mutations_before_rebuild\":").append(m.mutationsBeforeRebuild).append(",\"store_vectors_in_graph\":").append(m.storeVectorsInGraph);
        sb.append(",\"add_hierarchy\":").append(m.addHierarchy).append(",\"build_state\":").append(q(m.buildState));
        sb.append(",\"pq_subspaces\":").append(m.pqSubspaces).append(",\"pq_clusters\":").append(m.pqClusters);
        sb.append(",\"pq_center_globally\":").append(m.pqCenterGlobally).append(",\"pq_training_limit\":").append(m.pqTrainingLimit);
        // rerankOversample and fusedPQ exist from engine 26.11.1 (ArcadeData/arcadedb#10545). The index's own definition JSON writes every knob the
        // engine's metadata has, so the keys appear exactly when the linked engine has them and stay out for 26.10.2, and this class names no field
        // that 26.10.2 lacks (it compiles and links against both).
        final JSONObject definition = first.toJSON();
        if (definition.has("rerankOversample"))
          sb.append(",\"rerank_oversample\":").append(definition.getInt("rerankOversample"));
        if (definition.has("fusedPQ"))
          sb.append(",\"fused_pq\":").append(definition.getBoolean("fusedPQ"));
      }
      case "approximate" -> {
        final List<Object> vector = (List<Object>) a.get("vector");
        final float[] query = new float[vector.size()];
        for (int i = 0; i < query.length; i++)
          query[i] = ((Number) vector.get(i)).floatValue();
        final int k = intOf(a.get("k"), 10);
        Set<RID> allowed = null;
        if (a.get("allowed") instanceof List<?> rids) {
          allowed = new HashSet<>();
          for (final Object rid : rids)
            allowed.add(new RID(String.valueOf(rid)));
        }
        sb.append(",\"hits\":[");
        boolean firstHit = true;
        for (final Pair<RID, Float> hit : approximateHits(parts, query, k, allowed)) {
          if (!firstHit)
            sb.append(',');
          firstHit = false;
          sb.append("[\"").append(hit.getFirst()).append("\",").append(hit.getSecond()).append(']');
        }
        sb.append(']');
      }
      case "build" -> {
        for (final LSMVectorIndex lsm : parts)
          lsm.buildVectorGraphNow();
      }
      default -> throw new IllegalArgumentException("unknown vector index op " + ArcadeNative.str(op));
      }
      return ArcadeNative.out(sb.append('}').toString());
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  /** The bucket indexes of the vector index that `type` has on `prop`. */
  private static List<LSMVectorIndex> vectorParts(final Database db, final String type, final String prop) {
    final TypeIndex typeIndex = db.getSchema().getType(type).getPolymorphicIndexByProperties(prop);
    if (typeIndex == null)
      throw new IllegalArgumentException("No vector index on " + type + "[" + prop + "]");
    final List<LSMVectorIndex> parts = new ArrayList<>();
    for (final IndexInternal index : typeIndex.getIndexesOnBuckets())
      if (index instanceof LSMVectorIndex lsm)
        parts.add(lsm);
    if (parts.isEmpty())
      throw new IllegalArgumentException("Underlying index is not an LSM vector index");
    return parts;
  }

  /** The PQ-scored hits of every bucket index in turn, one list (up to k hits per bucket index; the caller merges). */
  private static List<Pair<RID, Float>> approximateHits(final List<LSMVectorIndex> parts, final float[] query, final int k,
      final Set<RID> allowed) {
    final List<Pair<RID, Float>> all = new ArrayList<>();
    for (final LSMVectorIndex lsm : parts)
      all.addAll(allowed != null ? lsm.findNeighborsFromVectorApproximate(query, k, allowed)
          : lsm.findNeighborsFromVectorApproximate(query, k));
    return all;
  }

  /**
   * The "approximate" op of arcadedbpy_vindex with no JSON on either side: no number text for the query, no hit text for the answer.
   * type and prop are C strings. The query is `dims` float32 values at `query` (the engine narrows the JSON route's numbers to float32
   * as well, so the search sees the same floats). `allowed` holds `allowedPairs` (bucket, position) pairs of int64, or is NULL with 0
   * for no filter. `out` has room for `capHits` hits of three int64 words each: the RID's bucket, its position, and the score as the bits of
   * a double. The score is the double that the JSON route's number text of the same float parses to (Float.toString, then
   * Double.parseDouble: the shortest decimal of the float), so a caller reads the same bits from either route.
   *
   * Returns the number of hits n >= 0. When n <= capHits the n hits are in `out`; when n is larger nothing is written, and the caller calls
   * again with room for n. -1 is an error, its text is read with arcadedbpy_last_error on the same thread (no reply text: no malloc, no
   * arcadedbpy_free and no JSON decode in the caller).
   */
  @CEntryPoint(name = "arcadedbpy_vindex_bin")
  public static long vindexBin(final IsolateThread thread, final long dbh, final CCharPointer type, final CCharPointer prop, final int k,
      final CFloatPointer query, final long dims, final CCharPointer allowed, final long allowedPairs, final CCharPointer out,
      final long capHits) {
    try {
      if (dims < 0 || dims > Integer.MAX_VALUE || allowedPairs < 0 || capHits < 0 || capHits > Integer.MAX_VALUE / 24)
        throw new IllegalArgumentException(
            "vector search arguments out of range (dims " + dims + ", allowed " + allowedPairs + ", capacity " + capHits + ")");
      if (dims > 0 && query.isNull())
        throw new IllegalArgumentException("no query vector");
      final Database db = ArcadeNative.db(dbh);
      final List<LSMVectorIndex> parts = vectorParts(db, ArcadeNative.str(type), ArcadeNative.str(prop));
      final float[] q = new float[(int) dims];
      for (int i = 0; i < q.length; i++)
        q[i] = query.read(i);
      Set<RID> allowedSet = null;
      if (allowedPairs > 0) {
        if (allowed.isNull())
          throw new IllegalArgumentException("no allowed RIDs");
        final Pointer pairs = (Pointer) allowed;
        allowedSet = new HashSet<>();
        for (long i = 0; i < allowedPairs; i++)
          allowedSet.add(
              new RID((int) pairs.readLong(WordFactory.signed(16L * i)), pairs.readLong(WordFactory.signed(16L * i + 8))));
      }
      final List<Pair<RID, Float>> hits = approximateHits(parts, q, k, allowedSet);
      final int n = hits.size();
      if (n > capHits)
        return n;
      final Pointer o = (Pointer) out;
      for (int i = 0; i < n; i++) {
        final Pair<RID, Float> hit = hits.get(i);
        o.writeLong(24 * i, hit.getFirst().getBucketId());
        o.writeLong(24 * i + 8, hit.getFirst().getPosition());
        o.writeLong(24 * i + 16, Double.doubleToRawLongBits(Double.parseDouble(Float.toString(hit.getSecond()))));
      }
      return n;
    } catch (final Throwable t) {
      ArcadeNative.recordError(t);
      return -1;
    }
  }

  // ---- GraphBatch

  private record BatchEntry(GraphBatch batch, Database db) {
  }

  private static final Map<Long, BatchEntry> BATCHES = new ConcurrentHashMap<>();

  /** options: the Python keyword names of Database.graph_batch (absent = engine default). */
  @CEntryPoint(name = "arcadedbpy_gb_create")
  public static CCharPointer gbCreate(final IsolateThread thread, final long dbh, final CCharPointer options) {
    try {
      final Database db = ArcadeNative.db(dbh);
      final Map<String, Object> o = args(options);
      // db.batch(), as the JPype path: it hands the builder the engine's single-batch guard (LocalDatabase.batchStarted, taken by build() and
      // released by close()), which GraphBatch.builder(db) bypasses; a second batch while one is open is refused instead of losing edges (P-04)
      GraphBatch.Builder b = db.batch();
      for (final Map.Entry<String, Object> e : o.entrySet()) {
        final Object v = e.getValue();
        final int iv = intOf(v, 0);
        switch (e.getKey()) {
        case "batch_size" -> b = b.withBatchSize(iv);
        case "expected_edge_count" -> b = b.withExpectedEdgeCount(iv);
        case "edge_list_initial_size" -> b = b.withEdgeListInitialSize(iv);
        case "light_edges" -> b = b.withLightEdges((Boolean) v);
        case "bidirectional" -> b = b.withBidirectional((Boolean) v);
        case "commit_every" -> b = b.withCommitEvery(iv);
        case "use_wal" -> b = b.withWAL((Boolean) v);
        case "wal_flush" -> b = b.withWALFlush(flushType((String) v));
        case "pre_allocate_edge_chunks" -> b = b.withPreAllocateEdgeChunks((Boolean) v);
        case "parallel_flush" -> b = b.withParallelFlush((Boolean) v);
        case "commit_retries" -> b = b.withCommitRetries(iv);
        case "commit_retry_delay_ms" -> b = b.withCommitRetryDelay(((Number) v).longValue());
        case "chunk_cache_capacity" -> b = b.withChunkCacheCapacity(iv);
        case "max_deferred_incoming_edges" -> b = b.withMaxDeferredIncomingEdges(iv);
        default -> throw new IllegalArgumentException("unknown GraphBatch option " + e.getKey());
        }
      }
      final long id = ArcadeNative.IDS.getAndIncrement();
      BATCHES.put(id, new BatchEntry(b.build(), db));
      return ArcadeNative.out("{\"ok\":true,\"h\":" + id + "}");
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  /**
   * ops: create_vertex {type, props} -> rid; create_vertices {type, count} | {type, rows} -> rids; new_edge {src, type, dst, props};
   * new_edges {src:[..], type, dst:[..], props:[..]|null}; check_endpoints {src, dst} (';'-joined RIDs, before the new_edges calls); flush;
   * close; stats.
   */
  @CEntryPoint(name = "arcadedbpy_gb")
  public static CCharPointer gb(final IsolateThread thread, final long h, final CCharPointer op, final CCharPointer argsJson) {
    return gbImpl(h, op, argsJson, 0L, 0);
  }

  /**
   * Same as arcadedbpy_gb plus a float32 side buffer (pointer + count of floats) that values {"\u0001":["B",offset,count]} in argsJson read
   * from, as arcadedbpy_exec_bin does: a float[] property of create_vertices rows or new_edges props, with no number text.
   */
  @CEntryPoint(name = "arcadedbpy_gb_bin")
  public static CCharPointer gbBin(final IsolateThread thread, final long h, final CCharPointer op, final CCharPointer argsJson,
      final CFloatPointer buf, final long bufFloats) {
    return gbImpl(h, op, argsJson, buf.rawValue(), bufFloats);
  }

  /**
   * create_vertices from columns, by pointer, as arcadedbpy_insert_colp takes them (see BulkOps.Table): header JSON {"n":rows,"cols":[[name,
   * kind, dim],..],"last":[names]} (the columns stored after the others, see BulkOps.vertexRows) and an address table of nspec longs (BulkOps.SLOTS per column). The rows are built from the columns (BulkOps.vertexRows:
   * the objects, and the property order, that the JSON rows of arcadedbpy_gb give) and go to the same GraphBatch.createVertices(type,
   * Object[][]), so the transaction, the retries and the commit are the engine's and nothing differs from the JSON route but the transport.
   * The RIDs do not come back as text: rids points at ridLongs int64 slots of the caller's (at least 2 per row), and row i gets bucket id
   * at slot 2i and position at slot 2i + 1. Returns {"ok":true,"n":rows}. The caller keeps every buffer alive until the call returns.
   */
  @CEntryPoint(name = "arcadedbpy_gb_colp")
  public static CCharPointer gbColp(final IsolateThread thread, final long h, final CCharPointer type, final CCharPointer header,
      final CCharPointer spec, final int nspec, final CCharPointer rids, final long ridLongs) {
    try {
      final BatchEntry entry = BATCHES.get(h);
      if (entry == null)
        throw new IllegalArgumentException("unknown GraphBatch " + h);
      if (nspec < 0 || nspec % BulkOps.SLOTS != 0)
        throw new IllegalArgumentException("address table of " + nspec + " entries is not a multiple of " + BulkOps.SLOTS);
      final long[] table = new long[nspec];
      for (int i = 0; i < nspec; i++)
        table[i] = ((Pointer) spec).readLong(WordFactory.signed(8L * i));
      final Map<String, Object> head = args(header);
      final BulkOps.Table columns = BulkOps.Table.of(head, table);
      if (rids.isNull() || ridLongs < 2L * columns.n)
        throw new IllegalArgumentException("the RID buffer holds " + ridLongs + " int64 slots, " + 2L * columns.n + " needed");
      final RID[] created = entry.batch().createVertices(ArcadeNative.str(type), BulkOps.vertexRows(columns, head.get("last")));
      final Pointer out = (Pointer) rids;
      for (int i = 0; i < created.length; i++) {
        out.writeLong(WordFactory.signed(16L * i), created[i].getBucketId());
        out.writeLong(WordFactory.signed(16L * i + 8L), created[i].getPosition());
      }
      return ArcadeNative.out("{\"ok\":true,\"n\":" + created.length + "}");
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  @SuppressWarnings("unchecked")
  private static CCharPointer gbImpl(final long h, final CCharPointer op, final CCharPointer argsJson, final long buf,
      final long bufFloats) {
    try {
      final BatchEntry entry = BATCHES.get(h);
      if (entry == null)
        throw new IllegalArgumentException("unknown GraphBatch " + h);
      final GraphBatch batch = entry.batch();
      final String opName = ArcadeNative.str(op);
      final ArcadeNative.Chars chars = ArcadeNative.chars(argsJson);
      final List<Object[]> flats = new ArrayList<>(); // create_vertices: one property array per streamed row
      final Map<String, Object> a;
      if (chars.n == 0)
        a = new HashMap<>();
      else if (opName.equals("create_vertices"))
        a = Json.object(chars.b, chars.n, "rows", row -> flats.add(varargs(row)), buf, bufFloats);
      else
        a = (Map<String, Object>) Json.parse(chars.b, chars.n, buf, bufFloats);
      switch (opName) {
      case "create_vertex" -> {
        final MutableVertex v = batch.createVertex((String) a.get("type"), varargs(a.get("props")));
        return ArcadeNative.out("{\"ok\":true,\"rid\":\"" + v.getIdentity() + "\"}");
      }
      case "create_vertices" -> {
        final RID[] rids;
        if (!(a.get("rows") instanceof Integer))
          rids = batch.createVertices((String) a.get("type"), intOf(a.get("count"), 0));
        else {
          withVectors(flats, a.get("vecs"), buf, bufFloats);
          rids = batch.createVertices((String) a.get("type"), flats.toArray(new Object[0][]));
        }
        return ArcadeNative.out("{\"ok\":true,\"rids\":" + ridList(rids) + "}");
      }
      case "new_edge" -> {
        final RID src = new RID((String) a.get("src")), dst = new RID((String) a.get("dst"));
        requireVertex(entry.db(), src);
        requireVertex(entry.db(), dst);
        batch.newEdge(src, (String) a.get("type"), dst, varargs(a.get("props")));
      }
      case "check_endpoints" -> {
        requireVertices(entry.db(), (String) a.get("src"));
        requireVertices(entry.db(), (String) a.get("dst"));
      }
      case "new_edges" -> {
        if (a.get("src") instanceof String srcText && a.get("dst") instanceof String dstText) {
          newEdgesJoined(batch, srcText, (String) a.get("type"), dstText);
          return ArcadeNative.OK();
        }
        final List<Object> src = (List<Object>) a.get("src"), dst = (List<Object>) a.get("dst");
        final List<Object> props = (List<Object>) a.get("props");
        for (int i = 0; i < src.size(); i++)
          batch.newEdge(new RID((String) src.get(i)), (String) a.get("type"), new RID((String) dst.get(i)),
              props == null ? NO_PROPS : varargs(props.get(i)));
      }
      case "flush" -> batch.flush();
      case "close" -> {
        batch.close();
        BATCHES.remove(h);
      }
      case "stats" -> {
        return ArcadeNative.out("{\"ok\":true,\"total_edges\":" + batch.getTotalEdgesCreated() + ",\"buffered\":" + batch.getBufferedEdgeCount()
            + ",\"deferred\":" + batch.getDeferredIncomingEdgeCount() + "}");
      }
      default -> throw new IllegalArgumentException("unknown GraphBatch operation " + ArcadeNative.str(op));
      }
      return ArcadeNative.OK();
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  // ---- async executor (one per database)

  private static final Map<Long, AtomicLong> ASYNC_FAILS = new ConcurrentHashMap<>();
  private static final Map<Long, AtomicReference<Throwable>> ASYNC_FIRST = new ConcurrentHashMap<>();
  /** The records the writers stored, per failure token (a record that a before_create listener vetoed has no identity and is not counted, #693). */
  private static final Map<Long, AtomicLong> ASYNC_SAVED = new ConcurrentHashMap<>();

  /**
   * A failure token for one parallel load: the id the caller reads (and so removes) with the "failures" operation, and the callback that
   * counts. The caller creates it before the load ("token" operation) and passes the id in the load's header, so that it holds the id
   * whatever happens to the call, an interrupt included, and always has the means to wait for the writers and remove the entries.
   */
  static final class FailureToken {
    final long fid;
    final AtomicLong count;
    final AtomicReference<Throwable> first;
    final AtomicLong saved;
    final ErrorCallback onError;
    /** The writers' new-record callback: counts a record that has an identity. */
    final com.arcadedb.database.async.NewRecordCallback onStored;

    private FailureToken(final long fid, final AtomicLong count, final AtomicReference<Throwable> first, final AtomicLong saved) {
      this.fid = fid;
      this.count = count;
      this.first = first;
      this.saved = saved;
      this.onStored = rec -> {
        if (rec.getIdentity() != null)
          saved.incrementAndGet();
      };
      this.onError = t -> {
        count.incrementAndGet();
        first.compareAndSet(null, t);
      };
    }

    /** A new token, registered for the "failures" operation. */
    static FailureToken create() {
      final FailureToken token = new FailureToken(ArcadeNative.IDS.getAndIncrement(), new AtomicLong(), new AtomicReference<>(), new AtomicLong());
      ASYNC_SAVED.put(token.fid, token.saved);
      ASYNC_FAILS.put(token.fid, token.count);
      ASYNC_FIRST.put(token.fid, token.first);
      return token;
    }

    /** The token that "token" created, for the load that its id was passed to. */
    static FailureToken of(final long fid) {
      final AtomicLong count = ASYNC_FAILS.get(fid);
      final AtomicReference<Throwable> first = ASYNC_FIRST.get(fid);
      final AtomicLong saved = ASYNC_SAVED.get(fid);
      if (count == null || first == null || saved == null)
        throw new IllegalArgumentException("unknown failure token " + fid + " (already read, or never created)");
      return new FailureToken(fid, count, first, saved);
    }

    /** The load failed before it returned: the caller gets the error, not a token to read failures from. */
    void drop() {
      ASYNC_FAILS.remove(fid);
      ASYNC_FIRST.remove(fid);
      ASYNC_SAVED.remove(fid);
    }
  }

  /**
   * The callback of a record that an async writer stored: Python gets the stored record (its RID included) under the callback id, or
   * nothing when the record has no callback.
   */
  private static com.arcadedb.database.async.NewRecordCallback recordCallback(final long cb) {
    if (cb == 0)
      return null;
    return rec -> {
      try {
        final StringBuilder sb = new StringBuilder("\"rec\":");
        NativeCodec.append(sb, rec);
        fire("record callback", cb, event("record", sb.toString()));
      } catch (final Throwable e) {
        swallowed("record callback", e); // the writer goes on
      }
    };
  }

  /**
   * The callbacks of the records of one "create_records" batch (callback id and error callback id per record, 0 for none). It is the
   * error callback that BulkOps gets for the frame; BulkOps hands record i to {@link #submit} when it is one of these, so that every
   * record has its own callbacks, as a "create_record" call has.
   */
  static final class RecordHooks implements ErrorCallback {
    private final long[] cbs;
    private final long[] errs;
    /** The records handed to the writers so far: after a failure, the number of records that the writers hold. */
    int handed;

    RecordHooks(final long[] cbs, final long[] errs) {
      this.cbs = cbs;
      this.errs = errs;
    }

    /** Not used: every record is handed over with its own error callback. */
    @Override
    public void call(final Throwable t) {
      swallowed("create_records error callback", t);
    }

    void submit(final DatabaseAsyncExecutor ex, final MutableDocument doc, final int i) {
      final com.arcadedb.database.async.NewRecordCallback ok = recordCallback(cbs[i]);
      if (errs[i] == 0)
        ex.createRecord(doc, ok);
      else
        ex.createRecord(doc, ok, errorCallback(errs[i]));
      handed = i + 1;
    }
  }

  /** The address table of arcadedbpy_async_bin as a long[] of BulkOps.SLOTS entries per column (the layout of arcadedbpy_insert_colp). */
  private static long[] columnTable(final long table, final int nTable) {
    if (table == 0 || nTable <= 0 || nTable % BulkOps.SLOTS != 0)
      throw new IllegalArgumentException("address table of " + nTable + " entries is not a multiple of " + BulkOps.SLOTS);
    final Pointer t = WordFactory.pointer(table);
    final long[] spec = new long[nTable];
    for (int i = 0; i < nTable; i++)
      spec[i] = t.readLong(WordFactory.signed(8L * i));
    return spec;
  }

  @SuppressWarnings("unchecked")
  private static long[] callbackIds(final Object list, final int n, final String what) {
    final List<Object> in = (List<Object>) list;
    if (in == null || in.size() != n)
      throw new IllegalArgumentException("\"" + what + "\" needs one entry per record (" + n + ")");
    final long[] out = new long[n];
    for (int i = 0; i < n; i++)
      out[i] = ((Number) in.get(i)).longValue();
    return out;
  }

  private static String replyRows(final ResultSet rs) {
    final StringBuilder sb = new StringBuilder("{\"ok\":true,\"rs\":0,");
    // One-shot reply: the callback has no cursor to read on from, so the text budget of a streamed batch (4 MiB) must not apply. A read
    // error after some rows is part of the reply ("rerr"), and drained is then true.
    NativeCodec.appendBatch(sb, rs, Integer.MAX_VALUE, Integer.MAX_VALUE);
    return sb.append('}').toString();
  }

  private static ErrorCallback errorCallback(final long cb) {
    return t -> {
      try {
        fire("error callback", cb, event("error", errorBody(t)));
      } catch (final Throwable e) {
        swallowed("error callback", e); // a failing Python error handler must not take down an async writer
      }
    };
  }

  private static NewEdgeCallback edgeCallback(final long cb) {
    if (cb == 0)
      return null;
    return (edge, createdSource, createdDestination) -> {
      try {
        final StringBuilder sb = new StringBuilder("\"edge\":");
        NativeCodec.append(sb, edge);
        sb.append(",\"src\":").append(createdSource).append(",\"dst\":").append(createdDestination);
        fire("edge callback", cb, event("edge", sb.toString()));
      } catch (final Throwable e) {
        swallowed("edge callback", e);
      }
    };
  }

  @SuppressWarnings("unchecked")
  private static String[] strings(final Object list) {
    final List<Object> in = (List<Object>) list;
    final String[] out = new String[in.size()];
    for (int i = 0; i < out.length; i++)
      out[i] = (String) in.get(i);
    return out;
  }

  @SuppressWarnings("unchecked")
  private static Object[] objects(final Object list) {
    return ((List<Object>) list).toArray();
  }

  /**
   * Whether a bulk load into the type creates vertices (true) or documents (false).
   *
   * @throws IllegalArgumentException for an edge type: an edge cannot be created without its two endpoints
   */
  private static boolean isVertexType(final Database db, final String typeName) {
    final DocumentType type = db.getSchema().getType(typeName);
    if (type instanceof EdgeType)
      throw new IllegalArgumentException("Cannot bulk-insert into '" + typeName
          + "' because it is an edge type; load the vertices, then create the edges (graph_batch().new_edges() or CREATE EDGE)");
    return type instanceof VertexType;
  }

  /**
   * ops: get | set {key,value} | wait {timeout_ms} | kill | create_record {type, kind, props, cb, err} | create_records {type, kind, n, commit,
   * cols, cbs, errs} (arcadedbpy_async_bin only: a frame) | command / query {lang, text, params, cb, err} | on_ok {cb} | on_error {cb} | append_samples {type, ts, cols} | insert_parallel {type, rows} | failures {fid}.
   */
  @CEntryPoint(name = "arcadedbpy_async")
  public static CCharPointer async(final IsolateThread thread, final long dbh, final CCharPointer op, final CCharPointer argsJson) {
    return asyncImpl(dbh, op, argsJson, 0L, 0);
  }

  /**
   * Same as arcadedbpy_async plus an address table (pointer and count of longs, TS_SLOTS per slot: data address, element count) that the
   * append_samples arguments point into, as arcadedbpy_insert_colp reads its columns: "ts" and every entry of "cols" is either a JSON array
   * of values, as for arcadedbpy_async, or the kind of a column in the table, "q" (int64) or "d" (float64), slot 0 being the timestamps and
   * slot 1 + i the column i. "n" is the number of samples. The caller keeps every buffer alive and unchanged until the call returns.
   */
  @CEntryPoint(name = "arcadedbpy_async_bin")
  public static CCharPointer asyncBin(final IsolateThread thread, final long dbh, final CCharPointer op, final CCharPointer argsJson,
      final CCharPointer table, final int nTable) {
    return asyncImpl(dbh, op, argsJson, table.rawValue(), nTable);
  }

  /** Longs per slot of the address table of arcadedbpy_async_bin: the data address and the element count. */
  private static final int TS_SLOTS = 2;

  /** The data address of a table slot, checked to hold n elements of the kind: "q" for the timestamps, "q" or "d" for a column. */
  private static long sampleAddress(final long table, final int nTable, final int slot, final Object kind, final long n, final boolean timestamps) {
    final String what = timestamps ? "the timestamps" : "column " + (slot - 1);
    if (!"q".equals(kind) && (timestamps || !"d".equals(kind)))
      throw new IllegalArgumentException(what + " has the unknown kind " + kind);
    if (n < 0 || n > Integer.MAX_VALUE)
      throw new IllegalArgumentException("sample count out of range: " + n);
    if (table == 0 || nTable < TS_SLOTS * (slot + 1))
      throw new IllegalArgumentException(what + " is not in the address table of " + nTable + " entries");
    final Pointer t = WordFactory.pointer(table);
    final long address = t.readLong(WordFactory.signed(8L * TS_SLOTS * slot));
    final long count = t.readLong(WordFactory.signed(8L * (TS_SLOTS * slot + 1)));
    if (count != n || (n > 0 && address == 0))
      throw new IllegalArgumentException(what + " has " + count + " values in the address table, " + n + " samples");
    return address;
  }

  /** A column of the table as the boxed values the text path gives: a Long for "q", a Double for "d" (a NaN is the canonical NaN of the text). */
  private static Object[] sampleColumn(final long address, final boolean doubles, final int n) {
    final Pointer p = WordFactory.pointer(address);
    final Object[] values = new Object[n];
    for (int i = 0; i < n; i++) {
      final long bits = p.readLong(WordFactory.signed(8L * i));
      if (doubles) {
        final double d = Double.longBitsToDouble(bits);
        values[i] = d != d ? Double.NaN : d;
      } else
        values[i] = bits;
    }
    return values;
  }

  private static long[] sampleLongs(final long address, final int n) {
    final Pointer p = WordFactory.pointer(address);
    final long[] values = new long[n];
    for (int i = 0; i < n; i++)
      values[i] = p.readLong(WordFactory.signed(8L * i));
    return values;
  }

  @SuppressWarnings("unchecked")
  private static CCharPointer asyncImpl(final long dbh, final CCharPointer op, final CCharPointer argsJson, final long table, final int nTable) {
    try {
      final DatabaseInternal db = (DatabaseInternal) ArcadeNative.db(dbh);
      final DatabaseAsyncExecutor ex = db.async();
      final Map<String, Object> a = args(argsJson);
      final long cb = a.get("cb") instanceof Number n ? n.longValue() : 0L;
      final long errCb = a.get("err") instanceof Number n ? n.longValue() : 0L;
      switch (ArcadeNative.str(op)) {
      case "get" -> {
        return ArcadeNative.out("{\"ok\":true,\"parallel\":" + ex.getParallelLevel() + ",\"back_pressure\":" + ex.getBackPressure()
            + ",\"commit_every\":" + ex.getCommitEvery() + ",\"wal\":" + ex.isTransactionUseWAL() + ",\"sync\":\"" + ex.getTransactionSync()
            + "\",\"threads\":" + ex.getThreadCount() + ",\"processing\":" + ex.isProcessing() + "}");
      }
      case "set" -> {
        final Object v = a.get("value");
        switch ((String) a.get("key")) {
        case "parallel" -> ex.setParallelLevel(intOf(v, 1));
        case "back_pressure" -> ex.setBackPressure(intOf(v, 0));
        case "commit_every" -> ex.setCommitEvery(intOf(v, 0));
        case "wal" -> ex.setTransactionUseWAL((Boolean) v);
        case "sync" -> ex.setTransactionSync(flushType((String) v));
        default -> throw new IllegalArgumentException("unknown async setting " + a.get("key"));
        }
      }
      case "wait" -> {
        final boolean done;
        if (a.get("timeout_ms") instanceof Number n)
          done = ex.waitCompletion(n.longValue());
        else {
          ex.waitCompletion();
          done = true;
        }
        return ArcadeNative.out("{\"ok\":true,\"done\":" + done + "}");
      }
      case "kill" -> ex.kill();
      case "close" -> {
        if (ex instanceof com.arcadedb.database.async.DatabaseAsyncExecutorImpl impl)
          impl.close();
      }
      case "create_record" -> {
        final String type = (String) a.get("type");
        final MutableDocument doc = "v".equals(a.get("kind")) ? db.newVertex(type) : db.newDocument(type);
        for (final Map.Entry<String, Object> e : ((Map<String, Object>) a.get("props")).entrySet())
          doc.set(e.getKey(), e.getValue());
        final com.arcadedb.database.async.NewRecordCallback ok = recordCallback(cb);
        if (errCb == 0)
          ex.createRecord(doc, ok);
        else
          ex.createRecord(doc, ok, errorCallback(errCb));
      }
      case "create_records" -> {
        // a frame of records of one type and kind, each with its own callbacks (cbs, errs: callback ids, 0 for none), through BulkOps' column
        // reader. The frame and the type are checked before the first record is handed over (an exception then: nothing was queued). A
        // record that fails while the batch is handed over ends the call with {"ok":true,"n":k,"err":..}: k records are the writers'
        // now and the record k is refused with that error, so the caller can give it to its error callback and send the rest again.
        final String type = (String) a.get("type");
        final boolean vertex = "v".equals(a.get("kind"));
        final Object schemaType = db.getSchema().getType(type);
        if (schemaType instanceof EdgeType)
          throw new IllegalArgumentException("Cannot bulk-insert into '" + type
              + "' because it is an edge type; load the vertices, then create the edges (graph_batch().new_edges() or CREATE EDGE)");
        if (vertex != (schemaType instanceof VertexType))
          throw new IllegalArgumentException("'" + type + "' is " + (vertex ? "not a vertex type" : "a vertex type")
              + ", but its records were created as " + (vertex ? "vertices" : "documents"));
        final int n = intOf(a.get("n"), -1);
        final RecordHooks hooks = new RecordHooks(callbackIds(a.get("cbs"), n, "cbs"), callbackIds(a.get("errs"), n, "errs"));
        try {
          final long handed = BulkOps.handColumns(db, type, a, columnTable(table, nTable), hooks);
          return ArcadeNative.out("{\"ok\":true,\"n\":" + handed + "}");
        } catch (final IllegalStateException e) {
          if (e.getMessage() == null || !e.getMessage().startsWith("after handing ") || e.getCause() == null)
            throw e;
          return ArcadeNative.out("{\"ok\":true,\"n\":" + hooks.handed + "," + errorBody(e.getCause()) + "}");
        }
      }
      case "command", "query" -> {
        final boolean command = "command".equals(ArcadeNative.str(op));
        final com.arcadedb.database.async.AsyncResultsetCallback callback = cb == 0 && errCb == 0 ? null : new com.arcadedb.database.async.AsyncResultsetCallback() {
          @Override
          public void onComplete(final ResultSet rs) {
            if (cb == 0)
              return;
            try {
              fire("result callback", cb, event("result", "\"reply\":" + replyRows(rs)));
            } catch (final Throwable e) {
              swallowed("result callback", e); // the writer goes on
            }
          }

          @Override
          public void onError(final Exception e) {
            if (errCb != 0)
              errorCallback(errCb).call(e);
          }
        };
        final String lang = (String) a.get("lang"), text = (String) a.get("text");
        final Object params = a.get("params");
        if (params instanceof Map<?, ?> m) {
          if (command)
            ex.command(lang, text, callback, (Map<String, Object>) m);
          else
            ex.query(lang, text, callback, (Map<String, Object>) m);
        } else if (params instanceof List<?> l) {
          if (command)
            ex.command(lang, text, callback, l.toArray());
          else
            ex.query(lang, text, callback, l.toArray());
        } else if (command)
          ex.command(lang, text, callback);
        else
          ex.query(lang, text, callback);
      }
      case "transaction" -> {
        // a block that runs on an async writer inside a transaction: Python runs it in the upcall; its failure is thrown here so the
        // writer rolls back, retries a NeedRetryException and reports to the error callback (ok / err: per-call callbacks, slot: one writer)
        final long okCb = a.get("ok") instanceof Number n ? n.longValue() : 0L;
        final Database.TransactionScope scope = () -> {
          // Only an explicit {"ok":true} commits. No reply is what a callback that failed before it wrote leaves (a Ctrl-C raised as
          // Python entered it), so a missing reply rolls back like an error reply
          final String reply = upcall(cb, event("tx", ""));
          if (reply == null)
            throw new RuntimeException("the transaction block gave no reply (interrupted before it finished)");
          final Map<String, Object> parsed = (Map<String, Object>) Json.parse(reply);
          if (parsed.containsKey("error"))
            throw new RuntimeException(String.valueOf(parsed.get("error")));
          if (!Boolean.TRUE.equals(parsed.get("ok")))
            throw new RuntimeException("the transaction block gave an unknown reply: " + reply);
        };
        final int retries = intOf(a.get("retries"), 1);
        final OkCallback ok = okCb == 0 ? null : () -> {
          try {
            fire("transaction ok callback", okCb, event("ok", ""));
          } catch (final Throwable e) {
            swallowed("transaction ok callback", e); // the writer goes on
          }
        };
        final ErrorCallback error = errCb == 0 ? null : errorCallback(errCb);
        if (a.get("retries") == null && ok == null && error == null && a.get("slot") == null)
          ex.transaction(scope);
        else if (a.get("slot") instanceof Number slot)
          ex.transaction(scope, retries, ok, error, slot.intValue());
        else
          ex.transaction(scope, retries, ok, error);
      }
      case "on_ok" -> ex.onOk(() -> {
        try {
          fire("on_ok callback", cb, event("ok", ""));
        } catch (final Throwable e) {
          swallowed("on_ok callback", e); // the writer goes on
        }
      });
      case "on_error" -> ex.onError(errorCallback(cb));
      case "new_edge" -> {
        final Vertex src = db.lookupByRID(new RID((String) a.get("src")), true).asVertex();
        ex.newEdge(src, (String) a.get("type"), new RID((String) a.get("dst")), Boolean.TRUE.equals(a.get("light")), edgeCallback(cb),
            varargs(a.get("props")));
      }
      case "new_edge_by_keys" -> ex.newEdgeByKeys((String) a.get("src_type"), strings(a.get("src_names")), objects(a.get("src_values")),
          (String) a.get("dst_type"), strings(a.get("dst_names")), objects(a.get("dst_values")), Boolean.TRUE.equals(a.get("create")),
          (String) a.get("type"), Boolean.TRUE.equals(a.get("bidirectional")), Boolean.TRUE.equals(a.get("light")), edgeCallback(cb),
          varargs(a.get("props")));
      case "scan_type" -> {
        final DocumentCallback onRecord = rec -> {
          final StringBuilder sb = new StringBuilder("\"rec\":");
          NativeCodec.append(sb, rec);
          return goOn("scan callback", cb, event("record", sb.toString()));
        };
        final boolean polymorphic = !Boolean.FALSE.equals(a.get("polymorphic"));
        if (errCb == 0)
          ex.scanType((String) a.get("type"), polymorphic, onRecord);
        else
          ex.scanType((String) a.get("type"), polymorphic, onRecord, (rid, t) -> goOn("scan error callback", errCb,
              event("scan_error", "\"rid\":\"" + rid + "\"," + errorBody(t))));
      }
      case "append_samples" -> {
        final Object tsArg = a.get("ts");
        final long n = a.get("n") instanceof Number num ? num.longValue() : -1L;
        final long[] stamps;
        if (tsArg instanceof String kind)
          stamps = sampleLongs(sampleAddress(table, nTable, 0, kind, n, true), (int) n);
        else {
          final List<Object> ts = (List<Object>) tsArg;
          stamps = new long[ts.size()];
          for (int i = 0; i < stamps.length; i++)
            stamps[i] = ((Number) ts.get(i)).longValue();
        }
        final List<Object> cols = (List<Object>) a.get("cols");
        final Object[][] columns = new Object[cols.size()][];
        for (int i = 0; i < columns.length; i++) {
          final Object col = cols.get(i);
          if (col instanceof String kind)
            columns[i] = sampleColumn(sampleAddress(table, nTable, i + 1, kind, n, false), "d".equals(kind), (int) n);
          else
            columns[i] = ((List<Object>) col).toArray();
        }
        ex.appendSamples((String) a.get("type"), stamps, columns);
      }
      case "insert_parallel" -> {
        final FailureToken token = FailureToken.create();
        final long fid = token.fid;
        final ErrorCallback onError = token.onError;
        final String type = (String) a.get("type");
        try {
          final List<Object> rows = (List<Object>) a.get("rows");
          // the type is looked up once per call, as DocumentBatcher does on the JPype path (humemai #519): a vertex type gets vertices,
          // a document type documents, an edge type is refused (an edge needs both endpoints); a missing type raises the schema's own error
          final boolean vertex = !rows.isEmpty() && isVertexType(db, type);
          for (final Object row : rows) {
            final MutableDocument doc = vertex ? db.newVertex(type) : db.newDocument(type);
            // "narrow" (insert_many): whole numbers are typed as insert_many without parallel types them (BulkOps.narrowed)
            final Map<String, Object> values = (Map<String, Object>) row;
            final boolean narrow = Boolean.TRUE.equals(a.get("narrow")) && BulkOps.rowCarriedByText(values);
            for (final Map.Entry<String, Object> e : values.entrySet())
              doc.set(e.getKey(), narrow ? BulkOps.narrowedDeep(e.getValue()) : e.getValue());
            ex.createRecord(doc, token.onStored, onError);
          }
        } catch (final Throwable t) {
          token.drop(); // the caller gets the error, not a token to read failures from
          throw t;
        }
        return ArcadeNative.out("{\"ok\":true,\"fid\":" + fid + "}");
      }
      case "token" -> {
        return ArcadeNative.out("{\"ok\":true,\"fid\":" + FailureToken.create().fid + "}");
      }
      case "failures" -> {
        final long fid = ((Number) a.get("fid")).longValue();
        final AtomicLong count = ASYNC_FAILS.remove(fid);
        final AtomicReference<Throwable> firstRef = ASYNC_FIRST.remove(fid);
        final AtomicLong savedRef = ASYNC_SAVED.remove(fid);
        final Throwable first = firstRef == null ? null : firstRef.get();
        final StringBuilder sb = new StringBuilder("{\"ok\":true,\"count\":").append(count == null ? 0 : count.get()).append(",\"saved\":")
            .append(savedRef == null ? 0 : savedRef.get()).append(",\"first\":");
        if (first == null)
          sb.append("null");
        else
          NativeCodec.quote(sb, first.toString());
        return ArcadeNative.out(sb.append('}').toString());
      }
      default -> throw new IllegalArgumentException("unknown async operation " + ArcadeNative.str(op));
      }
      return ArcadeNative.OK();
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  // ---- import and export

  private static final String[] XML_LIMIT_PROPERTIES = { "jdk.xml.maxGeneralEntitySizeLimit", "jdk.xml.entityExpansionLimit",
      "jdk.xml.totalEntitySizeLimit" };
  private static final Object XML_LIMITS_LOCK = new Object();

  /**
   * Runs the import with the JDK's XML entity limits lifted and puts the previous values back afterwards. The lock serializes lifted imports
   * with each other; the properties are global, so an XML parse started by another thread inside the call sees the lifted limits too.
   */
  private static Map<String, Object> loadWithoutXmlLimits(final Importer importer) {
    synchronized (XML_LIMITS_LOCK) {
      final String[] saved = new String[XML_LIMIT_PROPERTIES.length];
      for (int i = 0; i < saved.length; i++) {
        saved[i] = System.getProperty(XML_LIMIT_PROPERTIES[i]);
        System.setProperty(XML_LIMIT_PROPERTIES[i], "0");
      }
      try {
        return importer.load();
      } finally {
        for (int i = 0; i < saved.length; i++)
          if (saved[i] == null)
            System.clearProperty(XML_LIMIT_PROPERTIES[i]);
          else
            System.setProperty(XML_LIMIT_PROPERTIES[i], saved[i]);
      }
    }
  }

  /** settings: {key: string} as the Python importer builds them; the reply is {"ok":true,"stats":{..}|null}. */
  @CEntryPoint(name = "arcadedbpy_import")
  public static CCharPointer importDocuments(final IsolateThread thread, final long dbh, final CCharPointer settingsJson) {
    try {
      final Database db = ArcadeNative.db(dbh);
      final Map<String, String> settings = new HashMap<>();
      for (final Map.Entry<String, Object> e : args(settingsJson).entrySet())
        settings.put(e.getKey(), String.valueOf(e.getValue()));
      // "__disableXmlLimits" is the binding's own key (the JDK's XML entity limits are system properties): lifted around this one load
      final boolean liftXmlLimits = "true".equals(settings.remove("__disableXmlLimits"));
      final Importer importer = new Importer(db, null);
      importer.setSettings(settings);
      final Map<String, Object> stats = liftXmlLimits ? loadWithoutXmlLimits(importer) : importer.load();
      final StringBuilder sb = new StringBuilder("{\"ok\":true,\"stats\":");
      if (stats == null)
        sb.append("null");
      else
        NativeCodec.append(sb, stats);
      return ArcadeNative.out(sb.append('}').toString());
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  @CEntryPoint(name = "arcadedbpy_export")
  public static CCharPointer exportDatabase(final IsolateThread thread, final long dbh, final CCharPointer path, final CCharPointer format,
      final int overwrite, final CCharPointer settingsJson) {
    try {
      final Database db = ArcadeNative.db(dbh);
      final Exporter exporter = new Exporter(db, ArcadeNative.str(path));
      exporter.setFormat(ArcadeNative.str(format));
      exporter.setOverwrite(overwrite != 0);
      final Map<String, String> settings = new HashMap<>();
      for (final Map.Entry<String, Object> e : args(settingsJson).entrySet())
        settings.put(e.getKey(), String.valueOf(e.getValue()));
      if (!settings.isEmpty())
        exporter.setSettings(settings);
      final Map<String, Object> stats = exporter.exportDatabase();
      final StringBuilder sb = new StringBuilder("{\"ok\":true,\"stats\":");
      NativeCodec.append(sb, stats == null ? new HashMap<String, Object>() : stats);
      return ArcadeNative.out(sb.append('}').toString());
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }

  // ---- Python functions in SQL and record events: arcadedbpy_cb(op, json)

  /*
   * One entry point for the callback registry of the Python side (functions and record events), JSON in and out like the
   * rest: {"ok":true,..} or {"ok":true,"refused":"text"} when the request is understood but not allowed (Python raises the
   * text as an ArcadeDBError). The engine logic is the one of the JPype bridge (src/java/com/arcadedb/python/PythonFunctions
   * and PythonRecordEvents): same checks, same wording, same veto and failure rules; only the call into Python differs (the
   * upcall, with JSON). Keep the two in step.
   *
   * ops: fn_register {name,cb,min,max,det,replace}  fn_unregister {h}  ev_register {db,type,event,cb}  ev_remove {h}
   * A handle (h) names a registration for the unregister call; the reply to a replace or an unregister carries the callback id
   * of the registration that went away ("dropped"), so Python can forget it.
   */

  private static final Object REGISTRY = new Object();
  private static final Map<Long, Object> HANDLES = new ConcurrentHashMap<>();
  private static final AtomicLong NEXT_HANDLE = new AtomicLong(1);

  static String describe(final Throwable t) {
    final String message = t.getMessage();
    return message == null || message.isEmpty() ? t.getClass().getName() : message;
  }

  /** The reply of a Python call that must return a value: a missing reply or an {"error"} reply fails with Python's text. */
  @SuppressWarnings("unchecked")
  private static Map<String, Object> answer(final String reply) {
    if (reply == null)
      throw new IllegalStateException("the call was interrupted before Python returned a value");
    final Map<String, Object> r = (Map<String, Object>) Json.parse(reply);
    if (r.get("error") != null)
      throw new IllegalStateException(String.valueOf(r.get("error")));
    return r;
  }

  /** A record as a tagged dict with its category, for Python to wrap as a Document, Vertex or Edge. */
  static void appendRecord(final StringBuilder sb, final Document doc) {
    sb.append('{');
    if (doc.getIdentity() != null) {
      sb.append("\"@rid\":");
      NativeCodec.quote(sb, doc.getIdentity().toString());
      sb.append(',');
    }
    sb.append("\"@type\":");
    NativeCodec.quote(sb, doc.getTypeName());
    sb.append(",\"@cat\":\"").append(doc instanceof Vertex ? 'v' : doc instanceof Edge ? 'e' : 'd').append('"');
    final StringBuilder props = new StringBuilder();
    try {
      for (final String name : doc.getPropertyNames()) {
        props.append(',');
        NativeCodec.quote(props, name);
        props.append(':');
        NativeCodec.append(props, doc.get(name));
      }
    } catch (final com.arcadedb.exception.RecordNotFoundException e) {
      props.setLength(0); // an after_delete event of a record that was not loaded: it is gone, only its identity is left to report
    }
    sb.append(props).append('}');
  }

  /**
   * A SQL function whose body is a Python callable. The engine thread that runs the statement calls the upcall with
   * {"k":"fn","args":[..]} (tagged values as parameters, a record argument as a dict with @rid, @type and @cat) and expects
   * {"v":<value>} or {"error":"text"}; any failure is thrown as a CommandExecutionException from the function, so the
   * statement fails with the Python message.
   */
  static final class PythonFunction extends SQLFunctionAbstract {
    final long handle = NEXT_HANDLE.getAndIncrement();
    final long cb;
    private final int min, max;
    private final boolean deterministic;
    volatile boolean revoked;

    PythonFunction(final String name, final long cb, final int min, final int max, final boolean deterministic) {
      super(name);
      this.cb = cb;
      this.min = min;
      this.max = max;
      this.deterministic = deterministic;
    }

    @Override
    public Object execute(final Object self, final Identifiable record, final Object result, final Object[] params, final CommandContext ctx) {
      final String name = getName();
      if (revoked)
        throw new com.arcadedb.exception.CommandExecutionException("Python function '" + name + "' was unregistered");
      if (params.length < min || params.length > max)
        throw new com.arcadedb.exception.CommandExecutionException(
            "Python function '" + name + "' takes " + arity() + " argument(s), got " + params.length);
      try {
        final StringBuilder sb = new StringBuilder("{\"k\":\"fn\",\"args\":[");
        for (int i = 0; i < params.length; i++) {
          if (i > 0)
            sb.append(',');
          if (params[i] instanceof Document doc)
            appendRecord(sb, doc);
          else
            NativeCodec.append(sb, params[i]);
        }
        return answer(upcall(cb, sb.append("]}").toString())).get("v");
      } catch (final Throwable t) {
        throw new com.arcadedb.exception.CommandExecutionException("Python function '" + name + "' failed: " + describe(t), t);
      }
    }

    private String arity() {
      if (min == max)
        return String.valueOf(min);
      return max == Integer.MAX_VALUE ? "at least " + min : min + " to " + max;
    }

    @Override
    public int getMinArgs() {
      return min;
    }

    @Override
    public int getMaxArgs() {
      return max;
    }

    @Override
    public boolean isDeterministic() {
      return deterministic;
    }

    @Override
    public String getSyntax() {
      return getName() + "(" + (max == 0 ? "" : "<args>") + ") [Python]";
    }
  }

  private static boolean takenByEngine(final String key) {
    final DefaultSQLFunctionFactory factory = DefaultSQLFunctionFactory.getInstance();
    if (factory.hasFunction(key))
      return !(factory.getFunctionInstance(key) instanceof PythonFunction);
    return CypherBuiltinFunctions.isBuiltin(key) || CypherFunctionRegistry.hasFunction(key) || FunctionRegistry.hasFunction(key);
  }

  private static PythonFunction pythonFunction(final String key) {
    final DefaultSQLFunctionFactory factory = DefaultSQLFunctionFactory.getInstance();
    return factory.hasFunction(key) && factory.getFunctionInstance(key) instanceof PythonFunction f ? f : null;
  }

  /** Revokes and unregisters a function; the callback id it had, or 0 when it was not the registered one any more. */
  private static long removeFunction(final PythonFunction function) {
    function.revoked = true;
    HANDLES.remove(function.handle);
    final String key = function.getName();
    final DefaultSQLFunctionFactory factory = DefaultSQLFunctionFactory.getInstance();
    if (factory.hasFunction(key) && factory.getFunctionInstance(key) == function) {
      factory.unregister(key);
      FunctionRegistry.unregister(key);
    }
    return function.cb;
  }

  /** The listener of one event of a Python callback: a before_* callback may veto, any failure fails the operation. */
  static final class PythonListener implements BeforeRecordCreateListener, BeforeRecordUpdateListener, BeforeRecordDeleteListener,
      AfterRecordCreateListener, AfterRecordUpdateListener, AfterRecordDeleteListener {
    final long handle = NEXT_HANDLE.getAndIncrement();
    final long cb;
    final String event;
    final RecordEvents events;

    PythonListener(final RecordEvents events, final String event, final long cb) {
      this.events = events;
      this.event = event;
      this.cb = cb;
    }

    private boolean dispatch(final Record record) {
      if (!(record instanceof Document doc))
        return true;
      try {
        final StringBuilder sb = new StringBuilder("{\"k\":\"ev\",\"e\":\"").append(event).append("\",\"rec\":");
        appendRecord(sb, doc);
        return !Boolean.FALSE.equals(answer(upcall(cb, sb.append('}').toString())).get("v"));
      } catch (final Throwable t) {
        throw new DatabaseOperationException("Python '" + event + "' callback failed: " + describe(t), t);
      }
    }

    @Override
    public boolean onBeforeCreate(final Record record) {
      return dispatch(record);
    }

    @Override
    public boolean onBeforeUpdate(final Record record) {
      return dispatch(record);
    }

    @Override
    public boolean onBeforeDelete(final Record record) {
      return dispatch(record);
    }

    @Override
    public void onAfterCreate(final Record record) {
      dispatch(record);
    }

    @Override
    public void onAfterUpdate(final Record record) {
      dispatch(record);
    }

    @Override
    public void onAfterDelete(final Record record) {
      dispatch(record);
    }

    void register() {
      switch (event) {
      case "before_create" -> events.registerListener((BeforeRecordCreateListener) this);
      case "before_update" -> events.registerListener((BeforeRecordUpdateListener) this);
      case "before_delete" -> events.registerListener((BeforeRecordDeleteListener) this);
      case "after_create" -> events.registerListener((AfterRecordCreateListener) this);
      case "after_update" -> events.registerListener((AfterRecordUpdateListener) this);
      case "after_delete" -> events.registerListener((AfterRecordDeleteListener) this);
      default -> throw new IllegalArgumentException("Unknown record event: " + event);
      }
    }

    void unregister() {
      switch (event) {
      case "before_create" -> events.unregisterListener((BeforeRecordCreateListener) this);
      case "before_update" -> events.unregisterListener((BeforeRecordUpdateListener) this);
      case "before_delete" -> events.unregisterListener((BeforeRecordDeleteListener) this);
      case "after_create" -> events.unregisterListener((AfterRecordCreateListener) this);
      case "after_update" -> events.unregisterListener((AfterRecordUpdateListener) this);
      case "after_delete" -> events.unregisterListener((AfterRecordDeleteListener) this);
      default -> throw new IllegalArgumentException("Unknown record event: " + event);
      }
    }
  }

  private static CCharPointer refused(final String text) {
    final StringBuilder sb = new StringBuilder("{\"ok\":true,\"refused\":");
    NativeCodec.quote(sb, text);
    return ArcadeNative.out(sb.append('}').toString());
  }

  private static long longOf(final Object v) {
    return ((Number) v).longValue();
  }

  @CEntryPoint(name = "arcadedbpy_cb")
  public static CCharPointer callbackRegistry(final IsolateThread thread, final CCharPointer op, final CCharPointer json) {
    try {
      final Map<String, Object> a = args(json);
      switch (ArcadeNative.str(op)) {
      case "fn_register": {
        final String name = String.valueOf(a.get("name"));
        final String key = name.toLowerCase(java.util.Locale.ENGLISH);
        synchronized (REGISTRY) {
          if (takenByEngine(key))
            return refused("Cannot register '" + name + "': it is already a function of the engine");
          final PythonFunction old = pythonFunction(key);
          if (old != null && !Boolean.TRUE.equals(a.get("replace")))
            return refused("A Python function '" + name + "' is already registered (pass replace=True to replace it)");
          final long dropped = old == null ? 0 : removeFunction(old);
          final PythonFunction function = new PythonFunction(key, longOf(a.get("cb")), (int) longOf(a.get("min")), (int) longOf(a.get("max")),
              Boolean.TRUE.equals(a.get("det")));
          DefaultSQLFunctionFactory.getInstance().register(function);
          HANDLES.put(function.handle, function);
          return ArcadeNative.out("{\"ok\":true,\"h\":" + function.handle + ",\"dropped\":" + dropped + "}");
        }
      }
      case "fn_unregister": {
        synchronized (REGISTRY) {
          final Object handle = HANDLES.get(longOf(a.get("h")));
          final long dropped = handle instanceof PythonFunction f ? removeFunction(f) : 0;
          return ArcadeNative.out("{\"ok\":true,\"dropped\":" + dropped + "}");
        }
      }
      case "ev_register": {
        final Database db = ArcadeNative.db(longOf(a.get("db")));
        final String type = (String) a.get("type");
        final RecordEvents events;
        if (type == null)
          events = db.getEvents();
        else {
          if (!db.getSchema().existsType(type))
            return refused("Type '" + type + "' does not exist");
          events = db.getSchema().getType(type).getEvents();
        }
        final PythonListener listener = new PythonListener(events, String.valueOf(a.get("event")), longOf(a.get("cb")));
        listener.register();
        HANDLES.put(listener.handle, listener);
        return ArcadeNative.out("{\"ok\":true,\"h\":" + listener.handle + "}");
      }
      case "ev_remove": {
        final Object handle = HANDLES.remove(longOf(a.get("h")));
        if (handle instanceof PythonListener listener)
          listener.unregister();
        return ArcadeNative.out("{\"ok\":true,\"dropped\":" + (handle instanceof PythonListener l ? l.cb : 0) + "}");
      }
      default:
        throw new IllegalArgumentException("unknown callback op " + ArcadeNative.str(op));
      }
    } catch (final Throwable t) {
      return ArcadeNative.err(t);
    }
  }
}
