/*
 * Python-bindings bridge: bulk document insertion.
 *
 * Database.insert_many() from Python would otherwise pay ~5 JNI calls per
 * row (newDocument + set per property + save), which caps ingest around
 * 30-130k rows/s regardless of engine speed. This helper accepts the rows
 * as ONE JSON string and loops Java-side, so the whole batch costs one bulk
 * string copy plus the engine's own write path.
 *
 * Two modes: transactional batches on the calling thread (commitEvery), or
 * the async executor's parallel bucket writers (insertManyJsonParallel; the
 * Python insert_many wrapper waits for completion itself, then reads the
 * failures the writers reported). insertColumns takes whole columns instead of
 * JSON (Database.insert_columns); insertManyColumns is the same for a chunk of insert_many rows whose columns each hold one kind of
 * value, and stores every number as the JSON text route did (see narrowed and carriedByText). Float vectors for ARRAY_OF_FLOATS properties cross as binary matrices (FloatVectors), beside
 * the JSON or as a column. The boxDoubles/boxLongs
 * helpers below serve AsyncExecutor.append_samples' numpy fast path.
 *
 * JSON-representable property values (str/int/float/bool/null and nested
 * lists/maps thereof), plus a date-time, date, Decimal or byte[] sitting
 * directly in a row, which cross as tagged values (see untag). The Python side
 * sends a row with any other value (NaN, an integer beyond 64 bits, a date-time
 * inside a list or map) down the per-row path (new_document, or new_vertex for
 * a vertex type), that row only.
 *
 * Every entry point loads a document type or a vertex type: a vertex type gets
 * real vertices (db.newVertex), as INSERT INTO does on the SQL path and on the
 * native wheel; an edge type is refused, because an edge needs both endpoints.
 */
package com.arcadedb.python;

import com.arcadedb.database.Database;
import com.arcadedb.database.MutableDocument;
import com.arcadedb.database.Record;
import com.arcadedb.database.async.ErrorCallback;
import com.arcadedb.database.async.NewRecordCallback;
import com.arcadedb.exception.NeedRetryException;
import com.arcadedb.schema.DocumentType;
import com.arcadedb.schema.EdgeType;
import com.arcadedb.schema.VertexType;
import com.arcadedb.serializer.json.JSONArray;
import com.arcadedb.serializer.json.JSONObject;

import java.util.Map;
import java.util.function.IntPredicate;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

public final class DocumentBatcher {

  private DocumentBatcher() {
  }

  public static long insertManyJson(final Database db, final String typeName, final String jsonRows,
      final int commitEvery, final boolean parallel) {
    return insertManyJson(db, typeName, jsonRows, commitEvery, parallel, null, null);
  }

  /**
   * As {@link #insertManyJson(Database, String, String, int, boolean)}, with float vectors that did not go through the JSON
   * text: {@code vectorNames[c]} is set on row i to row i of {@code vectors[c]}, a {@link FloatVectors.Matrix} of exactly as
   * many rows as the JSON has. Both are null when there are none.
   */
  public static long insertManyJson(final Database db, final String typeName, final String jsonRows,
      final int commitEvery, final boolean parallel, final String[] vectorNames, final Object[] vectors) {
    final JSONArray rows = new JSONArray(jsonRows);
    final int n = rows.length();
    FloatVectors.check(vectorNames, vectors, n);
    if (parallel) {
      // Wait for the writers and raise what they reported: a count of n while records were dropped would pass silently.
      final AsyncFailures failures = insertManyJsonParallel(db, typeName, rows, vectorNames, vectors);
      db.async().waitCompletion();
      if (failures.getCount() > 0)
        throw new IllegalStateException(failures.getCount() + " of " + n + " rows were not inserted; the first failure: " + failures.getFirstMessage());
      return failures.getSaved();
    }
    // A caller's own transaction is the caller's to commit or roll back: batch
    // commits and the failure rollback apply only to the transactions opened
    // here, matching the Python per-row fallback (#7882).
    final boolean vertex = n > 0 && isVertexType(db, typeName);
    return writeChunks(db, n, commitEvery, i -> {
      final MutableDocument doc = newRecord(db, typeName, vertex);
      fill(doc, rows.getJSONObject(i), i, vectorNames, vectors);
      return saved(doc);
    });
  }

  /**
   * Columnar insert: the documents are built Java-side from whole columns, so each column crosses the FFI once (a long[] or
   * double[] copied from a numpy buffer, a boolean[], a StringColumn (one UTF-8 byte[] plus the int[] offsets), a TemporalColumn (one
   * long[] of epoch ticks), or an Object[] of boxed numbers, Strings of a mixed column, and nulls) instead of one
   * JSON text per batch (bindings issue #150: 2.24x over insertManyJson on the first
   * 2,000,000 TPC-H SF1 line items, nine typed properties, commit every 10,000, same sums and count).
   *
   * Same failure contract as insertManyJson (#7882): batch commits and the failure rollback apply only to a transaction
   * opened here; a caller's own transaction is the caller's to commit or roll back.
   *
   * @param columns one array per name, each of length n: long[], double[], boolean[], Object[], a FloatVectors.Matrix, a
   *                StringColumn or a TemporalColumn; a null element (or null row of a StringColumn or TemporalColumn) sets the
   *                property to null, as a JSON null does on the insertManyJson path
   */
  public static long insertColumns(final Database db, final String typeName, final String[] names, final Object[] columns,
      final int n, final int commitEvery) {
    return insertColumns(db, typeName, names, columns, n, commitEvery, false);
  }

  /**
   * The columns of one insert_many chunk (every row has the same keys in the same order and each column holds one kind of value): as
   * {@link #insertColumns}, except that a whole number is stored as the JSON text route stored it, an Integer when it fits an int and a
   * Long beyond, so the type of a schemaless property does not depend on which route carried the chunk (see {@link #narrowed}). A row
   * the text could not have carried (a NaN, an infinity or a subnormal double) keeps every whole number a Long, as the per-row path
   * stores it (see {@link #carriedByText}).
   */
  public static long insertManyColumns(final Database db, final String typeName, final String[] names, final Object[] columns,
      final int n, final int commitEvery) {
    return insertColumns(db, typeName, names, columns, n, commitEvery, true);
  }

  private static long insertColumns(final Database db, final String typeName, final String[] names, final Object[] columns,
      final int n, final int commitEvery, final boolean narrowIntegers) {
    checkColumns(names, columns, n);
    final boolean vertex = n > 0 && isVertexType(db, typeName);
    return writeChunks(db, n, commitEvery, i -> {
      final MutableDocument doc = newRecord(db, typeName, vertex);
      fillRow(doc, names, columns, i, narrowIntegers);
      return saved(doc);
    });
  }

  /**
   * The retries of a chunk and the back-off before them are the engine's GraphBatch defaults (commitRetries 10, commitRetryDelayMs 1000,
   * doubling up to 10 s), so a load that went through createVertices before keeps the same patience.
   */
  private static final int  COMMIT_RETRIES          = 10;
  private static final long COMMIT_RETRY_DELAY_MS   = 1_000L;
  private static final long MAX_COMMIT_RETRY_DELAY_MS = 10_000L;

  /**
   * Saves the document and tells whether it was written: a before_create listener that vetoes the record makes save() return without
   * an error and without an identity, so the row is not counted among the stored ones.
   */
  private static boolean saved(final MutableDocument doc) {
    doc.save();
    return doc.getIdentity() != null;
  }

  /**
   * Writes rows [0, n) with writeRow (build and save row i; true when the record was stored, false when a listener vetoed it), in transactions opened here: one per commitEvery rows (0: one for all). A
   * chunk whose save or commit raises a NeedRetryException (an MVCC conflict with another writer, a lock timeout) is rolled back and
   * written again from its first row after a back-off, up to COMMIT_RETRIES times; after the last attempt the error is thrown unchanged.
   * Any other failure rolls the open chunk back and is thrown; the chunks committed before it stay. A transaction the caller opened is the
   * caller's: the rows join it, nothing is committed, rolled back or retried here. Returns the number of rows stored (a chunk that is
   * written again counts once).
   */
  private static long writeChunks(final Database db, final int n, final int commitEvery, final IntPredicate writeRow) {
    long stored = 0;
    if (db.isTransactionActive()) {
      for (int i = 0; i < n; i++)
        if (writeRow.test(i))
          stored++;
      return stored;
    }
    for (int from = 0; from < n;) {
      final int to = commitEvery > 0 ? (int) Math.min((long) n, (long) from + commitEvery) : n;
      for (int attempt = 0;;) {
        try {
          long inChunk = 0;
          db.begin();
          for (int i = from; i < to; i++)
            if (writeRow.test(i))
              inChunk++;
          db.commit();
          stored += inChunk;
          break;
        } catch (final NeedRetryException e) {
          if (!rollbackQuietly(db, e) || ++attempt > COMMIT_RETRIES)
            throw e;
          backoffBeforeRetry(attempt);
        } catch (final Throwable e) {
          rollbackQuietly(db, e);
          throw e;
        }
      }
      from = to;
    }
    return stored;
  }

  /** Rolls back the open transaction, if any; false when the rollback itself failed (the failure is added to e as suppressed). */
  private static boolean rollbackQuietly(final Database db, final Throwable e) {
    if (!db.isTransactionActive())
      return true;
    try {
      db.rollback();
      return true;
    } catch (final Throwable rollbackError) {
      e.addSuppressed(rollbackError);
      return false;
    }
  }

  private static void backoffBeforeRetry(final int attempt) {
    long delay = COMMIT_RETRY_DELAY_MS;
    for (int i = 1; i < attempt && delay < MAX_COMMIT_RETRY_DELAY_MS; i++)
      delay = Math.min(delay * 2, MAX_COMMIT_RETRY_DELAY_MS);
    try {
      Thread.sleep(delay);
    } catch (final InterruptedException ie) {
      Thread.currentThread().interrupt();
      throw new NeedRetryException("Interrupted while waiting to retry the commit of a bulk-insert chunk");
    }
  }

  /**
   * The parallel twin of insertColumns: each document is built Java-side from the columns and handed to the async executor's
   * bucket writers, as insertManyJsonParallel does with parsed JSON rows. The caller waits for completion, then reads the
   * failures the writers reported (a record they reject reaches only the error callback).
   */
  public static AsyncFailures insertColumnsParallel(final Database db, final String typeName, final String[] names,
      final Object[] columns, final int n) {
    return insertColumnsParallel(db, typeName, names, columns, n, false);
  }

  /** The parallel twin of {@link #insertManyColumns}. */
  public static AsyncFailures insertManyColumnsParallel(final Database db, final String typeName, final String[] names,
      final Object[] columns, final int n) {
    return insertColumnsParallel(db, typeName, names, columns, n, true);
  }

  private static AsyncFailures insertColumnsParallel(final Database db, final String typeName, final String[] names,
      final Object[] columns, final int n, final boolean narrowIntegers) {
    checkColumns(names, columns, n);
    final AsyncFailures failures = new AsyncFailures();
    final ErrorCallback onError = failures::record;
    final NewRecordCallback onStored = failures::stored;
    final boolean vertex = n > 0 && isVertexType(db, typeName);
    for (int i = 0; i < n; i++) {
      final MutableDocument doc = newRecord(db, typeName, vertex);
      fillRow(doc, names, columns, i, narrowIntegers);
      db.async().createRecord(doc, onStored, onError);
    }
    return failures;
  }

  /**
   * Whether the bulk load into the type creates vertices (true) or documents (false). Resolved once per call, so a row costs no
   * schema lookup. A type that does not exist raises the schema's own SchemaException, as newDocument did.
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

  private static MutableDocument newRecord(final Database db, final String typeName, final boolean vertex) {
    return vertex ? db.newVertex(typeName) : db.newDocument(typeName);
  }

  static void checkColumns(final String[] names, final Object[] columns, final int n) {
    final int k = names.length;
    if (columns.length != k)
      throw new IllegalArgumentException("columns has " + columns.length + " arrays for " + k + " names");
    for (int c = 0; c < k; c++) {
      final Object col = columns[c];
      final int len;
      if (col instanceof long[] a)
        len = a.length;
      else if (col instanceof double[] a)
        len = a.length;
      else if (col instanceof boolean[] a)
        len = a.length;
      else if (col instanceof Object[] a)
        len = a.length;
      else if (col instanceof FloatVectors.Matrix m)
        len = m.rows();
      else if (col instanceof StringColumn s)
        len = s.rows();
      else if (col instanceof TemporalColumn t)
        len = t.rows();
      else
        throw new IllegalArgumentException("column '" + names[c] + "' is a " + (col == null ? "null" : col.getClass().getName())
            + ", not a long[], double[], boolean[], Object[], FloatVectors.Matrix, StringColumn or TemporalColumn");
      if (len != n)
        throw new IllegalArgumentException("column '" + names[c] + "' has " + len + " values for " + n + " rows");
    }
  }

  /**
   * The value a JSON number token becomes in the engine (JSONObject.parseNumber): an Integer when a whole number fits an int, a Long
   * beyond. The columns of a numpy long[] hold every whole number as a long, which would store a Long where the text route stored an
   * Integer, so the insert_many columns narrow it back. Written with returns, not a conditional: {@code c ? (int) v : v} would promote
   * both arms to long.
   */
  private static Object narrowed(final long v) {
    if (v >= Integer.MIN_VALUE && v <= Integer.MAX_VALUE)
      return (int) v;
    return v;
  }

  /**
   * Whether the JSON text route could have carried row i. The text cannot carry a NaN, an infinity or a subnormal double (the engine's
   * parser reads 5e-324 as a BigDecimal), so Python sends a row that has one down the per-row path, which stores every whole number of
   * that row as a Long: the same value the text would have made an Integer. insert_many columns keep that for such a row, so what a
   * record stores does not depend on which route carried its chunk. Only a double[] and an Object[] (a column with a null) can hold one.
   */
  private static boolean carriedByText(final Object[] columns, final int i) {
    for (final Object col : columns) {
      if (col instanceof double[] a) {
        if (!textDouble(a[i]))
          return false;
      } else if (col instanceof Object[] o && o[i] instanceof Double d && !textDouble(d))
        return false;
    }
    return true;
  }

  /** A double the JSON text keeps as a double: finite, and zero or at least the smallest normal value (Double.MIN_NORMAL). */
  private static boolean textDouble(final double v) {
    return Double.isFinite(v) && (v == 0.0 || Math.abs(v) >= Double.MIN_NORMAL);
  }

  private static void fillRow(final MutableDocument doc, final String[] names, final Object[] columns, final int i,
      final boolean narrowIntegers) {
    final boolean narrow = narrowIntegers && carriedByText(columns, i);
    for (int c = 0; c < names.length; c++) {
      final Object col = columns[c];
      Object v;
      if (col instanceof long[] a)
        v = narrow ? narrowed(a[i]) : (Object) a[i];
      else if (col instanceof double[] a)
        v = a[i];
      else if (col instanceof boolean[] a)
        v = a[i];
      else if (col instanceof FloatVectors.Matrix m)
        v = m.row(i);
      else if (col instanceof StringColumn s)
        v = s.get(i);
      else if (col instanceof TemporalColumn t)
        v = t.get(i);
      else {
        v = ((Object[]) col)[i];
        if (narrow && v instanceof Long l)
          v = narrowed(l);
      }
      doc.set(names[c], v);
    }
  }

  /**
   * The failures the async writers reported for one parallel load. A record the writers reject (a duplicate key, a
   * failed batch commit that abandons every record buffered with it) reaches only the per-record error callback and the
   * executor's global one, which by default just logs: without this the load returned its input row count while
   * dropping records (ArcadeData/arcadedb#8478: register an error callback "so a failed record can't pass silently").
   * Read it after waitCompletion().
   */
  public static final class AsyncFailures {
    private final AtomicLong                 count = new AtomicLong();
    private final AtomicReference<Throwable> first = new AtomicReference<>();
    private final AtomicLong                 saved = new AtomicLong();

    /** The writers' new-record callback: a record a before_create listener vetoed comes back without an identity and is not counted. */
    void stored(final Record record) {
      if (record.getIdentity() != null)
        saved.incrementAndGet();
    }

    /** How many records the writers stored (read after waitCompletion()). */
    public long getSaved() {
      return saved.get();
    }

    void record(final Throwable exception) {
      count.incrementAndGet();
      first.compareAndSet(null, exception);
    }

    public long getCount() {
      return count.get();
    }

    public String getFirstMessage() {
      final Throwable t = first.get();
      return t == null ? null : t.toString();
    }
  }

  public static AsyncFailures insertManyJsonParallel(final Database db, final String typeName, final String jsonRows) {
    return insertManyJsonParallel(db, typeName, jsonRows, null, null);
  }

  /** The parallel twin of {@link #insertManyJson(Database, String, String, int, boolean, String[], Object[])}. */
  public static AsyncFailures insertManyJsonParallel(final Database db, final String typeName, final String jsonRows,
      final String[] vectorNames, final Object[] vectors) {
    final JSONArray rows = new JSONArray(jsonRows);
    FloatVectors.check(vectorNames, vectors, rows.length());
    return insertManyJsonParallel(db, typeName, rows, vectorNames, vectors);
  }

  private static AsyncFailures insertManyJsonParallel(final Database db, final String typeName, final JSONArray rows,
      final String[] vectorNames, final Object[] vectors) {
    final AsyncFailures failures = new AsyncFailures();
    final ErrorCallback onError = failures::record;
    final NewRecordCallback onStored = failures::stored;
    final int n = rows.length();
    final boolean vertex = n > 0 && isVertexType(db, typeName);
    for (int i = 0; i < n; i++) {
      final MutableDocument doc = newRecord(db, typeName, vertex);
      fill(doc, rows.getJSONObject(i), i, vectorNames, vectors);
      db.async().createRecord(doc, onStored, onError);
    }
    return failures;
  }

  /** Box primitive columns Java-side so numpy arrays can cross the FFI as
   * one buffer copy and still feed Object[]-typed engine APIs (e.g.
   * TimeSeriesEngine.appendSamples). */
  public static Object[] boxDoubles(final double[] a) {
    final Object[] out = new Object[a.length];
    for (int i = 0; i < a.length; i++)
      out[i] = a[i];
    return out;
  }

  public static Object[] boxLongs(final long[] a) {
    final Object[] out = new Object[a.length];
    for (int i = 0; i < a.length; i++)
      out[i] = a[i];
    return out;
  }

  /**
   * A tagged value from the Python side, {"\u0001": [kind, payload]}: T LocalDateTime (UTC wall clock), D LocalDate, n BigDecimal,
   * b byte[] (base64): the objects the per-row path (type_conversion.convert_python_to_java) builds. Anything else is returned unchanged.
   */
  /**
   * One value of a parsed JSON row, as the engine stores it: a nested object or array becomes a plain Map or List (a parsed
   * JSONArray stored as it is reads back as a JSONArray inside the transaction that wrote it) and a tagged value is decoded. A
   * scalar comes back as it is, after two type tests: the graph batches call this per value, so it adds nothing to a scalar row.
   */
  static Object value(final Object v) {
    if (v instanceof JSONObject o)
      return untag(o.toMap());
    if (v instanceof JSONArray a)
      return a.toList();
    return v;
  }

  static Object untag(final Object v) {
    if (v instanceof Map<?, ?> m && m.size() == 1 && m.get("\u0001") instanceof java.util.List<?> t && t.size() == 2
        && t.get(0) instanceof String kind && t.get(1) instanceof String s) {
      switch (kind) {
      case "T":
        return java.time.LocalDateTime.parse(s);
      case "D":
        return java.time.LocalDate.parse(s);
      case "n":
        return new java.math.BigDecimal(s);
      case "b":
        return java.util.Base64.getDecoder().decode(s);
      default:
        throw new IllegalArgumentException("unknown value tag " + kind);
      }
    }
    return v;
  }

  private static void fill(final MutableDocument doc, final JSONObject row, final int i, final String[] vectorNames,
      final Object[] vectors) {
    // toMap() turns nested objects and arrays into plain Map and List. Storing the parsed JSONArray itself reads back
    // as a JSONArray inside the transaction that wrote it, and only becomes a list once the record is serialized.
    for (final Map.Entry<String, Object> entry : row.toMap().entrySet())
      doc.set(entry.getKey(), untag(entry.getValue()));
    if (vectorNames != null)
      for (int c = 0; c < vectorNames.length; c++)
        doc.set(vectorNames[c], ((FloatVectors.Matrix) vectors[c]).row(i));
  }
}
