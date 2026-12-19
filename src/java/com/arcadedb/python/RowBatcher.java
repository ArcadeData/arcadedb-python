/*
 * Python-bindings bridge: batched row transport.
 *
 * Materializing large result sets from Python via JPype costs 2+C boundary
 * crossings per row (hasNext/next + one getProperty per column), which
 * dominates wide scans (measured 15-21x slower than Java-native iteration).
 * This helper serializes up to `max` rows into ONE JSON-array string
 * Java-side, so Python pays a single crossing per batch and parses with the
 * C-fast json module (measured ~6x faster end-to-end, ~2.7x of Java-native).
 *
 * Rows are serialized property-by-property into the engine's JSONObject,
 * which since 26.7.2 (#4967) serializes primitive arrays like float[] as
 * real JSON arrays natively.
 *
 * This class has NO temporal encoding of its own (#10522): every date and
 * date-time is written by JSONObject.put, the writer the engine uses for the
 * rows of a projection and for the members of a list or a map of any row, and
 * ColumnBatcher's epoch milliseconds are the same numbers. A DATE is the epoch
 * milliseconds of its UTC midnight, never a count of days, whatever the JVM
 * time zone. The one place the engine writes days is the top level of a
 * record's own toJSON() (Result.to_json() of a SELECT FROM T row), which is
 * the form fromJSON() reads back for a DATE column; to_json_list() is not that
 * round trip, and test_temporal_writers_agree.py pins both.
 *
 * Compiled into arcadedb-python-bridge.jar during the wheel build
 * (scripts/Dockerfile.build and scripts/build-native.sh) and consumed by
 * ResultSet.to_json_list() in the Python bindings. Values carry JSON-native
 * types (DATE and DATETIME as epoch-millisecond integers, every DECIMAL as a
 * double), as documented on the Python side.
 */
package com.arcadedb.python;

import com.arcadedb.query.sql.executor.Result;
import com.arcadedb.query.sql.executor.ResultSet;
import com.arcadedb.serializer.json.JSONArray;
import com.arcadedb.serializer.json.JSONObject;

import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class RowBatcher {

  /** The key of a tagged value; Python reads the same character (the tag TypedRows uses). */
  static final String TAG = "\u0001";

  private RowBatcher() {
  }

  /**
   * JSON has no NaN or infinity, and the engine's writers turn them into null. This returns {@code value} with every
   * NaN, Infinity and -Infinity (a Double or Float, or an element of a float[], a double[], a Collection or a Map, at any
   * depth) replaced by the tag {@code {"\u0001": ["f", "NaN"]}} (the text is {@code Double.toString}), which Python turns
   * back into a float. A Float, and each element of a float[], is also widened to a double (a float[] becomes a double[]),
   * so the JSON text is the exact double and Python reads the same float that to_list() returns (#314). A BigDecimal is
   * turned into the double nearest to it, whatever its scale, so a DECIMAL is a Python float on both builds (#452); a value
   * that is too large for a double is the tagged infinity. A value that is none of these and has nothing non-finite is
   * returned as it is, with no copy, so the common row costs a few type tests per value.
   */
  static Object keepNonFinite(final Object value) {
    if (value instanceof Double) {
      final double d = (Double) value;
      return Double.isFinite(d) ? value : tag(d);
    }
    if (value instanceof Float) {
      // widened to a Double: the JSON writer prints a Float as the shortest float32 text ("0.1"), which Python reads as a
      // different double than the exact widening of the float32 that to_list() and the native build return
      final double d = ((Float) value).doubleValue();
      return Double.isFinite(d) ? (Object) d : tag(d);
    }
    if (value instanceof BigDecimal decimal) {
      // the JSON writer prints a BigDecimal with its own digits, so a scale of 0 has no fraction ("3"), which Python reads
      // as an int; the native build returns float(Decimal) for every DECIMAL, and so does this
      final double d = decimal.doubleValue();
      return Double.isFinite(d) ? (Object) d : tag(d);
    }
    if (value instanceof float[] floats) {
      final double[] wide = new double[floats.length];
      boolean finite = true;
      for (int i = 0; i < floats.length; i++) {
        wide[i] = floats[i];
        if (!Double.isFinite(wide[i]))
          finite = false;
      }
      if (finite)
        return wide;
      final List<Object> out = new ArrayList<>(wide.length);
      for (final double x : wide)
        out.add(Double.isFinite(x) ? (Object) x : tag(x));
      return out;
    }
    if (value instanceof double[] doubles) {
      for (final double d : doubles)
        if (!Double.isFinite(d)) {
          final List<Object> out = new ArrayList<>(doubles.length);
          for (final double x : doubles)
            out.add(Double.isFinite(x) ? (Object) x : tag(x));
          return out;
        }
      return value;
    }
    if (value instanceof Collection<?> collection) {
      List<Object> out = null;
      int i = 0;
      for (final Object element : collection) {
        final Object kept = keepNonFinite(element);
        if (kept != element && out == null) {
          out = new ArrayList<>(collection.size());
          int j = 0;
          for (final Object before : collection) {
            if (j++ == i)
              break;
            out.add(before);
          }
        }
        if (out != null)
          out.add(kept);
        i++;
      }
      return out != null ? out : value;
    }
    if (value instanceof Map<?, ?> map) {
      if (map.containsKey(TAG))
        return tagMap(map);
      Map<Object, Object> out = null;
      int i = 0;
      for (final Map.Entry<?, ?> entry : map.entrySet()) {
        final Object element = entry.getValue();
        final Object kept = keepNonFinite(element);
        if (kept != element && out == null) {
          out = new LinkedHashMap<>(map.size() * 2);
          int j = 0;
          for (final Map.Entry<?, ?> before : map.entrySet()) {
            if (j++ == i)
              break;
            out.put(before.getKey(), before.getValue());
          }
        }
        if (out != null)
          out.put(entry.getKey(), kept);
        i++;
      }
      return out != null ? out : value;
    }
    return value;
  }

  /**
   * A map that has the tag key itself, written as a tagged map {@code {TAG: ["m", [[key, value], ...]]}} (as the native build does).
   * Written as it is, a lone entry {@code {TAG: ["f", "NaN"]}} would be read back as the non-finite tag.
   */
  private static JSONObject tagMap(final Map<?, ?> map) {
    final List<Object> pairs = new ArrayList<>(map.size());
    for (final Map.Entry<?, ?> entry : map.entrySet()) {
      final List<Object> pair = new ArrayList<>(2);
      pair.add(String.valueOf(entry.getKey()));
      pair.add(keepNonFinite(entry.getValue()));
      pairs.add(pair);
    }
    final List<Object> payload = new ArrayList<>(2);
    payload.add("m");
    payload.add(pairs);
    return new JSONObject().put(TAG, new JSONArray(payload));
  }

  private static JSONObject tag(final double nonFinite) {
    return new JSONObject().put(TAG, new JSONArray(List.of("f", Double.toString(nonFinite))));
  }

  /**
   * Serialize up to {@code max} rows of the result set into a JSON array
   * string. Returns fewer than {@code max} rows only when the result set is
   * drained, so a caller can stop after a short batch instead of calling again
   * to see {@code "[]"}, and a drained result set is closed here, so the caller must not use it again.
   *
   * <p>The builder starts at the default size and grows: a 64 KB start was
   * allocated on every call and cost 2.5x the engine lookup on a one-row
   * result, while a large batch grows the default buffer at no measurable cost
   * (0.97x to 1.00x on a 9,892-row scan).
   */
  public static String nextJsonBatch(final ResultSet rs, final int max) {
    final StringBuilder sb = new StringBuilder();
    sb.append('[');
    int n = 0;
    while (n < max && rs.hasNext()) {
      final Result row = rs.next();
      if (n > 0)
        sb.append(',');
      appendRow(sb, row);
      n++;
    }
    if (n < max)
      closeDrained(rs);
    return sb.append(']').toString();
  }

  /**
   * The result set is drained, so the caller will not come back: close it here instead of making Python cross the
   * bridge once more just to call close() (a JPype call costs 3 to 4 microseconds, a fifth of a one-row read).
   * Best effort, like the Python-side close it replaces.
   */
  static void closeDrained(final ResultSet rs) {
    try {
      rs.close();
    } catch (final Exception ignored) {
      // closing is hygiene; the rows were read
    }
  }

  /** A top-level float[] of at least this many elements crosses as float32 bytes, not as JSON text (see nextJsonBatchVectors). */
  public static final int MIN_BINARY_DIM = 8;

  /**
   * Like {@link #nextJsonBatch} (same rows, same short-batch rule), but every top-level {@code float[]} property of
   * {@link #MIN_BINARY_DIM} elements or more is written as JSON {@code null} and its floats cross as raw float32 instead:
   * writing a 128-dimension vector as text costs {@code Double.toString} for each element on this side and a float parse
   * for each one in Python, which was most of the time of a read of vectors (#712). A float32 widens to the same double
   * the text carried (NaN, the infinities and -0.0 included), so Python reads the same values; the key keeps its place in
   * the row.
   *
   * <p>Returns {@code [json, floats, meta, names]}: the batch text; all vectors back to back as little-endian float32; for
   * each vector, in the order they were met, three little-endian int32 in {@code meta} (row index in the batch, element
   * count, index into {@code names}); and the distinct property names. A row that has the tag key as a property name is
   * written as before, with no vector taken out.
   */
  public static Object[] nextJsonBatchVectors(final ResultSet rs, final int max) {
    final StringBuilder sb = new StringBuilder();
    final Vectors vectors = new Vectors();
    sb.append('[');
    int n = 0;
    while (n < max && rs.hasNext()) {
      final Result row = rs.next();
      if (n > 0)
        sb.append(',');
      appendRow(sb, row, vectors, n);
      n++;
    }
    if (n < max)
      closeDrained(rs);
    sb.append(']');
    return new Object[] { sb.toString(), vectors.floatBytes(), vectors.metaBytes(), vectors.names.toArray(new String[0]) };
  }

  /** The vectors taken out of one batch. */
  private static final class Vectors {
    private float[]            data = new float[0];
    private int                size;
    private int[]              meta = new int[0];
    private int                metaSize;
    private final List<String> names = new ArrayList<>();

    void add(final int row, final String name, final float[] v) {
      if (size + v.length > data.length)
        data = Arrays.copyOf(data, Math.max(size + v.length, data.length * 2));
      System.arraycopy(v, 0, data, size, v.length);
      size += v.length;
      int nameIndex = names.indexOf(name);
      if (nameIndex < 0) {
        names.add(name);
        nameIndex = names.size() - 1;
      }
      if (metaSize + 3 > meta.length)
        meta = Arrays.copyOf(meta, Math.max(metaSize + 3, meta.length * 2));
      meta[metaSize++] = row;
      meta[metaSize++] = v.length;
      meta[metaSize++] = nameIndex;
    }

    byte[] floatBytes() {
      final ByteBuffer buf = ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN);
      buf.asFloatBuffer().put(data, 0, size);
      return buf.array();
    }

    byte[] metaBytes() {
      final ByteBuffer buf = ByteBuffer.allocate(metaSize * 4).order(ByteOrder.LITTLE_ENDIAN);
      buf.asIntBuffer().put(meta, 0, metaSize);
      return buf.array();
    }
  }

  private static void appendRow(final StringBuilder sb, final Result row) {
    appendRow(sb, row, null, 0);
  }

  private static void appendRow(final StringBuilder sb, final Result row, final Vectors vectors, final int rowIndex) {
    if (row.getPropertyNames().contains(TAG)) {
      // a row with a property named like the tag key: written as a tagged map, or a lone {TAG: [kind, payload]} reads as a tag
      final Map<String, Object> properties = new LinkedHashMap<>();
      for (final String property : row.getPropertyNames())
        properties.put(property, row.getProperty(property));
      sb.append(tagMap(properties));
      return;
    }
    final JSONObject obj = new JSONObject();
    for (final String property : row.getPropertyNames()) {
      // No conversion of our own: JSONObject.put anchors a LocalDate at UTC midnight whatever the JVM zone (#9037), writes a
      // java.util.Calendar as its epoch milliseconds like a Date (#9630), and writes a date past the range of a long of
      // milliseconds as its ISO text (#10483), where the encoder this replaced threw and failed the whole batch. The members
      // of a list or a map go the same way
      // The one exception: NaN and the infinities, which the writers would turn into null, travel as a tag
      final Object raw = row.getProperty(property);
      if (vectors != null && raw instanceof float[] floats && floats.length >= MIN_BINARY_DIM) {
        vectors.add(rowIndex, property, floats);
        obj.put(property, JSONObject.NULL);
        continue;
      }
      final Object value = keepNonFinite(raw);
      obj.put(property, value);
    }
    sb.append(obj);
  }
}
