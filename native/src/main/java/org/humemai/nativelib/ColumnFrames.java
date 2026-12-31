/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Result rows as one column frame for the Python native backend (arcadedbpy_next_col): the layout the JVM wheel's ColumnBatcher
 * writes, so one Python decoder (arcadedb/_columnar.py) reads both. A frame is
 *
 *   int32 LE header length, header JSON, then for each column its null bitmap and its buffer
 *
 * The header is {"count":n,"done":bool,"cols":[{"name":..,"type":..,"nulls":bytes,"bytes":bytes[,"dim":d]},..]} ("done" is an addition
 * to ColumnBatcher's header, which the decoder ignores). A null bitmap has bit i of byte i/8 set for a null row. A column type is
 *
 *   i8   int64 LE (Long, Integer, Short, Byte)      f8   float64 LE (Double, Float; a Float is its exact double)
 *   b1   one byte per row                           dt   int64 epoch milliseconds, dtu: epoch microseconds (see micros)
 *   f4v  dim float32 LE per row (float[])           f8v  dim float64 LE per row (double[])
 *   str  int32 LE offsets (n + 1) then UTF-8 bytes  dec  a BigDecimal as text in the str layout
 *   rid  two int64 LE per row: the bucket and the position of a record link (the text "#bucket:position")
 *   li8  a list of int64 per row (Long, Integer, Short, Byte or null elements) and lf8 a list of float64 (Double, Float or null
 *        elements; NaN and the infinities are values): int32 offsets (n + 1), a bitmap of the null elements (one bit per element
 *        of the flat array), then the elements of every list one after the other. A null row is an empty list under the row's
 *        null bit; an empty list and a null element are what they were in the json form
 *   json one JSON array of the column in the tagged encoding of NativeCodec: what no fixed layout carries without changing a value
 *        (maps, nested lists, lists of strings or of RIDs, lists that mix ints and floats, a list of nothing but nulls, embedded
 *        records, other record values, a RID that is not valid, BigInteger, a column that mixes kinds, a DATE or a time-zone-aware
 *        temporal next to datetimes with micros, a ragged vector, a Long beyond 2**53 next to a floating value)
 *
 * A frame holds at most {@code max} rows and stops once the rows read add up to about FRAME_BYTES, so the working set of a read is a frame
 * and not the table.
 */
package org.humemai.nativelib;

import com.arcadedb.database.RID;
import com.arcadedb.query.sql.executor.Result;
import com.arcadedb.query.sql.executor.ResultSet;

import java.io.ByteArrayOutputStream;
import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.Collection;
import java.util.Date;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

final class ColumnFrames {
  /** The rows of a frame add up to about this many bytes of values. */
  static final long FRAME_BYTES = 1L << 20;
  private static final long TWO53 = 1L << 53;

  private ColumnFrames() {
  }

  /** One frame and whether the rows are over (the cursor was read to its end). */
  static final class Frame {
    final byte[] bytes;
    final boolean done;

    Frame(final byte[] bytes, final boolean done) {
      this.bytes = bytes;
      this.done = done;
    }
  }

  private static long toEpochMillis(final Object v) {
    if (v instanceof Date d)
      return d.getTime();
    if (v instanceof Calendar c)
      return c.getTimeInMillis();
    if (v instanceof LocalDateTime ldt)
      return ldt.toInstant(ZoneOffset.UTC).toEpochMilli();
    if (v instanceof LocalDate ld)
      return ld.atStartOfDay().toInstant(ZoneOffset.UTC).toEpochMilli();
    if (v instanceof Instant i)
      return i.toEpochMilli();
    if (v instanceof ZonedDateTime z)
      return z.toInstant().toEpochMilli();
    if (v instanceof OffsetDateTime o)
      return o.toInstant().toEpochMilli();
    throw new IllegalArgumentException("not a temporal: " + v.getClass());
  }

  private static long toEpochMicros(final Object v) {
    if (v instanceof LocalDateTime ldt)
      return Math.addExact(Math.multiplyExact(ldt.toEpochSecond(ZoneOffset.UTC), 1_000_000L), ldt.getNano() / 1000);
    if (v instanceof Date d)
      return Math.multiplyExact(d.getTime(), 1000L);
    if (v instanceof Calendar c)
      return Math.multiplyExact(c.getTimeInMillis(), 1000L);
    throw new IllegalArgumentException("not a naive datetime: " + v.getClass());
  }

  private static boolean yearFits(final LocalDateTime ldt) {
    return ldt.getYear() >= 1 && ldt.getYear() <= 9999;
  }

  /**
   * The column kind of one list: "li8" (every element a Long, Integer, Short or Byte, or null), "lf8" (every element a Double or Float, or
   * null), "l0" (no element that is not null: it takes the kind of the other lists of the column) or "json" (a string, a boolean, a
   * nested value, ints next to floats: what no fixed layout carries without changing a value).
   */
  private static String listKind(final List<?> list) {
    String kind = "l0";
    for (final Object e : list) {
      if (e == null)
        continue;
      final String k;
      if (e instanceof Long || e instanceof Integer || e instanceof Short || e instanceof Byte)
        k = "li8";
      else if (e instanceof Double || e instanceof Float)
        k = "lf8";
      else
        return "json";
      if (kind.equals("l0"))
        kind = k;
      else if (!kind.equals(k))
        return "json";
    }
    return kind;
  }

  private static boolean isListKind(final String kind) {
    return kind.equals("li8") || kind.equals("lf8") || kind.equals("l0");
  }

  /** The kind of a column that holds lists of kind {@code a} and of kind {@code b}, or null when no list layout carries both. */
  private static String mergeListKinds(final String a, final String b) {
    if (!isListKind(a) || !isListKind(b))
      return null;
    if (a.equals(b) || b.equals("l0"))
      return a;
    if (a.equals("l0"))
      return b;
    return null; // ints next to floats: each element keeps its own type in a json column
  }

  /** The elements of the lists of a column of list kind (the size of the flat buffer), or -1 when the buffer would not fit an int32 offset. */
  private static long listElements(final List<Object[]> rows, final int c, final int count) {
    long total = 0;
    for (int r = 0; r < count; r++)
      if (rows.get(r)[c] instanceof List<?> l)
        total += l.size();
    return total <= (1 << 27) ? total : -1;
  }

  /** Approximate bytes for one value in a frame (a stop rule, not an exact size). */
  private static long estimate(final Object v) {
    if (v == null)
      return 1;
    if (v instanceof String s)
      return s.length() + 4L;
    if (v instanceof float[] a)
      return 4L * a.length;
    if (v instanceof double[] a)
      return 8L * a.length;
    if (v instanceof Number || v instanceof Boolean || v instanceof Date || v instanceof LocalDate || v instanceof LocalDateTime
        || v instanceof Instant)
      return 8;
    if (v instanceof Collection<?> c)
      return 16 + 16L * c.size();
    if (v instanceof Map<?, ?> m)
      return 16 + 32L * m.size();
    return 32;
  }

  // Keep the original row estimate for nested values (an embedded record can retain the parent buffer),
  // decimals (variable-length text), and vectors including nulls (one full slot per row).
  private static boolean canBudgetAlone(final Object value) {
    return value instanceof Long || value instanceof Integer || value instanceof Short || value instanceof Byte
        || value instanceof Double || value instanceof Float || value instanceof Boolean || value instanceof String
        || value instanceof Date || value instanceof LocalDate || value instanceof LocalDateTime || value instanceof Instant;
  }

  private static long estimateRow(final Result row, final Set<String> names) {
    long bytes = 0;
    for (final String name : names)
      bytes += estimate(row.getProperty(name));
    return bytes;
  }

  /**
   * The facets of a FACETS query ride on the frame that ends the rows, as they ride on the JSON reply that drains the cursor (the
   * cursor is closed with that frame, so Python could not ask later): {@code "facets"} is their JSON text as a string (Python reads
   * it as a reply is read, with the tagged values), {@code "ferr"} the error object of computing them, raised when they are read.
   * A statement without a FACETS clause adds nothing.
   */
  private static void appendFacets(final StringBuilder hdr, final ResultSet rs) {
    try {
      final StringBuilder facets = new StringBuilder();
      if (FacetsReply.append(facets, rs)) {
        hdr.append(",\"facets\":");
        NativeCodec.quote(hdr, facets.toString());
      }
    } catch (final Throwable t) {
      hdr.append(",\"ferr\":");
      NativeCodec.quote(hdr, ArcadeNative.errorJson(t));
    }
  }

  /**
   * The next frame of the cursor. {@code pinned} is the column set, or null to take the union of the names of the rows of this frame, in
   * order of first appearance. With {@code micros} a naive datetime column is epoch microseconds ("dtu") and a column with a DATE, a
   * time-zone-aware temporal or a year Python cannot hold is "json".
   *
   * The frame ends at {@code max} rows or when what it will hold reaches FRAME_BYTES: the larger of the sizes of the values read and of the
   * fixed-width buffers (rows times columns times 9 bytes, which a schemaless result with a different property in every row makes much
   * bigger than its values), so the allocation of a frame stays near its budget whatever the shape of the rows. A frame has one row at least.
   */
  static Frame next(final ResultSet rs, final int max, final String[] pinned, final boolean micros) {
    final int cap = Math.max(max, 1);
    final int initial = Math.min(cap, 1 << 14);
    final List<Result> results = new ArrayList<>(pinned == null ? initial : 0);
    final ArrayList<Object[]> rows = new ArrayList<>(pinned == null ? 0 : initial);
    final Set<String> names = new LinkedHashSet<>();
    String[] previous = null;
    long budget = 0;
    boolean done = false;
    int count = 0;
    while (count < cap && budget < FRAME_BYTES
        && (long) count * (pinned != null ? Math.max(1, pinned.length) : names.size()) * 9L < FRAME_BYTES) {
      if (!rs.hasNext()) {
        done = true;
        break;
      }
      final Result row = rs.next();
      count++;
      if (pinned != null) {
        // Keep only the selected values. An omitted property can be much larger than the entire frame.
        final Object[] vals = new Object[pinned.length];
        long bytes = 0;
        boolean scalar = true;
        for (int c = 0; c < pinned.length; c++) {
          vals[c] = row.getProperty(pinned[c]);
          bytes += estimate(vals[c]);
          scalar &= canBudgetAlone(vals[c]);
        }
        budget += scalar ? bytes : Math.max(bytes, estimateRow(row, row.getPropertyNames()));
        rows.add(vals);
      } else {
        results.add(row);
        // rows of one type almost always list the same names in the same order: a row is compared with the one before it name by name
        // and only a row that differs is hashed into the set
        final Set<String> rowNames = row.getPropertyNames();
        budget += estimateRow(row, rowNames);
        if (previous != null && rowNames.size() == previous.length) {
          int i = 0;
          for (final String name : rowNames)
            if (!name.equals(previous[i++])) {
              i = -1;
              break;
            }
          if (i >= 0)
            continue;
        }
        names.addAll(rowNames);
        previous = rowNames.toArray(new String[0]);
      }
    }
    if (!done)
      done = !rs.hasNext();

    final String[] columns = pinned != null ? pinned : names.toArray(new String[0]);
    final int n = columns.length;
    rows.ensureCapacity(count);
    for (final Result row : results) {
      final Object[] vals = new Object[n];
      for (int c = 0; c < n; c++)
        vals[c] = row.getProperty(columns[c]);
      rows.add(vals);
    }

    final StringBuilder hdr = new StringBuilder("{\"count\":").append(count).append(",\"done\":").append(done).append(",\"cols\":[");
    final ByteArrayOutputStream body = new ByteArrayOutputStream(Math.max(count * n * 8, 16));

    for (int c = 0; c < n; c++) {
      final byte[] nulls = new byte[(count + 7) / 8];
      String type = null;
      boolean sawInt = false, sawFloating = false, bigInt = false;
      for (int r = 0; r < count; r++) {
        final Object v = rows.get(r)[c];
        if (v == null)
          continue;
        final String t;
        if (v instanceof Long || v instanceof Integer || v instanceof Short || v instanceof Byte) {
          t = "i8";
          sawInt = true;
          final long l = ((Number) v).longValue();
          if (l > TWO53 || l < -TWO53)
            bigInt = true;
        } else if (v instanceof Double || v instanceof Float) {
          t = "f8";
          sawFloating = true;
        } else if (v instanceof Boolean)
          t = "b1";
        else if (v instanceof Date || v instanceof Calendar || v instanceof LocalDateTime || v instanceof LocalDate
            || v instanceof Instant || v instanceof ZonedDateTime || v instanceof OffsetDateTime) {
          if (!micros)
            t = "dt";
          else if (v instanceof LocalDateTime ldt ? yearFits(ldt) : v instanceof Date || v instanceof Calendar)
            t = "dtu";
          else
            t = "json";
        } else if (v instanceof String || v instanceof Character)
          t = "str";
        else if (v instanceof BigDecimal)
          t = "dec";
        else if (v instanceof float[])
          t = "f4v";
        else if (v instanceof double[])
          t = "f8v";
        else if (v instanceof RID rid)
          // Above the low 23 bits a bucket can carry a database link. Let the engine spell those RIDs:
          // the binary reader would print the packed bucket, and older engines have no link field.
          t = rid.getBucketId() >= 0 && rid.getBucketId() < (1 << 23) && rid.getPosition() >= 0 ? "rid" : "json";
        else if (v instanceof List<?> list)
          t = listKind(list);
        else
          t = "json";
        if (type == null)
          type = t;
        else if (!type.equals(t)) {
          final String merged = mergeListKinds(type, t);
          if (merged != null)
            type = merged;
          else if ((type.equals("i8") && t.equals("f8")) || (type.equals("f8") && t.equals("i8")))
            type = "f8";
          else {
            type = "json";
            break;
          }
        }
      }
      if (type == null)
        type = "str"; // an all-null column
      if (type.equals("l0"))
        type = "json"; // lists with no element that is not null say nothing about the element type: Arrow types them list<null>
      // an integer beyond 2**53 next to a floating value has no exact double: the values stay what they are, in a json column
      if (type.equals("f8") && sawInt && sawFloating && bigInt)
        type = "json";

      int vdim = -1;
      if (type.equals("f4v") || type.equals("f8v")) {
        for (int r = 0; r < count && vdim != -2; r++) {
          final Object v = rows.get(r)[c];
          if (v == null)
            continue;
          final int len = type.equals("f4v") ? ((float[]) v).length : ((double[]) v).length;
          if (vdim == -1)
            vdim = len;
          else if (vdim != len)
            vdim = -2;
        }
        if (vdim < 0 && vdim != -1)
          type = "json"; // ragged
        else if (vdim == -1)
          vdim = 0;
      }

      long listTotal = 0;
      if (type.equals("li8") || type.equals("lf8")) {
        listTotal = listElements(rows, c, count);
        if (listTotal < 0)
          type = "json";
      }

      final byte[] colBuf;
      if (type.equals("i8") || type.equals("dt") || type.equals("dtu")) {
        final ByteBuffer bb = ByteBuffer.allocate(count * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            bb.putLong(0);
          } else if (type.equals("dt"))
            bb.putLong(toEpochMillis(v));
          else if (type.equals("dtu"))
            bb.putLong(toEpochMicros(v));
          else
            bb.putLong(((Number) v).longValue());
        }
        colBuf = bb.array();
      } else if (type.equals("f8")) {
        final ByteBuffer bb = ByteBuffer.allocate(count * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            bb.putDouble(Double.NaN);
          } else
            bb.putDouble(((Number) v).doubleValue());
        }
        colBuf = bb.array();
      } else if (type.equals("b1")) {
        final ByteBuffer bb = ByteBuffer.allocate(count);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            bb.put((byte) 0);
          } else
            bb.put((byte) (((Boolean) v) ? 1 : 0));
        }
        colBuf = bb.array();
      } else if (type.equals("f4v")) {
        final ByteBuffer bb = ByteBuffer.allocate(count * vdim * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            for (int k = 0; k < vdim; k++)
              bb.putFloat(Float.NaN);
          } else
            for (final float x : (float[]) v)
              bb.putFloat(x);
        }
        colBuf = bb.array();
      } else if (type.equals("f8v")) {
        final ByteBuffer bb = ByteBuffer.allocate(count * vdim * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            for (int k = 0; k < vdim; k++)
              bb.putDouble(Double.NaN);
          } else
            for (final double x : (double[]) v)
              bb.putDouble(x);
        }
        colBuf = bb.array();
      } else if (type.equals("rid")) {
        // bucket and position as two int64 per row; a null row is 0, 0
        final ByteBuffer bb = ByteBuffer.allocate(count * 16).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null) {
            nulls[r >> 3] |= (1 << (r & 7));
            bb.putLong(0);
            bb.putLong(0);
          } else {
            bb.putLong(((RID) v).getBucketId());
            bb.putLong(((RID) v).getPosition());
          }
        }
        colBuf = bb.array();
      } else if (type.equals("li8") || type.equals("lf8")) {
        // int32 offsets (count + 1), a bitmap of the null elements (bit j of byte j/8 set for a null element, one bit per element of
        // the flat array), then the elements of every list one after the other, int64 or float64 LE. A null row is an empty list.
        final boolean ints = type.equals("li8");
        final ByteBuffer offs = ByteBuffer.allocate((count + 1) * 4).order(ByteOrder.LITTLE_ENDIAN);
        final ByteBuffer vals = ByteBuffer.allocate((int) listTotal * 8).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] elemNulls = new byte[(int) ((listTotal + 7) / 8)];
        int pos = 0;
        offs.putInt(0);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null)
            nulls[r >> 3] |= (1 << (r & 7));
          else
            for (final Object e : (List<?>) v) {
              if (e == null) {
                elemNulls[pos >> 3] |= (1 << (pos & 7));
                if (ints)
                  vals.putLong(0);
                else
                  vals.putDouble(Double.NaN);
              } else if (ints)
                vals.putLong(((Number) e).longValue());
              else
                vals.putDouble(((Number) e).doubleValue());
              pos++;
            }
          offs.putInt(pos);
        }
        final ByteBuffer bb = ByteBuffer.allocate(offs.capacity() + elemNulls.length + vals.capacity());
        bb.put(offs.array());
        bb.put(elemNulls);
        bb.put(vals.array());
        colBuf = bb.array();
      } else if (type.equals("json")) {
        final StringBuilder arr = new StringBuilder();
        arr.append('[');
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (r > 0)
            arr.append(',');
          if (v == null)
            nulls[r >> 3] |= (1 << (r & 7));
          NativeCodec.append(arr, v);
        }
        arr.append(']');
        colBuf = arr.toString().getBytes(StandardCharsets.UTF_8);
      } else { // str and dec: int32 offsets (count + 1) then the UTF-8 bytes
        final ByteArrayOutputStream chars = new ByteArrayOutputStream(Math.max(count * 16, 16));
        final ByteBuffer offs = ByteBuffer.allocate((count + 1) * 4).order(ByteOrder.LITTLE_ENDIAN);
        int pos = 0;
        offs.putInt(0);
        for (int r = 0; r < count; r++) {
          final Object v = rows.get(r)[c];
          if (v == null)
            nulls[r >> 3] |= (1 << (r & 7));
          else {
            final String text = v instanceof BigDecimal d ? d.toPlainString() : v.toString();
            final byte[] b = text.getBytes(StandardCharsets.UTF_8);
            chars.write(b, 0, b.length);
            pos += b.length;
          }
          offs.putInt(pos);
        }
        final byte[] charBytes = chars.toByteArray();
        final ByteBuffer bb = ByteBuffer.allocate(offs.capacity() + charBytes.length);
        bb.put(offs.array());
        bb.put(charBytes);
        colBuf = bb.array();
      }

      if (c > 0)
        hdr.append(',');
      hdr.append("{\"name\":");
      NativeCodec.quote(hdr, columns[c]);
      hdr.append(",\"type\":\"").append(type).append("\",\"nulls\":").append(nulls.length).append(",\"bytes\":").append(colBuf.length);
      if (vdim > 0 && (type.equals("f4v") || type.equals("f8v")))
        hdr.append(",\"dim\":").append(vdim);
      hdr.append('}');
      body.write(nulls, 0, nulls.length);
      body.write(colBuf, 0, colBuf.length);
    }
    hdr.append(']');
    if (done)
      appendFacets(hdr, rs);
    hdr.append('}');

    final byte[] headerBytes = hdr.toString().getBytes(StandardCharsets.UTF_8);
    final byte[] bodyBytes = body.toByteArray();
    final ByteBuffer out = ByteBuffer.allocate(4 + headerBytes.length + bodyBytes.length).order(ByteOrder.LITTLE_ENDIAN);
    out.putInt(headerBytes.length);
    out.put(headerBytes);
    out.put(bodyBytes);
    return new Frame(out.array(), done);
  }
}
