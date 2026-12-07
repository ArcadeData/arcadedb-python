"""The JVM wheel builds a string column of insert_arrow and insert_dataframe from Arrow's own buffers.

An Arrow string column is already offsets plus one UTF-8 blob, which is what the bridge's ``StringColumn`` takes. Before, every batch went
through ``to_pylist`` (one Python ``str`` per row) and ``core._string_column`` encoded those again. Now ``dataframe._arrow_string_column``
rebases the offsets (a batch of ``to_batches`` is a slice) and sends the bytes between the first and the last offset. These tests check
that the column is a ``StringColumn`` (it fails on the code before, where the column is a list) and that the stored table is the one the
``to_pylist`` route stores, for slices, nulls, large_string and non-BMP text.
"""

import jpype
import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from arcadedb import dataframe  # noqa: E402

TEXTS = [
    "plain",
    "",
    "emoji \U0001f600 \U0010ffff",
    "embedded\x00nul",
    "中文 한글 é",
    "x" * 3000,
]


def _string_column_class():
    return jpype.JClass("com.arcadedb.python.StringColumn")


def _java_strings(column):
    return [column.get(i) for i in range(column.rows())]


@pytest.mark.parametrize(
    "kind", [pa.string(), pa.large_string()], ids=["string", "large"]
)
def test_a_string_chunk_is_one_string_column_that_reads_back_the_same(temp_db, kind):
    values = [None if i % 4 == 1 else TEXTS[i % len(TEXTS)] for i in range(40)]
    out = dataframe._column_values("label", pa.array(values, type=kind), pa)
    assert isinstance(out, _string_column_class())
    assert _java_strings(out) == values


def test_a_slice_of_a_chunk_is_rebased(temp_db):
    values = [TEXTS[i % len(TEXTS)] + str(i) for i in range(50)]
    chunk = pa.array(values).slice(7, 20)
    assert chunk.offset == 7
    out = dataframe._column_values("label", chunk, pa)
    assert _java_strings(out) == values[7:27]


def test_a_null_row_with_text_or_an_empty_chunk_keeps_the_to_pylist_route(temp_db):
    offsets = pa.array([0, 1, 3, 4], type=pa.int32())
    data = pa.py_buffer(b"abcd")
    validity = pa.py_buffer(bytes([0b101]))  # row 1 is null but holds "bc"
    chunk = pa.Array.from_buffers(
        pa.string(), 3, [validity, offsets.buffers()[1], data]
    )
    assert chunk.to_pylist() == ["a", None, "d"]
    assert dataframe._column_values("label", chunk, pa) == ["a", None, "d"]
    assert dataframe._column_values("label", pa.array([], type=pa.string()), pa) == []


def test_insert_arrow_stores_the_strings_and_makes_no_python_string_per_row(
    temp_db, monkeypatch
):
    from arcadedb import core

    temp_db.command("sql", "CREATE DOCUMENT TYPE S")
    temp_db.command("sql", "CREATE PROPERTY S.id LONG")
    temp_db.command("sql", "CREATE PROPERTY S.label STRING")
    n = 5_000
    label = [
        None if i % 6 == 2 else TEXTS[i % len(TEXTS)] + str(i % 5) for i in range(n)
    ]
    table = pa.table(
        {"id": pa.array(range(n), type=pa.int64()), "label": pa.array(label)}
    )
    monkeypatch.setattr(
        core, "_string_column", lambda values: pytest.fail("a str per row was built")
    )
    # batch_size 1_300 makes every batch after the first a slice of the table
    assert temp_db.insert_arrow("S", table, batch_size=1_300) == n
    rows = temp_db.query("sql", "SELECT FROM S ORDER BY id").to_list()
    assert [(r["id"], r.get("label")) for r in rows] == list(zip(range(n), label))
