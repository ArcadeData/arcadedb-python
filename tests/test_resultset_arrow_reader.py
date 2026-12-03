"""Tests for ResultSet.to_arrow_reader() and the Arrow C Stream interface (#322), on both builds.

A reader is a stream: it needs its schema before its first batch, so the schema is the first batch's (a table sees every batch first).
The tests below pin the batches, the values against ``to_arrow()``, the Arrow C Stream consumers, the schema rules for a column that
varies, and that the result is closed when the reader ends or is closed.
"""

import pytest

import arcadedb
from arcadedb.exceptions import ArcadeDBError

pa = pytest.importorskip("pyarrow")

ROWS = 5_000


@pytest.fixture
def db(temp_db_path):
    with arcadedb.create_database(temp_db_path) as database:
        database.command("sql", "CREATE DOCUMENT TYPE Rec")
        with database.transaction():
            for i in range(ROWS):
                database.command(
                    "sql",
                    "INSERT INTO Rec SET id = :i, name = :name, x = :x, ok = :ok",
                    {"i": i, "name": f"n{i}", "x": i / 2, "ok": i % 2 == 0},
                )
        yield database


QUERY = "SELECT id, name, x, ok FROM Rec ORDER BY id"


def test_the_batches_are_bounded_and_equal_to_to_arrow(db):
    expected = db.query("sql", QUERY).to_arrow()
    reader = db.query("sql", QUERY).to_arrow_reader(batch_size=700)
    assert isinstance(reader, pa.RecordBatchReader)
    batches = list(reader)
    assert len(batches) > 1
    assert max(b.num_rows for b in batches) <= 700
    assert sum(b.num_rows for b in batches) == ROWS
    assert pa.Table.from_batches(batches).equals(expected)


def test_the_reader_reads_the_cursor_only_when_a_batch_is_asked_for(db):
    result = db.query("sql", QUERY)
    reader = result.to_arrow_reader(batch_size=100)
    first = reader.read_next_batch()
    assert first.num_rows > 0
    assert not result._closed  # rows are still in the cursor
    reader.read_all()
    assert result._closed


def test_closing_the_reader_closes_the_result(db):
    result = db.query("sql", QUERY)
    reader = result.to_arrow_reader(batch_size=100)
    reader.read_next_batch()
    reader.close()
    # the generator finishes on close; a result that was read to the middle is closed
    del reader
    import gc

    gc.collect()
    assert result._closed


def test_columns_are_passed_on(db):
    reader = db.query("sql", QUERY).to_arrow_reader(columns=["id", "name"])
    table = reader.read_all()
    assert table.column_names == ["id", "name"]
    assert table.num_rows == ROWS


def test_an_empty_result_is_a_reader_with_no_batch(db):
    reader = db.query("sql", "SELECT FROM Rec WHERE id < 0").to_arrow_reader(
        columns=["id"]
    )
    assert reader.schema.names == ["id"]
    assert list(reader) == []


def test_pyarrow_table_reads_the_result_through_the_c_stream(db):
    expected = db.query("sql", QUERY).to_arrow()
    result = db.query("sql", QUERY)
    assert hasattr(result, "__arrow_c_stream__")
    assert pa.table(result).equals(expected)
    assert result._closed


def test_polars_reads_the_result_through_the_c_stream(db):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(db.query("sql", QUERY))
    assert frame.shape == (ROWS, 4)
    assert frame["id"].to_list() == list(range(ROWS))


def test_duckdb_reads_the_reader_and_a_result_is_one_shot(db):
    """DuckDB calls ``__arrow_c_stream__`` of an object more than once, which a cursor cannot serve twice: give DuckDB the reader."""
    duckdb = pytest.importorskip("duckdb")
    # DuckDB finds the variable by its name in the SQL text
    reader = db.query("sql", QUERY).to_arrow_reader(batch_size=700)  # noqa: F841
    rel = duckdb.sql("SELECT count(*), sum(id) FROM reader")
    assert rel.fetchall() == [(ROWS, sum(range(ROWS)))]


def test_a_second_read_of_a_result_has_no_rows(db):
    result = db.query("sql", QUERY)
    assert pa.table(result).num_rows == ROWS
    assert pa.table(result).num_rows == 0


def test_a_column_that_first_appears_in_a_later_batch_is_refused(temp_db_path):
    with arcadedb.create_database(temp_db_path) as db:
        db.command("sql", "CREATE DOCUMENT TYPE V")
        with db.transaction():
            for i in range(300):
                db.command("sql", "INSERT INTO V SET id = :i", {"i": i})
            db.command("sql", "INSERT INTO V SET id = 300, late = 'x'")
        query = "SELECT FROM V ORDER BY id"
        # a table sees every batch, so it has the column
        assert "late" in db.query("sql", query).to_arrow(batch_size=100).column_names
        reader = db.query("sql", query).to_arrow_reader(batch_size=100)
        with pytest.raises(ArcadeDBError, match="late"):
            reader.read_all()


def test_a_column_that_is_missing_from_a_later_batch_gets_nulls(temp_db_path):
    with arcadedb.create_database(temp_db_path) as db:
        db.command("sql", "CREATE DOCUMENT TYPE V")
        with db.transaction():
            for i in range(300):
                db.command("sql", "INSERT INTO V SET id = :i, tag = 'x'", {"i": i})
            for i in range(300, 600):
                db.command("sql", "INSERT INTO V SET id = :i", {"i": i})
        table = (
            db.query("sql", "SELECT FROM V ORDER BY id")
            .to_arrow_reader(batch_size=100)
            .read_all()
        )
        assert table.num_rows == 600
        assert table.column("tag").null_count == 300


def test_a_result_with_rows_and_no_property_keeps_its_rows(temp_db_path):
    with arcadedb.create_database(temp_db_path) as db:
        db.command("sql", "CREATE DOCUMENT TYPE E")
        with db.transaction():
            for _ in range(3):
                db.command("sql", "INSERT INTO E CONTENT {}")
        table = db.query("sql", "SELECT FROM E").to_arrow_reader().read_all()
        assert table.num_rows == 3
        assert table.num_columns == 0


def test_a_query_that_fails_in_the_middle_of_the_frames_raises_and_closes_the_result(
    temp_db_path,
):
    """The batches before the failing frame are delivered, then the engine's error comes out of the reader, and the result is closed
    (the missing test of #331 for a failure in the middle of a frame stream)."""
    with arcadedb.create_database(temp_db_path) as db:
        db.command("sql", "CREATE DOCUMENT TYPE R")
        with db.transaction():
            for i in range(6000):
                text = "bad" if i == 4000 else str(i)
                db.command(
                    "sql", "INSERT INTO R SET id = :i, s = :s", {"i": i, "s": text}
                )
        result = db.query("sql", "SELECT id, s.asLong() AS v FROM R")
        reader = result.to_arrow_reader(batch_size=500)
        delivered = 0
        with pytest.raises(ArcadeDBError, match="NumberFormatException"):
            for batch in reader:
                delivered += batch.num_rows
        assert 0 < delivered <= 4000
        assert result._closed
