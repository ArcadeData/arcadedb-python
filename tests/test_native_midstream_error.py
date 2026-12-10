"""A native query that fails after its first reply (#381, the test #331 left out).

The first reply holds ``_FIRST_BATCH`` rows. Here the engine raises on row ``FAIL_AT``, well past them, so the error arrives while the
cursor is read in later replies (row by row) or in column frames (``to_columns``). The error is an ``ArcadeDBError`` that names the
engine's cause, the rows before it are delivered, ``first()`` is not touched by it (it needs only the first row), and the database
answers the next query. conftest.py collects this file on the native backend only: it relies on the size of the first reply.
"""

import pytest

from arcadedb import ArcadeDBError
from arcadedb._native import database

ROWS = 100
FAIL_AT = 40  # the row with this id divides by zero; more than the first reply, fewer than the rows of the type
SELECT = "SELECT id, 1 / (id - 40) AS q FROM T"  # 40 is FAIL_AT, written out so the query is a constant


@pytest.fixture
def db(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE T")
    temp_db.insert_many("T", [{"id": i} for i in range(ROWS)])
    return temp_db


def _still_usable(db):
    assert db.query("sql", "SELECT count(*) AS c FROM T").first().to_dict() == {
        "c": ROWS
    }


def test_the_failing_row_is_past_the_first_reply():
    assert FAIL_AT > database._FIRST_BATCH


def test_iterating_raises_after_the_rows_before_the_failing_row(db):
    rs = db.query("sql", SELECT)
    got = []
    with pytest.raises(ArcadeDBError, match="by zero"):
        for row in rs:
            got.append(row.to_dict()["id"])
    # the rows of the first reply were delivered, and no row came from the failing one or after it
    assert got[: database._FIRST_BATCH] == list(range(database._FIRST_BATCH))
    assert FAIL_AT not in got and len(got) <= FAIL_AT
    assert list(rs) == []  # the failed cursor is closed, not left half open
    _still_usable(db)


def test_first_reads_the_first_row_and_is_not_touched_by_the_later_failure(db):
    assert db.query("sql", SELECT).first().to_dict()["id"] == 0
    _still_usable(db)


@pytest.mark.parametrize("read", ["to_list", "to_json_list", "to_columns"])
def test_reading_the_whole_result_raises(db, read):
    if read == "to_columns":
        pytest.importorskip(
            "numpy"
        )  # without numpy to_columns returns None and reads nothing
    with pytest.raises(ArcadeDBError, match="by zero"):
        getattr(db.query("sql", SELECT), read)()
    _still_usable(db)


# (read, batch_size); to_dataframe takes no batch_size
FRAME_READS = [
    ("to_columns", None),
    ("to_columns", 8),
    ("to_arrow", None),
    ("to_arrow", 8),
    ("to_dataframe", None),
    ("to_arrow_reader", None),
    ("to_arrow_reader", 8),
]


@pytest.mark.parametrize(
    "read, batch_size", FRAME_READS, ids=[f"{r}-{b}" for r, b in FRAME_READS]
)
def test_a_column_frame_stream_raises_the_engines_error_and_returns_no_rows(
    db, read, batch_size
):
    """The error is in the first frame after the head rows (no ``batch_size``) or in a later one (8 rows a frame, so the
    failing row 40 is in the fifth): a partial table is never returned, and the result set and the database stay usable.
    """
    for module in ("numpy", "pyarrow", "pandas"):
        pytest.importorskip(module)
    rs = db.query("sql", SELECT)
    kwargs = {} if batch_size is None else {"batch_size": batch_size}
    got = []
    with pytest.raises(ArcadeDBError, match="by zero"):
        out = getattr(rs, read)(**kwargs)
        if (
            read == "to_arrow_reader"
        ):  # lazy: the error comes with the batch that holds the failing row
            for batch in out:
                got.append(batch.num_rows)
    assert (
        sum(got) <= FAIL_AT
    )  # the reader may hand over the rows before the failing one (ids 0-39), never the failing row
    assert list(rs) == []  # the failed cursor is closed, not left half open
    _still_usable(db)
