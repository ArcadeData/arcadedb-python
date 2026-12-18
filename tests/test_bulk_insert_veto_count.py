"""A bulk insert returns the number of records it stored, not the number of rows it was given (#693).

A ``before_create`` listener that returns False vetoes a record without an error: nothing is written. ``insert_many`` and the other
bulk entries used to return the number of rows they sent, so a caller who compared the return value with its input saw a full load
while records were missing. Every route of every entry is checked here with a listener that vetoes each second row.
"""

import numpy as np
import pytest

import arcadedb
from arcadedb._native import NotOnNativeYet

ROWS = (
    100  # at least core._TYPED_MIN_ROWS, so insert_many sends typed columns when it can
)


def _veto_odd(db, type_name="D"):
    db.command("sql", f"CREATE DOCUMENT TYPE {type_name}")
    db.on("before_create", lambda r: r.get("i") % 2 == 0, type_name)


def _stored(db, type_name="D"):
    query = f"SELECT count(*) AS n FROM {type_name}"  # nosec B608 - test-owned name
    return db.query("sql", query).first().get("n")


def _check_count(db, returned, expected):
    """The return value of a bulk insert is the number of records stored, and that is the expected number.

    The native inserters (BulkOps, ArcadeNative) still return the rows sent. On that build the mismatch is reported as NOTYET, the
    repo's marker for a known native gap that the parity run counts; the case passes once the native image counts stored rows (#693).
    """
    stored = _stored(db)
    assert stored == expected
    if returned != stored and arcadedb.__backend__ == "native":
        raise NotOnNativeYet(
            f"the native bulk inserters return the rows sent ({returned}), not the rows stored ({stored}) (#693)"
        )
    assert returned == stored


def _rows(n=ROWS):
    return [{"i": i, "s": f"x{i}"} for i in range(n)]


def _nan_rows(n=ROWS):
    # a NaN cannot cross as JSON text or as a typed column: the row goes one by one through new_document
    return [{"i": i, "v": float("nan")} for i in range(n)]


def _mixed_rows(n=ROWS):
    # runs of rows the text carries around rows it cannot: some go in bulk, some one by one
    return [{"i": i, "v": float("nan") if i % 10 < 3 else 1.0} for i in range(n)]


ROUTES = {
    "json": lambda: _rows(10),
    "typed_columns": _rows,
    "per_row": _nan_rows,
    "runs": _mixed_rows,
}


@pytest.mark.parametrize("route", ROUTES)
def test_insert_many_returns_the_stored_count(temp_db, route):
    _veto_odd(temp_db)
    rows = ROUTES[route]()
    returned = temp_db.insert_many("D", rows)
    _check_count(temp_db, returned, len(rows) // 2)


@pytest.mark.parametrize("route", ROUTES)
def test_insert_many_inside_the_callers_transaction_returns_the_stored_count(
    temp_db, route
):
    _veto_odd(temp_db)
    rows = ROUTES[route]()
    with temp_db.transaction():
        returned = temp_db.insert_many("D", rows)
    _check_count(temp_db, returned, len(rows) // 2)


@pytest.mark.parametrize("route", ROUTES)
def test_insert_many_commit_every_returns_the_stored_count(temp_db, route):
    _veto_odd(temp_db)
    rows = ROUTES[route]()
    returned = temp_db.insert_many("D", rows, commit_every=7)
    _check_count(temp_db, returned, len(rows) // 2)


@pytest.mark.parametrize("route", ["json", "typed_columns", "per_row", "runs"])
def test_insert_many_parallel_returns_the_stored_count(temp_db, route):
    _veto_odd(temp_db)
    rows = ROUTES[route]()
    returned = temp_db.insert_many("D", rows, parallel=True)
    temp_db.async_executor().wait_completion()
    _check_count(temp_db, returned, len(rows) // 2)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_insert_columns_returns_the_stored_count(temp_db, parallel):
    _veto_odd(temp_db)
    columns = {
        "i": np.arange(ROWS, dtype=np.int64),
        "s": [f"x{i}" for i in range(ROWS)],
    }
    returned = temp_db.insert_columns("D", columns, parallel=parallel)
    _check_count(temp_db, returned, ROWS // 2)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_insert_dataframe_returns_the_stored_count(temp_db, parallel):
    import pandas as pd

    _veto_odd(temp_db)
    frame = pd.DataFrame(
        {"i": np.arange(ROWS, dtype=np.int64), "s": [f"x{i}" for i in range(ROWS)]}
    )
    returned = temp_db.insert_dataframe("D", frame, batch_size=30, parallel=parallel)
    _check_count(temp_db, returned, ROWS // 2)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_insert_arrow_returns_the_stored_count(temp_db, parallel):
    import pyarrow as pa

    _veto_odd(temp_db)
    table = pa.table(
        {
            "i": pa.array(range(ROWS), type=pa.int64()),
            "s": [f"x{i}" for i in range(ROWS)],
        }
    )
    returned = temp_db.insert_arrow("D", table, batch_size=30, parallel=parallel)
    _check_count(temp_db, returned, ROWS // 2)


def test_a_load_without_a_veto_still_returns_the_row_count(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE D")
    assert temp_db.insert_many("D", _rows()) == ROWS
    assert temp_db.insert_many("D", _rows(10)) == 10
    assert temp_db.insert_many("D", _nan_rows(5)) == 5
    assert _stored(temp_db) == ROWS + 15
