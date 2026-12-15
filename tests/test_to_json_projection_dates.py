"""#453: ``Result.to_json()`` writes a DATE and a DATETIME of a projection row as it writes them in a record row.

Runs on both wheels. A record row has epoch days for a DATE and epoch milliseconds for a DATETIME; a projection row
(``SELECT n, day, ts FROM T``) used to write epoch milliseconds and text without the milliseconds on the JVM wheel.
"""

import json
from datetime import date, datetime

import arcadedb

DAYS = 20455  # 2026-01-02 as days since the epoch
MS = 1767323045678  # 2026-01-02T03:04:05.678Z as epoch milliseconds


def _db(tmp_path, rows):
    db = arcadedb.create_database(str(tmp_path / "db"))
    db.command("sql", "CREATE VERTEX TYPE T")
    for name, kind in [
        ("n", "LONG"),
        ("day", "DATE"),
        ("ts", "DATETIME"),
        ("sec", "DATETIME_SECOND"),
    ]:
        db.command("sql", f"CREATE PROPERTY T.{name} {kind}")
    db.insert_many("T", rows)
    return db


def _json(db, sql):
    return json.loads(db.query("sql", sql).first().to_json())


def test_projection_row_writes_date_and_datetime_as_the_record_row_does(tmp_path):
    row = {
        "n": 0,
        "day": date(2026, 1, 2),
        "ts": datetime(2026, 1, 2, 3, 4, 5, 678000),
        "sec": datetime(2026, 1, 2, 3, 4, 5),
    }
    with _db(tmp_path, [row]) as db:
        record = _json(db, "SELECT FROM T")
        projection = _json(db, "SELECT n, day, ts FROM T")
        star = _json(db, "SELECT *, 1 AS one FROM T")
        assert (record["day"], record["ts"]) == (DAYS, MS)
        assert (projection["day"], projection["ts"]) == (DAYS, MS)
        assert (star["day"], star["ts"]) == (DAYS, MS)
        assert projection["n"] == 0
        columns = "n, day, ts, sec"
        assert _json(db, f"SELECT {columns} FROM T")["sec"] == record["sec"]
        assert star["sec"] == record["sec"]


def test_projection_row_writes_a_date_before_the_epoch_as_negative_days(tmp_path):
    row = {
        "n": 0,
        "day": date(1969, 12, 31),
        "ts": datetime(1969, 12, 31, 23, 59, 59, 999000),
    }
    with _db(tmp_path, [row]) as db:
        record = _json(db, "SELECT FROM T")
        projection = _json(db, "SELECT day, ts FROM T")
        assert (record["day"], record["ts"]) == (-1, -1)
        assert (projection["day"], projection["ts"]) == (-1, -1)
