"""append_samples(primitive=True) checks and converts a column the way the default path does (#693).

The primitive path filled the engine's TimeSeriesBatch with setLong, setDouble and setString whatever the declared type:
a BYTE, SHORT or INTEGER column took a number out of range and wrapped it, a LONG column refused the text "42", and
a text date failed there with "not STRING" (the db time zone is not in play: the default path reads text dates the same way as setValue does).
"""

import json
import os
import subprocess  # nosec B404 - test-controlled child process
import sys

import numpy as np
import pytest


def _create(db, name, ftype):
    db.command(
        "sql",
        f"CREATE TIMESERIES TYPE {name} TIMESTAMP ts TAGS (host STRING) FIELDS (val {ftype}) SHARDS 1",
    )


def _append(db, name, values, primitive):
    ts = np.arange(1000, 1000 + 1000 * len(values), 1000, dtype=np.int64)
    executor = db.async_executor()
    executor.append_samples(name, ts, ["a"] * len(values), values, primitive=primitive)
    executor.wait_completion()


def _stored(db, name):
    query = f"SELECT val FROM {name} ORDER BY ts"  # nosec B608 - test-owned name
    return [r.get("val") for r in db.query("sql", query).to_list()]


@pytest.mark.parametrize("primitive", [False, True], ids=["default", "primitive"])
@pytest.mark.parametrize(
    "ftype,value", [("BYTE", 300), ("SHORT", 70000), ("INTEGER", 2**33)]
)
def test_a_number_out_of_range_is_refused_on_both_paths(
    temp_db, primitive, ftype, value
):
    name = f"Range{ftype}{int(primitive)}"
    _create(temp_db, name, ftype)
    with pytest.raises(Exception, match="(?i)range|Cannot append"):
        _append(temp_db, name, [value], primitive)
    assert _stored(temp_db, name) == []


@pytest.mark.parametrize("primitive", [False, True], ids=["default", "primitive"])
@pytest.mark.parametrize("ftype,value", [("LONG", "42"), ("INTEGER", "7")])
def test_a_number_given_as_text_is_read_on_both_paths(temp_db, primitive, ftype, value):
    name = f"Text{ftype}{int(primitive)}"
    _create(temp_db, name, ftype)
    _append(temp_db, name, [value], primitive)
    assert _stored(temp_db, name) == [int(value)]


@pytest.mark.parametrize("primitive", [False, True], ids=["default", "primitive"])
def test_a_value_in_range_still_crosses(temp_db, primitive):
    for ftype, values, expected in (
        ("BYTE", [1, -128, 127], [1, -128, 127]),
        ("LONG", [1, 2**40], [1, 2**40]),
        ("DOUBLE", [1.5, 2.5], [1.5, 2.5]),
        ("INTEGER", np.array([True, False]), [1, 0]),
        ("SHORT", np.array([True, False]), [1, 0]),
    ):
        name = f"Ok{ftype}{int(primitive)}"
        _create(temp_db, name, ftype)
        _append(temp_db, name, values, primitive)
        assert _stored(temp_db, name) == expected


_ZONE_SCRIPT = """
import json, sys
import numpy as np
import arcadedb

out = {}
with arcadedb.create_database(sys.argv[1]) as db:
    for primitive in (False, True):
        name = "Zone%d" % primitive
        db.command("sql", "CREATE TIMESERIES TYPE " + name + " TIMESTAMP ts TAGS (host STRING) FIELDS (val DATETIME) SHARDS 1")
        ex = db.async_executor()
        ex.append_samples(name, np.array([1000], dtype=np.int64), ["a"], ["2026-01-01 10:00:00"], primitive=primitive)
        ex.wait_completion()
        out[str(primitive)] = db.query("sql", "SELECT val.asLong() AS v FROM " + name).first().get("v")
print(json.dumps(out))
"""


def test_text_dates_read_the_same_on_both_paths_in_a_non_utc_jvm(tmp_path):
    """The batch was built without the database, so a text date was read in the JVM's time zone, not as the default path does."""
    proc = subprocess.run(  # nosec B603 - fixed argv, no shell, test-owned
        [sys.executable, "-c", _ZONE_SCRIPT, str(tmp_path / "db")],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(
            os.environ, TZ="Asia/Tokyo"
        ),  # the JVM build takes -Duser.timezone from here
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["True"] == out["False"]
