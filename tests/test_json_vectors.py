"""``to_json_list()`` and ``iter_json_batches()`` return the same float values for a ``float[]`` column on both builds (#712).

The JVM build used to write every element of a vector as JSON text (``Double.toString``) and parse it again in Python,
which was about six times slower than the native build. A vector of 8 elements or more now crosses as float32 bytes
(``RowBatcher.nextJsonBatchVectors``). The expected values below come from NumPy, never from a wheel: the float32 that
the engine stores, widened to a Python float (the double that ``to_list()`` returns). Shared by both builds.
"""

import math
import struct

import numpy as np
import pytest

import arcadedb

SPECIAL = [
    0.1,
    -0.0,
    0.0,
    1.0e-45,  # the smallest float32 subnormal
    1.17549435e-38,  # the smallest normal
    3.4028234663852886e38,  # the largest finite float32
    -3.4028234663852886e38,
    1.0 / 3.0,
    16777217.0,  # 2**24 + 1, not a float32
    math.nan,
    math.inf,
    -math.inf,
]


def _expected(values):
    """The Python floats a float32 column holds for ``values``."""
    return np.asarray(values, dtype=np.float32).astype(np.float64).tolist()


def _same(actual, expected):
    assert isinstance(actual, list)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert isinstance(a, float)
        if math.isnan(e):
            assert math.isnan(a)
        else:
            # equal and the same sign of zero
            assert a == e and struct.pack("<d", a) == struct.pack("<d", e)


@pytest.fixture
def db(temp_db_path):
    with arcadedb.create_database(temp_db_path) as database:
        database.command("sql", "CREATE DOCUMENT TYPE Vec")
        database.command("sql", "CREATE PROPERTY Vec.k INTEGER")
        database.command("sql", "CREATE PROPERTY Vec.v ARRAY_OF_FLOATS")
        yield database


def _put(db, rows):
    with db.transaction():
        for k, v in rows:
            db.command("sql", "INSERT INTO Vec SET k = :k, v = :v", {"k": k, "v": v})


def _cases():
    rng = np.random.default_rng(7)
    random = lambda n: rng.uniform(-1, 1, n).astype(np.float32).tolist()  # noqa: E731
    return {
        "dim1": random(1),
        "dim7": random(7),  # below the binary threshold on the JVM build
        "dim8": random(8),  # at it
        "dim9": random(9),
        "dim128": random(128),
        "special_dim12": SPECIAL,
        "special_dim3": SPECIAL[:3],
        "empty": [],
    }


@pytest.mark.parametrize("batch_size", [10_000, 1, 2, 3])
def test_vectors_match_the_float32_values(db, batch_size):
    cases = _cases()
    _put(db, list(enumerate(cases.values())))
    rows = db.query("sql", "SELECT k, v FROM Vec ORDER BY k").to_json_list(
        batch_size=batch_size
    )
    assert [r["k"] for r in rows] == list(range(len(cases)))
    for row, values in zip(rows, cases.values()):
        _same(row["v"], _expected(values))


def test_iter_json_batches_matches_to_list(db):
    cases = _cases()
    _put(db, list(enumerate(cases.values())))
    control = db.query("sql", "SELECT k, v FROM Vec ORDER BY k").to_list()
    seen = []
    for batch in db.query("sql", "SELECT k, v FROM Vec ORDER BY k").iter_json_batches(
        batch_size=3
    ):
        seen.extend(batch)
    assert len(seen) == len(control)
    for row, ctl in zip(seen, control):
        assert list(row) == list(ctl)  # the same keys in the same order
        _same(row["v"], [float(x) for x in ctl["v"]])


def test_null_vector_and_key_order(db):
    _put(db, [(0, _cases()["dim128"])])
    with db.transaction():
        db.command("sql", "INSERT INTO Vec SET k = 1")  # no v at all
    with db.transaction():
        db.command("sql", "INSERT INTO Vec SET k = 2, v = null")
    rows = db.query("sql", "SELECT v, k FROM Vec ORDER BY k").to_json_list(batch_size=2)
    assert list(rows[0]) == ["v", "k"]
    assert len(rows[0]["v"]) == 128
    assert rows[1].get("v") is None
    assert rows[2].get("v") is None


def test_vector_next_to_other_columns_and_a_nested_vector(db):
    db.command("sql", "CREATE DOCUMENT TYPE Mixed")
    big = _cases()["dim128"]
    with db.transaction():
        db.command(
            "sql",
            "INSERT INTO Mixed SET a = :a, m = :m, l = :l, s = :s",
            {"a": big, "m": {"x": big}, "l": [big, 1], "s": "text"},
        )
    (row,) = db.query("sql", "SELECT a, m, l, s FROM Mixed").to_json_list()
    assert list(row) == ["a", "m", "l", "s"]
    assert row["s"] == "text"
    # plain lists of numbers: the same values to_list() returns
    control = db.query("sql", "SELECT a, m, l, s FROM Mixed").to_list()[0]
    assert [float(x) for x in row["a"]] == [float(x) for x in control["a"]]
    assert row["m"]["x"] == [float(x) for x in control["m"]["x"]]
    assert row["l"][0] == [float(x) for x in control["l"][0]]
