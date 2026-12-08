"""``Result.to_json()`` is the engine's JSON on both wheels, byte for byte (ArcadeData/arcadedb-python#592, #593).

The JVM wheel returns the text of the engine's own writer (``Result.toJSON()``) and the repository keeps no JSON writer of its own
(``test_temporal_writers_agree.py``), so the JVM text is the reference: the native wheel writes the same text. The expected texts below are
asserted on each wheel with no branch on ``arcadedb.__backend__``, so a difference between the wheels fails on the wheel that moved.

* An infinity or a NaN is ``null`` in a projection row and inside a list or a map, and a property of a record row that holds one is left
  out (#592). ``to_list()`` and ``to_json_list()`` keep the float value.
* A ``float[]`` property (``ARRAY_OF_FLOATS``) is written as the shortest text of each float32, in Java's form: ``0.1``, ``5.885273E-4``,
  ``1.0E7`` (#593). ``to_list()`` and ``to_json_list()`` keep the exact value that the float32 widens to.
"""

import json
import math

import numpy as np
import pytest

INF = float("inf")
NAN = float("nan")

VECTOR = [
    0.1,
    0.2,
    0.3,
    5.885273e-4,
    1e-5,
    1e7,
    1.2345678e10,
    1e-10,
    3.4028235e38,
    0.0,
    -0.0,
    1.0,
    100.0,
    12345678.0,
    -2.5,
    0.001,
]
VECTOR_TEXT = "[0.1,0.2,0.3,5.885273E-4,1.0E-5,1.0E7,1.2345678E10,1.0E-10,3.4028235E38,0.0,-0.0,1.0,100.0,1.2345678E7,-2.5,0.001]"


@pytest.fixture
def db(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE T")
    temp_db.command("sql", "CREATE PROPERTY T.x DOUBLE")
    temp_db.command("sql", "CREATE PROPERTY T.v ARRAY_OF_FLOATS")
    temp_db.command("sql", "CREATE PROPERTY T.f FLOAT")
    with temp_db.transaction():
        temp_db.command("sql", "INSERT INTO T SET n = 0, x = ?", INF)
        temp_db.command("sql", "INSERT INTO T SET n = 1, x = ?", -INF)
        temp_db.command("sql", "INSERT INTO T SET n = 2, x = ?", NAN)
        temp_db.command(
            "sql",
            "INSERT INTO T SET n = 3, x = ?, l = ?, m = ?",
            1.5,
            [INF, 1.5, NAN],
            {"a": -INF, "b": 2.0},
        )
        temp_db.command(
            "sql", "INSERT INTO T SET n = 4, v = ?", np.array(VECTOR, dtype=np.float32)
        )
        temp_db.command("sql", "INSERT INTO T SET n = 6, f = ?", 0.1)
    return temp_db


def _texts(db, sql):
    return [r.to_json() for r in db.query("sql", sql)]


def test_a_non_finite_double_is_null_in_a_projection_row(db):
    assert _texts(db, "SELECT x FROM T WHERE n < 4 ORDER BY n") == [
        '{"x":null}',
        '{"x":null}',
        '{"x":null}',
        '{"x":1.5}',
    ]


def test_a_non_finite_double_is_left_out_of_a_record_row(db):
    rows = _texts(db, "SELECT n, x FROM T WHERE n < 3 ORDER BY n")
    assert rows == ['{"n":0,"x":null}', '{"n":1,"x":null}', '{"n":2,"x":null}']
    records = _texts(db, "SELECT FROM T WHERE n < 3 ORDER BY n")
    for n, text in enumerate(records):
        parsed = json.loads(text)
        assert "x" not in parsed
        assert parsed["n"] == n and parsed["@type"] == "T" and parsed["@cat"] == "d"
        assert "Infinity" not in text and "NaN" not in text


def test_a_non_finite_double_in_a_list_or_a_map_is_null(db):
    assert _texts(db, "SELECT l, m FROM T WHERE n = 3") == [
        '{"l":[null,1.5,null],"m":{"a":null,"b":2.0}}'
    ]
    record = json.loads(_texts(db, "SELECT FROM T WHERE n = 3")[0])
    assert record["l"] == [None, 1.5, None] and record["m"] == {"a": None, "b": 2.0}


def test_the_text_is_valid_json_and_the_other_reads_keep_the_float(db):
    for text in _texts(db, "SELECT x FROM T WHERE n < 3") + _texts(db, "SELECT FROM T"):
        json.loads(text, parse_constant=_refuse)
    values = [
        r["x"]
        for r in db.query("sql", "SELECT x FROM T WHERE n < 3 ORDER BY n").to_list()
    ]
    assert values[0] == INF and values[1] == -INF and math.isnan(values[2])
    values = [
        r["x"]
        for r in db.query(
            "sql", "SELECT x FROM T WHERE n < 3 ORDER BY n"
        ).to_json_list()
    ]
    assert values[0] == INF and values[1] == -INF and math.isnan(values[2])


def _refuse(constant):
    raise AssertionError(f"{constant} is not JSON")


def test_a_float32_vector_is_the_shortest_float32_text(db):
    assert _texts(db, "SELECT v FROM T WHERE n = 4") == ['{"v":' + VECTOR_TEXT + "}"]
    record = _texts(db, "SELECT FROM T WHERE n = 4")[0]
    assert record.startswith('{"n":4,"v":' + VECTOR_TEXT + ',"@cat":"d"')


def test_a_float32_vector_keeps_its_exact_value_in_the_other_reads(db):
    expected = [float(np.float32(v)) for v in VECTOR]
    row = next(iter(db.query("sql", "SELECT v FROM T WHERE n = 4")))
    assert list(row.to_dict()["v"]) == expected
    assert (
        list(db.query("sql", "SELECT v FROM T WHERE n = 4").to_json_list()[0]["v"])
        == expected
    )
    # the text reads back as the same float32
    parsed = json.loads(row.to_json())["v"]
    assert [float(np.float32(v)) for v in parsed] == expected


def test_a_float32_vector_of_768_values_reads_back_as_the_same_float32(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE W")
    temp_db.command("sql", "CREATE PROPERTY W.v ARRAY_OF_FLOATS")
    vector = np.random.default_rng(768).random(768).astype(np.float32)
    with temp_db.transaction():
        temp_db.command("sql", "INSERT INTO W SET n = ?, v = ?", 0, vector)
    text = next(iter(temp_db.query("sql", "SELECT v FROM W"))).to_json()
    parsed = json.loads(text)["v"]
    assert np.array_equal(np.array(parsed, dtype=np.float32), vector)
    # the shortest text: no element is longer than 9 significant digits, and none is the widened double (0.10000000149011612)
    assert all(
        len(repr(v).replace("-", "").replace(".", "").lstrip("0")) <= 10 for v in parsed
    )


def test_a_double_is_written_in_javas_form_with_an_exponent_outside_1e_3_to_1e7(db):
    """Java's ``Double.toString``: ``1.0E-5``, not Python's ``1e-05``; plain decimal from 1e-3 up to (not including) 1e7 (#600)."""
    with db.transaction():
        db.command(
            "sql",
            "INSERT INTO T SET n = 5, a = ?, b = ?, c = ?, d = ?, e = ?, l = ?, m = ?",
            1e-5,
            1e7,
            0.0001,
            9999999.0,
            -2.5e-4,
            [1e-5, 1.5],
            {"k": 1e22},
        )
    assert _texts(db, "SELECT a, b, c, d, e FROM T WHERE n = 5") == [
        '{"a":1.0E-5,"b":1.0E7,"c":1.0E-4,"d":9999999.0,"e":-2.5E-4}'
    ]
    assert _texts(db, "SELECT l, m FROM T WHERE n = 5") == [
        '{"l":[1.0E-5,1.5],"m":{"k":1.0E22}}'
    ]


def test_a_float_property_is_written_as_float32_text(db):
    """A ``FLOAT`` property: ``0.1``, not the widened double ``0.10000000149011612`` (#600). ``to_list()`` keeps the widened value."""
    assert _texts(db, "SELECT f FROM T WHERE n = 6") == ['{"f":0.1}']
    record = _texts(db, "SELECT FROM T WHERE n = 6")[0]
    assert record.startswith('{"n":6,"f":0.1,"@cat":"d"')
    row = db.query("sql", "SELECT f FROM T WHERE n = 6").to_list()[0]
    assert row["f"] == float(np.float32(0.1))


def test_a_float32_vector_inside_a_list_is_the_shortest_float32_text(db):
    """A ``float[]`` nested in a list: the same text as a top-level one (#600)."""
    assert _texts(db, "SELECT [v] AS l FROM T WHERE n = 4") == [
        '{"l":[' + VECTOR_TEXT + "]}"
    ]
    rows = db.query("sql", "SELECT [v] AS l FROM T WHERE n = 4").to_list()
    assert list(rows[0]["l"][0]) == [float(np.float32(v)) for v in VECTOR]
