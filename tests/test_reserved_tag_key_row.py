"""A result row whose only property is named like the codec's tag key is a row, not a tagged value (#693).

Both builds write a value the JSON cannot carry exactly as ``{"\\u0001": [kind, payload]}`` and read it back by that shape. A map with the
key is written as a tagged map, so it cannot be mistaken for a tag. A result row was written as a plain object, so a row whose lone property
is ``\\u0001`` holding ``["f", "NaN"]`` (or ``["D", "2020-01-01"]``) came back as a float (or a date) instead of a row.
"""

import math

import pytest

KEY = "\u0001"
QUERIES = {
    "non-finite": f"SELECT ['f', 'NaN'] AS `{KEY}`",
    "date": f"SELECT ['D', '2020-01-01'] AS `{KEY}`",
    "decimal": f"SELECT ['n', '1.25'] AS `{KEY}`",
    "plain": f"SELECT 7 AS `{KEY}`",
}
EXPECTED = {
    "non-finite": ["f", "NaN"],
    "date": ["D", "2020-01-01"],
    "decimal": ["n", "1.25"],
    "plain": 7,
}


@pytest.mark.parametrize("name", QUERIES)
def test_json_rows_keep_the_property(temp_db, name):
    rows = temp_db.query("sql", QUERIES[name]).to_json_list()
    assert rows == [{KEY: EXPECTED[name]}]


@pytest.mark.parametrize("name", QUERIES)
def test_to_list_keeps_the_property(temp_db, name):
    rows = temp_db.query("sql", QUERIES[name]).to_list()
    assert rows == [{KEY: EXPECTED[name]}]


def test_a_map_value_with_the_key_is_kept(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE Holder")
    with temp_db.transaction():
        temp_db.command("sql", f"INSERT INTO Holder SET m = {{'{KEY}': ['f', 'NaN']}}")
    rows = temp_db.query("sql", "SELECT m FROM Holder").to_json_list()
    value = rows[0]["m"]
    assert isinstance(value, dict) and not isinstance(value, float)
    assert value == {KEY: ["f", "NaN"]}


def test_a_nan_beside_the_key_still_decodes(temp_db):
    rows = temp_db.query(
        "sql", f"SELECT ['f', 'NaN'] AS `{KEY}`, 1 AS other"
    ).to_json_list()
    assert rows == [{KEY: ["f", "NaN"], "other": 1}]
    assert not math.isnan(rows[0]["other"])


@pytest.mark.parametrize("payload", [["f", "NaN"], ["D", "2020-01-01"], 7])
def test_a_map_parameter_with_the_key_round_trips(temp_db, payload):
    temp_db.command("sql", "CREATE DOCUMENT TYPE Holder")
    with temp_db.transaction():
        temp_db.command("sql", "INSERT INTO Holder SET m = :m", {"m": {KEY: payload}})
        temp_db.command(
            "sql", "INSERT INTO Holder SET m = :m", {"m": {KEY: payload, "x": 1}}
        )
    rows = temp_db.query("sql", "SELECT m FROM Holder").to_list()
    assert [r["m"] for r in rows] == [{KEY: payload}, {KEY: payload, "x": 1}]
    assert not isinstance(rows[0]["m"], (float, str))
