"""insert_many sends ragged lists of ints and floats through the columnar entry (kinds I Q E R of ``arcadedb_n_insert_colp``).

Needs the native library, so conftest.py collects this file on the native backend only. Each test loads the same rows twice, once with the
switch ``lib.COLP_LISTS`` off (the lists travel inside the JSON text of the chunk, ``arcadedb_n_insert_rows``) and once on, and compares the
stored records value by value and type by type; a spy on the crossing proves which entry point ran. The decoder is in the library built by
CI: a library without it (``lib.COLP_LISTS`` false from the start) fails the tests that need it, it does not skip them.
"""

import os
import subprocess  # nosec B404 - the interpreter of this run, a fixed argument list
import sys

import pytest

from arcadedb._native import lib  # noqa: E402

COLP, ROWS = "arcadedb_n_insert_colp", "arcadedb_n_insert_rows"


@pytest.fixture
def spy(monkeypatch):
    calls = []
    real = lib.call

    def call(name, *args):
        calls.append(name)
        return real(name, *args)

    monkeypatch.setattr(lib, "call", call)
    return calls


def _types(db, name, tok="LIST", wt="LIST"):
    db.command("sql", f"CREATE DOCUMENT TYPE {name}")
    db.command("sql", f"CREATE PROPERTY {name}.id INTEGER")
    if tok:
        db.command("sql", f"CREATE PROPERTY {name}.tok {tok}")
    if wt:
        db.command("sql", f"CREATE PROPERTY {name}.w {wt}")


def _stored(db, name):
    sql = f"SELECT FROM {name} ORDER BY id"  # nosec B608 - test-owned type name, no user input
    return [
        {
            k: (
                v,
                type(v).__name__,
                [type(x).__name__ for x in v] if isinstance(v, list) else None,
            )
            for k, v in row.items()
            if not k.startswith("@")
        }
        for row in db.query("sql", sql).to_list()
    ]


def _load(db, name, rows, monkeypatch, lists):
    with monkeypatch.context() as m:
        if (
            not lists
        ):  # on is the library's own answer: a library without the decoder keeps lists on the JSON path
            m.setattr(lib, "COLP_LISTS", False)
        db.insert_many(name, rows)


RAGGED = [
    {"id": 0, "tok": [3, 1, 4, 1, 5], "w": [0.5, 1.5, 2.5, 3.5, 4.5]},
    {"id": 1, "tok": [], "w": []},
    {"id": 2, "tok": [9], "w": [0.125]},
    {
        "id": 3,
        "tok": [2, 7, 1, 8, 2, 8, 1, 8],
        "w": [1e10, -2.5, 0.0, 3.25, 1e-5, 7.0, 8.0, 9.0],
    },
    {"id": 4, "tok": [-1, 2**40, 0], "w": [-0.0, 1.0, 2.0]},
]


@pytest.mark.parametrize(
    "tok,wt",
    [
        ("LIST", "LIST"),
        (None, None),  # undeclared: the engine keeps what the JSON text carries
        ("ARRAY_OF_INTEGERS", "ARRAY_OF_FLOATS"),
    ],
)
def test_ragged_lists_round_trip_as_the_json_path_stores_them(
    temp_db, spy, monkeypatch, tok, wt
):
    rows = RAGGED
    if tok == "ARRAY_OF_INTEGERS":  # an int[] property takes int32 values only
        rows = [{**r, "tok": [x for x in r["tok"] if abs(x) < 2**31]} for r in RAGGED]
    _types(temp_db, "Ref", tok, wt)
    _types(temp_db, "Col", tok, wt)
    _load(temp_db, "Ref", rows, monkeypatch, lists=False)
    assert spy.count(COLP) == 0 and spy.count(ROWS) == 1
    spy.clear()
    _load(temp_db, "Col", rows, monkeypatch, lists=True)
    assert spy.count(COLP) == 1 and spy.count(ROWS) == 0  # the lists crossed as columns
    expected = _stored(temp_db, "Ref")
    assert len(expected) == len(rows)
    assert _stored(temp_db, "Col") == expected


def test_nulls_and_empty_lists_round_trip(temp_db, spy, monkeypatch):
    rows = [
        {"id": 0, "tok": None, "w": [1.5]},
        {"id": 1, "tok": [1, 2], "w": None},
        {"id": 2, "tok": [], "w": []},
        {"id": 3, "tok": None, "w": None},
    ]
    for name in ("Ref", "Col"):
        _types(temp_db, name)
    _load(temp_db, "Ref", rows, monkeypatch, lists=False)
    spy.clear()
    _load(temp_db, "Col", rows, monkeypatch, lists=True)
    assert spy.count(COLP) == 1 and spy.count(ROWS) == 0
    assert _stored(temp_db, "Col") == _stored(temp_db, "Ref")


def test_a_column_of_only_empty_lists_round_trips(temp_db, spy, monkeypatch):
    rows = [{"id": i, "tok": [], "w": []} for i in range(5)]
    for name in ("Ref", "Col"):
        _types(temp_db, name)
    _load(temp_db, "Ref", rows, monkeypatch, lists=False)
    spy.clear()
    _load(temp_db, "Col", rows, monkeypatch, lists=True)
    assert spy.count(COLP) == 1
    assert _stored(temp_db, "Col") == _stored(temp_db, "Ref")


def test_switch_off_stores_identical_data_and_keeps_lists_on_the_json_path(
    temp_db, spy, monkeypatch
):
    for name in ("On", "Off"):
        _types(temp_db, name)
    _load(temp_db, "On", RAGGED, monkeypatch, lists=True)
    spy.clear()
    _load(temp_db, "Off", RAGGED, monkeypatch, lists=False)
    assert spy.count(COLP) == 0 and spy.count(ROWS) == 1
    assert _stored(temp_db, "Off") == _stored(temp_db, "On")


def test_plain_rows_take_the_columnar_entry_whatever_the_switch_says(
    temp_db, spy, monkeypatch
):
    rows = [{"id": i, "x": i * 2} for i in range(50)]
    for name in ("A", "B"):
        temp_db.command("sql", f"CREATE DOCUMENT TYPE {name}")
    _load(temp_db, "A", rows, monkeypatch, lists=True)
    _load(temp_db, "B", rows, monkeypatch, lists=False)
    assert spy.count(COLP) == 2 and spy.count(ROWS) == 0


def test_a_list_the_json_text_treats_differently_goes_the_json_way(
    temp_db, spy, monkeypatch
):
    rows = [{"id": 0, "tok": [1, 2.5], "w": [1.0]}, {"id": 1, "tok": [3], "w": [2.0]}]
    for name in ("Ref", "Col"):
        _types(temp_db, name)
    _load(temp_db, "Ref", rows, monkeypatch, lists=False)
    spy.clear()
    _load(temp_db, "Col", rows, monkeypatch, lists=True)
    assert spy.count(COLP) == 0 and spy.count(ROWS) == 1
    assert _stored(temp_db, "Col") == _stored(temp_db, "Ref")


def test_insert_columns_keeps_its_lists_on_the_json_path(temp_db, spy):
    _types(temp_db, "Cols")
    temp_db.insert_columns(
        "Cols", {"id": [0, 1], "tok": [[1, 2], [3]], "w": [[0.5], [1.5, 2.5]]}
    )
    assert spy.count(COLP) == 0
    assert len(_stored(temp_db, "Cols")) == 2


def test_the_environment_variable_turns_the_switch_off():
    code = "from arcadedb._native import lib; print(lib.COLP_LISTS)"
    for value, expected in (("0", "False"), ("1", "True")):
        out = subprocess.run(  # nosec B603 - this interpreter, fixed arguments
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "ARCADEDB_NATIVE_COLP_LISTS": value},
            check=True,
        ).stdout.strip()
        assert out == expected, value
