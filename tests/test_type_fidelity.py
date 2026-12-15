"""The type-fidelity matrix: one value, the same value in the same form, through every read path and every write path, on both wheels
(ArcadeData/arcadedb-python#453, #358, #369, #324).

``scripts/type_fidelity.py`` writes one row of the values that have gone wrong in one form on one wheel (a DATE, a DATETIME with
milliseconds, a DECIMAL with a trailing zero, positive and negative infinity, and float32 vectors of 3, 128 and 768 values) and reads it back
through each way the result API offers: iteration, ``to_dict``, ``to_list``, ``iter_dicts``, ``to_json``, ``to_json_list``,
``iter_json_batches``, ``to_columns``, ``to_arrow``, ``to_polars`` and ``to_dataframe``. Each cell is a description that holds the Python
type and the exact value, so two reads agree only when they have the same value in the same form.

``tests/fixtures/type_fidelity_expected.json`` holds the expected description of every cell. This file has no branch on
``arcadedb.__backend__`` for the cells in ``expected``: the same description is asserted on the native wheel and on the JVM wheel, so a cell that
holds on both IS the parity check, and a new difference between the wheels fails here on the wheel that moved.

``known`` lists the cells where the wheels differ today, each with its issue and the description of each wheel. A listed cell is pinned to its
wheel's description (a change of either side fails) and must still differ between the wheels (a fixed cell must be removed). The list may only
shrink: ``MAX_KNOWN`` is its length today, and a new difference gets an issue and a fix, not a new line. At the time of writing every known cell
is in ``Result.to_json()``: #453 (a DATE and a DATETIME of a projection row). #592 (infinite floats) and #593 (float32 vectors) are fixed:
the native wheel writes the engine's text, and ``tests/test_to_json_engine_form.py`` pins that text byte for byte.

A write through ``insert_many``, ``insert_columns`` and ``insert_arrow`` must read back, through ``to_list``, the same descriptions as the same row
written by an SQL ``INSERT`` with parameters. An ``EXPORT DATABASE`` followed by an ``IMPORT DATABASE`` must give back the same rows and the same
edges. The #358 study saw ``to_json_list`` rows of the vector columns differ between the wheels on the ``26.12.1.dev2`` wheels; the cells for them
are equal since #320.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

import arcadedb
from tests import conftest

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads(
    (ROOT / "tests" / "fixtures" / "type_fidelity_expected.json").read_text(
        encoding="utf-8"
    )
)
BACKEND = arcadedb.__backend__
MAX_KNOWN = 2
# the engine after 26.12.1 has the four conversions of the `engine` cells; the engine, not the package, decides (tests/conftest.py)
NEW_ENGINE = conftest.ENGINE_RELEASE > (26, 12, 1)


def _load():
    spec = importlib.util.spec_from_file_location(
        "type_fidelity", ROOT / "scripts" / "type_fidelity.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["type_fidelity"] = module
    spec.loader.exec_module(module)
    return module


tf = _load()


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    db = arcadedb.create_database(str(tmp_path_factory.mktemp("type_fidelity") / "db"))
    try:
        tf.create_type(db)
        tf.write_sql(db)
        yield tf.read_matrix(db)
    finally:
        db.drop()


CELLS = [f"{path}|{column}" for path in tf.READ_PATHS for column in tf.COLUMNS]


def test_the_expected_file_covers_every_cell_once():
    assert sorted([*EXPECTED["expected"], *EXPECTED["known"]]) == sorted(CELLS)


@pytest.mark.parametrize("cell", sorted(EXPECTED["expected"]))
def test_a_cell_has_the_same_description_on_both_wheels(matrix, cell):
    path, column = cell.split("|")
    assert (
        matrix[(path, column)] == EXPECTED["expected"][cell]
    ), f"{path} of {column} on the {BACKEND} wheel"


@pytest.mark.parametrize("cell", sorted(EXPECTED["known"]))
def test_a_known_difference_is_still_pinned_to_its_wheel(matrix, cell):
    path, column = cell.split("|")
    known = EXPECTED["known"][cell]
    assert (
        known["jvm"] != known["native"]
    ), f"{cell} no longer differs: remove it from `known` and put it in `expected`"
    assert matrix[(path, column)] == known[BACKEND], (
        f"{path} of {column} on the {BACKEND} wheel changed (issue #{known['issue']}): "
        "if it now equals the other wheel, move the cell to `expected`"
    )


def test_the_known_differences_may_only_shrink():
    assert len(EXPECTED["known"]) <= MAX_KNOWN
    assert all(isinstance(k["issue"], int) for k in EXPECTED["known"].values())


@pytest.mark.parametrize("write_path", sorted(tf.WRITE_PATHS))
def test_a_write_path_reads_back_the_row_an_sql_insert_gives(tmp_path, write_path):
    db = arcadedb.create_database(str(tmp_path / "db"))
    try:
        name = f"W_{write_path}"
        tf.create_type(db, name)
        tf.WRITE_PATHS[write_path](db, name)
        assert db.count_type(name) == tf.N_ROWS
        assert tf.read_to_list(db, name) == EXPECTED["write"]
    finally:
        db.drop()


@pytest.fixture(scope="module")
def engine_cells(tmp_path_factory):
    db = arcadedb.create_database(str(tmp_path_factory.mktemp("engine_cells") / "db"))
    try:
        yield tf.engine_cells(db)
    finally:
        db.drop()


def test_the_engine_cells_of_the_fixture_are_the_cells_of_the_script():
    assert sorted(EXPECTED["engine"]) == sorted(tf.ENGINE_CELLS)


@pytest.mark.parametrize("cell", sorted(EXPECTED["engine"]))
def test_an_engine_conversion_reads_back_the_same_on_both_wheels(engine_cells, cell):
    """Four conversions of the engine after 26.12.1 (ArcadeData/arcadedb 15005, 14990, 14890, 14787; ArcadeData/arcadedb-python#672):
    the elements of a list or a map of DATETIME_SECOND, DATETIME and DATETIME_MICROS take the declared precision, ``l[i] = v`` and
    ``m.k = v`` convert the element to the declared type, ``convert('date')`` answers a date, and a BINARY property takes a list of byte
    values (and ``bytes``) in a map parameter. The description is the one of the engine that is linked, the same on both wheels.
    """
    want = EXPECTED["engine"][cell]["now" if NEW_ENGINE else "before"]
    assert engine_cells[cell] == want, f"{cell} on the {BACKEND} wheel"


def _export_import(source, tmp_path):
    name = f"adb-test-{uuid.uuid4().hex}.jsonl.tgz"
    os.makedirs("exports", exist_ok=True)
    target = Path("exports") / name
    try:
        source.command("sql", f"EXPORT DATABASE file://{name}")
        assert target.exists() and target.stat().st_size > 0
        dest = arcadedb.create_database(str(tmp_path / "imported"))
        dest.command(
            "sql", "IMPORT DATABASE file://" + str(target.absolute()).replace("\\", "/")
        )
        return dest
    finally:
        if target.exists():
            target.unlink()


def test_export_then_import_gives_back_the_same_rows_and_edges(tmp_path):
    source = arcadedb.create_database(str(tmp_path / "source"))
    dest = None
    try:
        tf.create_type(source)
        tf.write_sql(source)
        source.command("sql", "CREATE VERTEX TYPE Node")
        source.command("sql", "CREATE PROPERTY Node.k INTEGER")
        source.command("sql", "CREATE PROPERTY Node.v ARRAY_OF_FLOATS")
        source.command("sql", "CREATE EDGE TYPE Link")
        source.command("sql", "CREATE PROPERTY Link.w DOUBLE")
        with source.transaction():
            for k in range(3):
                source.command(
                    "sql", "INSERT INTO Node SET k = ?, v = ?", k, tf.vector(8, k)
                )
            source.command(
                "sql",
                "CREATE EDGE Link FROM (SELECT FROM Node WHERE k = 0) TO (SELECT FROM Node WHERE k = 1) SET w = ?",
                float("inf"),
            )
            source.command(
                "sql",
                "CREATE EDGE Link FROM (SELECT FROM Node WHERE k = 1) TO (SELECT FROM Node WHERE k = 2) SET w = ?",
                2.5,
            )

        dest = _export_import(source, tmp_path)

        for name in ("Fid", "Node", "Link"):
            assert dest.count_type(name) == source.count_type(name), name
        # every property of every row, in the form to_list() gives it, row by row
        for statement in (
            "SELECT n, d, ts, dec, inf, ninf, v3, v128, v768 FROM Fid ORDER BY n",
            "SELECT k, v FROM Node ORDER BY k",
            "SELECT w FROM Link ORDER BY w",
        ):
            want = [
                {key: tf.describe(value) for key, value in row.items()}
                for row in source.query("sql", statement).to_list()
            ]
            got = [
                {key: tf.describe(value) for key, value in row.items()}
                for row in dest.query("sql", statement).to_list()
            ]
            assert got == want, statement
        # the edges still join the same vertices
        edges = "SELECT out.k AS a, in.k AS b, w FROM Link ORDER BY a"
        assert (
            dest.query("sql", edges).to_list() == source.query("sql", edges).to_list()
        )
    finally:
        source.drop()
        if dest is not None:
            dest.drop()
