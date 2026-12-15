"""Values and error categories of the calls that libarcadedb already covers (ArcadeData/arcadedb-python#660, check 6).

docs/libarcadedb-gap.md (#657) lists nine entry points of the native library that libarcadedb has an equivalent for: ``arcadedbpy_open``,
``arcadedbpy_close``, ``arcadedbpy_cmd``, ``arcadedbpy_exec_bin``, ``arcadedbpy_rs_close``, ``arcadedbpy_last_error`` (and its ``_n_`` twin),
``arcadedbpy_free`` and the plain ``command``. Before any of them is moved onto libarcadedb's C API, this file pins what a user sees
through them on today's wheel: the Python values that come back, and, for each failure, the exception class and the first words of its
message. The same file has to pass unchanged after the move, so it names no library function and no backend: it only uses the public API
(``create_database``, ``open_database``, ``query``, ``command``, ``close``, result sets).

Message prefixes are compared with ``startswith``: the rest of a message carries paths and engine text that may legitimately change.
"""

from __future__ import annotations

import datetime
import re

import pytest

import arcadedb
from arcadedb.exceptions import (
    ArcadeDBError,
    DatabaseClosedError,
    DatabaseNotFoundError,
    DuplicateKeyError,
    QuerySyntaxError,
    SchemaError,
)


def _raises(cls, prefix, call):
    """The call raises exactly ``cls`` (not a subclass: the class is the category a user catches) and its message starts with ``prefix``."""
    with pytest.raises(ArcadeDBError) as info:
        call()
    assert type(info.value) is cls, type(info.value)
    assert str(info.value).startswith(prefix), str(info.value)[:200]


@pytest.fixture
def db(temp_db_path):
    database = arcadedb.create_database(temp_db_path)
    yield database
    if database.is_open():
        database.close()


# open, close ---------------------------------------------------------------------------------------------------------------------------


def test_open_missing_database_is_database_not_found(temp_db_path):
    _raises(
        DatabaseNotFoundError,
        "[database_not_found] No database exists at this path",
        lambda: arcadedb.open_database(temp_db_path),
    )


def test_create_and_open_a_database_that_is_already_open(db, temp_db_path):
    # one process holds one instance of a database: a second create or open of the same path is refused, with the engine's own text
    _raises(
        ArcadeDBError,
        "Failed to create database: com.arcadedb.exception.DatabaseOperationException: Found active instance of database",
        lambda: arcadedb.create_database(temp_db_path),
    )
    _raises(
        ArcadeDBError,
        "Failed to open database: com.arcadedb.exception.DatabaseOperationException: Found active instance of database",
        lambda: arcadedb.open_database(temp_db_path),
    )


def test_close_then_reopen_keeps_the_data_and_close_twice_is_quiet(temp_db_path):
    first = arcadedb.create_database(temp_db_path)
    first.command("sql", "CREATE DOCUMENT TYPE Kept")
    with first.transaction():
        first.command("sql", "INSERT INTO Kept SET n = 7")
    assert first.is_open()
    assert first.close() is None
    assert not first.is_open()
    assert first.close() is None
    for _ in range(
        5
    ):  # open and close in a loop: every handle and every error string is released
        again = arcadedb.open_database(temp_db_path)
        assert again.query("sql", "SELECT n FROM Kept").to_list() == [{"n": 7}]
        again.close()


def test_use_after_close_is_database_closed(db):
    db.close()
    prefix = "[database_closed] The database was closed"
    _raises(DatabaseClosedError, prefix, lambda: db.query("sql", "SELECT 1"))
    _raises(DatabaseClosedError, prefix, lambda: db.command("sql", "SELECT 1"))


# values --------------------------------------------------------------------------------------------------------------------------------


def test_scalar_values_in_sql(db):
    row = db.query(
        "sql",
        "SELECT 1 AS a, 'x' AS b, 2.5 AS c, true AS d, null AS e, [1,2,3] AS f, {'a':1} AS g, 10000000000 AS h",
    ).to_list()
    assert row == [
        {
            "a": 1,
            "b": "x",
            "c": 2.5,
            "d": True,
            "e": None,
            "f": [1, 2, 3],
            "g": {"a": 1},
            "h": 10000000000,
        }
    ]
    assert [type(v) for v in row[0].values()][:5] == [int, str, float, bool, type(None)]


def test_scalar_values_in_cypher(db):
    assert db.query("opencypher", "RETURN 1 AS a, 'x' AS b").to_list() == [
        {"a": 1, "b": "x"}
    ]


def test_stored_record_round_trip(db):
    db.command("sql", "CREATE DOCUMENT TYPE T")
    with db.transaction():
        db.command(
            "sql",
            "INSERT INTO T SET k = 1, s = 'a', f = 1.5, b = true, l = [1,2], m = {'x':1}, "
            "d = date('2024-01-02','yyyy-MM-dd'), n = null, big = 12345678901",
        )
    rows = db.query("sql", "SELECT FROM T").to_list()
    assert rows == [
        {
            "k": 1,
            "s": "a",
            "f": 1.5,
            "b": True,
            "l": [1, 2],
            "m": {"x": 1},
            "d": datetime.datetime(2024, 1, 2, 0, 0),
            "n": None,
            "big": 12345678901,
        }
    ]
    (record,) = list(db.query("sql", "SELECT FROM T"))
    assert re.fullmatch(r"#\d+:0", record.get_rid())


def test_parameters_positional_and_named(db):
    db.command("sql", "CREATE DOCUMENT TYPE T")
    with db.transaction():
        db.command("sql", "INSERT INTO T SET k = 1, s = 'a'")
        db.command("sql", "INSERT INTO T SET k = 2, s = 'b'")
    want = [{"k": 2, "s": "b"}]
    assert db.query("sql", "SELECT FROM T WHERE k = ?", 2).to_list() == want
    assert db.query("sql", "SELECT FROM T WHERE k = :k", {"k": 2}).to_list() == want


def test_command_result_and_count(db):
    db.command("sql", "CREATE DOCUMENT TYPE T")
    with db.transaction():
        db.command("sql", "INSERT INTO T SET k = 1, s = 'a'")
    assert db.command("sql", "UPDATE T SET s = 'b' WHERE k = 1").to_list() == [
        {"count": 1}
    ]
    assert db.query("sql", "SELECT count(*) AS c FROM T").one().get("c") == 1


def test_vector_parameters_binary_path(db):
    # a float vector parameter goes through the binary entry point (arcadedbpy_exec_bin), not through number text
    db.command("sql", "CREATE DOCUMENT TYPE V")
    db.command("sql", "CREATE PROPERTY V.v ARRAY_OF_FLOATS")
    with db.transaction():
        db.command("sql", "INSERT INTO V SET v = ?", [[0.5, 1.5, 2.5]])
    assert db.query(
        "sql", "SELECT v FROM V WHERE v = ?", [[0.5, 1.5, 2.5]]
    ).to_list() == [{"v": [0.5, 1.5, 2.5]}]
    import numpy as np

    one = np.array([1, 0], dtype=np.float32)
    assert db.query(
        "sql", "SELECT vectorCosineSimilarity(?, ?) AS s", one, one
    ).to_list() == [{"s": 1.0}]


# result sets ---------------------------------------------------------------------------------------------------------------------------


def test_result_set_closed_early_refuses_the_rest(db):
    result = db.query("sql", "SELECT 1 AS a")
    result.close()
    _raises(
        ArcadeDBError,
        "This result set was closed before all its rows were read",
        lambda: list(result),
    )
    assert result.close() is None  # a second close is quiet


# error categories ----------------------------------------------------------------------------------------------------------------------


def test_syntax_error_in_query_command_and_cypher(db):
    prefix = "[syntax_error] The statement does not parse"
    _raises(QuerySyntaxError, prefix, lambda: db.query("sql", "SELEC FROM T"))
    _raises(QuerySyntaxError, prefix, lambda: db.command("sql", "CREAT TYPE X"))
    _raises(
        QuerySyntaxError,
        prefix,
        lambda: db.query("opencypher", "RETRN 1").to_list(),
    )


def test_unknown_type_is_schema_error(db):
    _raises(
        SchemaError,
        "[type_not_found] No type has this name",
        lambda: db.query("sql", "SELECT FROM Nope").to_list(),
    )


def test_duplicate_key_is_duplicate_key_error(db):
    db.command("sql", "CREATE DOCUMENT TYPE T")
    db.command("sql", "CREATE PROPERTY T.k INTEGER")
    db.command("sql", "CREATE INDEX ON T (k) UNIQUE")
    with db.transaction():
        db.command("sql", "INSERT INTO T SET k = 1")
    _raises(
        DuplicateKeyError,
        "[duplicate_key] A unique index already holds this key",
        lambda: db.command("sql", "INSERT INTO T SET k = 1"),
    )


def test_unknown_language_is_a_plain_error(db):
    _raises(
        ArcadeDBError,
        "Query failed: java.lang.IllegalArgumentException: Query engine 'nolang' was not found",
        lambda: db.query("nolang", "x"),
    )
