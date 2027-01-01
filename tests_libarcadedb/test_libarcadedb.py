import datetime
from decimal import Decimal

import pytest
from conftest import lib


@pytest.fixture
def db(tmp_path):
    database = lib.create_database(tmp_path / "db")
    database.command("sql", "CREATE DOCUMENT TYPE Person").first()
    yield database
    database.close()


def rows(db, text, *args, language="sql"):
    return db.query(language, text, *args).to_list()


def test_abi_version():
    assert lib._load().arcadedb_abi_version() == lib.ABI_VERSION


def test_insert_and_query_named_params(db):
    db.command(
        "sql", "INSERT INTO Person SET name = :n, age = :a", {"n": "Ada", "a": 36}
    ).first()
    got = rows(db, "SELECT name, age FROM Person WHERE name = :n", {"n": "Ada"})
    assert got == [{"name": "Ada", "age": 36}]


def test_positional_params_are_rewritten(db):
    db.command("sql", "INSERT INTO Person SET name = ?, age = ?", "Bob", 41).first()
    got = rows(db, "SELECT name, age FROM Person WHERE age = ?", [41])
    assert got == [{"name": "Bob", "age": 41}]


def test_positional_count_mismatch_is_refused(db):
    with pytest.raises(lib.LibArcadeDBError) as info:
        db.query("sql", "SELECT FROM Person WHERE age = ?", 1, 2)
    assert info.value.category == "ARGUMENT"


def test_scalar_types_round_trip(db):
    got = rows(
        db,
        "SELECT :i AS i, :f AS f, :s AS s, :b AS b, :n AS n, :t AS t",
        {"i": 7, "f": 1.5, "s": "héllo", "b": True, "n": None, "t": b"\x00\x01"},
    )[0]
    assert got["i"] == 7 and isinstance(got["i"], int)
    assert got["f"] == 1.5
    assert got["s"] == "héllo"
    assert got["b"] is True
    assert got["n"] is None
    assert got["t"] == b"\x00\x01"


def test_decimal_and_date_params(db):
    got = rows(
        db,
        "SELECT :d AS d, :day AS day",
        {"d": Decimal("12.50"), "day": datetime.date(2024, 5, 6)},
    )[0]
    assert Decimal(str(got["d"])) == Decimal("12.50")
    assert got["day"].year == 2024 and got["day"].month == 5 and got["day"].day == 6


def test_list_and_map_params(db):
    got = rows(
        db, "SELECT :l AS l, :m AS m", {"l": [1, 2, 3], "m": {"a": 1, "b": "x"}}
    )[0]
    assert got["l"] == [1, 2, 3]
    assert got["m"] == {"a": 1, "b": "x"}


def test_vector_param(db):
    got = rows(db, "SELECT :v AS v", {"v": lib.Vector([0.5, 1.5, 2.5])})[0]["v"]
    assert list(got) == [0.5, 1.5, 2.5]


def test_cypher(db):
    got = rows(db, "RETURN $x AS x, 2 AS y", {"x": 5}, language="opencypher")
    assert got == [{"x": 5, "y": 2}]


def test_record_row_has_rid_and_type(db):
    db.command("sql", "INSERT INTO Person SET name = 'Eve'").first()
    row = db.query("sql", "SELECT FROM Person").first()
    rid = row.get_rid()
    assert rid.startswith("#") and ":" in rid
    assert row.get_type_name() == "Person"
    assert row.get("name") == "Eve"
    again = db.query(
        "sql", "SELECT FROM Person WHERE @rid = :r", {"r": lib.RID(rid)}
    ).first()
    assert again.get_rid() == rid


def test_graph_edge_ends(db):
    db.command("sql", "CREATE VERTEX TYPE V").first()
    db.command("sql", "CREATE EDGE TYPE E").first()
    db.command("sql", "CREATE VERTEX V SET id = 1").first()
    db.command("sql", "CREATE VERTEX V SET id = 2").first()
    db.command(
        "sql",
        "CREATE EDGE E FROM (SELECT FROM V WHERE id = 1) TO (SELECT FROM V WHERE id = 2)",
    ).to_list()
    edge = db.query("sql", "SELECT FROM E").first()
    assert edge.is_edge()
    out, into = edge.edge_ends()
    assert out != into and out.startswith("#") and into.startswith("#")


def test_commit_and_rollback(db):
    def count():
        return rows(db, "SELECT count(*) AS c FROM Person")[0]["c"]

    db.begin()
    db.command("sql", "INSERT INTO Person SET name = 'a'").to_list()
    assert count() == 1  # a query sees the transaction's own writes
    db.rollback()
    assert count() == 0

    with db.transaction():
        db.command("sql", "INSERT INTO Person SET name = 'b'").to_list()
    assert count() == 1

    with pytest.raises(RuntimeError):
        with db.transaction():
            db.command("sql", "INSERT INTO Person SET name = 'c'").to_list()
            raise RuntimeError("boom")
    assert count() == 1


def test_error_carries_category(db):
    with pytest.raises(lib.LibArcadeDBError) as info:
        db.query("sql", "SELEC nonsense")
    assert info.value.category == "PARSING"
    assert info.value.retryable is False


def test_query_refuses_writes(db):
    with pytest.raises(lib.LibArcadeDBError):
        db.query("sql", "INSERT INTO Person SET name = 'x'").to_list()


def test_many_rows_stream(db):
    with db.transaction():
        for i in range(500):
            db.command("sql", "INSERT INTO Person SET n = :i", {"i": i}).to_list()
    total = 0
    for row in db.query("sql", "SELECT n FROM Person"):
        total += row.get("n")
    assert total == sum(range(500))


def test_reopen_read_only(tmp_path):
    path = tmp_path / "ro"
    with lib.create_database(path) as first:
        first.command("sql", "CREATE DOCUMENT TYPE T").first()
        first.command("sql", "INSERT INTO T SET x = 1").first()
    with lib.open_database(path, read_only=True) as second:
        assert second.query("sql", "SELECT x FROM T").to_list() == [{"x": 1}]


def test_missing_database_without_create(tmp_path):
    with pytest.raises(lib.LibArcadeDBError) as info:
        lib.open_database(tmp_path / "nope")
    assert info.value.category == "ARGUMENT"
