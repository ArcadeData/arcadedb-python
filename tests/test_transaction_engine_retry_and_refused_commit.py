"""
Two engine changes of the range of ArcadeData/arcadedb-python#655, on both wheels (#673, #674).

* ArcadeData/arcadedb#14189 (PR 14190): the engine retries a duplicated key once PER KEY, and so does the wrappers' own loop. A block that upserts several keys, each
  raced by a commit once, is carried through by ``run_in_transaction``; a duplicate that repeats on the same key is genuine and is
  raised after its one retry.
* ArcadeData/arcadedb#14901 (PR 14902): a refused commit of a NESTED transaction keeps the transaction in the engine, for the
  caller to roll back; it used to be dropped with its locks. The wrappers' ``with db.transaction():`` and ``run_in_transaction``
  must leave the stack as the caller had it, whichever engine runs.

The tests that need the new engine branch on ``conftest.ENGINE_RELEASE`` inside the test (the no-skips policy), and assert the
old behavior on an older engine, so each runs everywhere. Nothing here needs a Java class: the races are real commits of a second
thread, so the same file runs against the JPype wheel and the native wheel.
"""

import threading

import pytest

import arcadedb
from arcadedb import ArcadeDBError, DuplicateKeyError
from tests import conftest

# ArcadeData/arcadedb 74d73cc5de (#14190) and 048ce1114f (#14902) are in 27.1.1-SNAPSHOT and later, not in 26.12.1
NEW_ENGINE = conftest.ENGINE_RELEASE >= (27, 1, 1)


@pytest.fixture
def db(temp_db_path):
    database = arcadedb.create_database(temp_db_path)
    database.command("sql", "CREATE VERTEX TYPE UpsertDoc")
    database.command("sql", "CREATE PROPERTY UpsertDoc.k INTEGER")
    database.command("sql", "CREATE INDEX ON UpsertDoc (k) UNIQUE")
    yield database
    database.drop()


def _race_commit(db, key):
    """Commit a row with ``key`` from another thread (another transaction), as a concurrent upsert would."""
    if key < 0:
        return
    failure = []

    def racer():
        try:
            with db.transaction():
                db.command("sql", "INSERT INTO UpsertDoc SET k = ?", key)
        except BaseException as e:  # noqa: BLE001 - reported by the assert below
            failure.append(e)

    thread = threading.Thread(target=racer)
    thread.start()
    thread.join(60)
    assert not thread.is_alive(), f"the racing commit of k = {key} did not end"
    assert not failure, f"the racing commit of k = {key} failed: {failure[0]!r}"


def _rows(db, key):
    return (
        db.query("sql", "SELECT count(*) AS c FROM UpsertDoc WHERE k = ?", key)
        .first()
        .get("c")
    )


def test_a_block_that_upserts_several_keys_is_carried_through_when_each_key_is_raced_once(
    db,
):
    attempts = []

    def fn():
        attempts.append(1)
        attempt = len(attempts)
        for key in (1, 2, 3):
            db.command("sql", "UPDATE UpsertDoc SET k = ? UPSERT WHERE k = ?", key, key)
        # attempt 1 loses key 1, attempt 2 key 2, attempt 3 key 3, attempt 4 finds all three
        _race_commit(db, attempt if attempt <= 3 else -1)
        return "done"

    # the retry loop is the wrapper's own, so the engine does not change the answer
    assert db.run_in_transaction(fn, retries=10, backoff_s=0) == "done"
    assert len(attempts) == 4
    assert [_rows(db, k) for k in (1, 2, 3)] == [1, 1, 1]


def test_a_duplicate_of_the_same_key_is_still_genuine_after_its_one_retry(db):
    for key in (1, 2):
        with db.transaction():
            db.command("sql", "INSERT INTO UpsertDoc SET k = ?", key)
    attempts = []

    def fn():
        attempts.append(1)
        db.command("sql", "INSERT INTO UpsertDoc SET k = 1")
        db.command("sql", "INSERT INTO UpsertDoc SET k = 2")

    with pytest.raises(DuplicateKeyError):
        db.run_in_transaction(fn, retries=10, backoff_s=0)
    # the first statement of every attempt fails on key 1: one retry for that key, not ten
    assert len(attempts) == 2
    assert [_rows(db, k) for k in (1, 2)] == [1, 1]


def _create_type_t(db):
    db.command("sql", "CREATE DOCUMENT TYPE T")
    db.command("sql", "CREATE PROPERTY T.id LONG")
    db.command("sql", "CREATE PROPERTY T.k INTEGER")
    db.command("sql", "CREATE INDEX ON T (k) UNIQUE")


def _depth(db):
    return db._transaction_marks()[0][1]


def _fail_after_writing_a_row(db):
    with pytest.raises(DuplicateKeyError):
        db.command("sql", "INSERT INTO T (id, k) VALUES (3, 3), (4, 3)")


@pytest.fixture
def uncommittable(db):
    """A database whose failed statement leaves the transaction uncommittable (the statement journal is switched off)."""
    _create_type_t(db)
    db.command("sql", "ALTER DATABASE `arcadedb.txStatementSavepointMaxEntries` 0")
    return db


def _ids(db):
    return [
        r.get("id") for r in db.query("sql", "SELECT id FROM T ORDER BY id").to_list()
    ]


def test_the_rollback_after_a_refused_nested_commit_ends_that_level_only(uncommittable):
    db = uncommittable
    db.begin()
    db.command("sql", "INSERT INTO T (id, k) VALUES (1, 1)")
    db.begin()
    assert _depth(db) == 2
    db.command("sql", "INSERT INTO T (id, k) VALUES (2, 2)")
    _fail_after_writing_a_row(db)
    with pytest.raises(ArcadeDBError, match="cannot be committed"):
        db.commit()
    if NEW_ENGINE:
        # the nested level stays begun, for the caller to roll back
        assert _depth(db) == 2
        assert db.is_transaction_active()
        db.rollback()
        assert _depth(db) == 1
        assert db.is_transaction_active()
        db.commit()
        assert _ids(db) == [1]
    else:
        # the old engine dropped the nested level: the stack is the outer one, and its rollback ends it
        assert _depth(db) == 1
        assert db.is_transaction_active()
        db.rollback()
        assert not db.is_transaction_active()
        assert _ids(db) == []


def test_a_with_block_refused_at_its_commit_leaves_the_stack_as_the_caller_had_it(
    uncommittable,
):
    db = uncommittable
    db.begin()
    db.command("sql", "INSERT INTO T (id, k) VALUES (1, 1)")
    with pytest.raises(ArcadeDBError, match="cannot be committed"):
        with db.transaction():
            db.command("sql", "INSERT INTO T (id, k) VALUES (2, 2)")
            _fail_after_writing_a_row(db)
    # the block's own level is ended whichever engine runs: the caller's transaction is the active one, with its work
    assert _depth(db) == 1
    assert db.is_transaction_active()
    db.commit()
    assert _ids(db) == [1]


def test_run_in_transaction_inside_a_caller_transaction_leaves_the_caller_level(
    uncommittable,
):
    db = uncommittable
    db.begin()
    db.command("sql", "INSERT INTO T (id, k) VALUES (1, 1)")

    def fn():
        db.command("sql", "INSERT INTO T (id, k) VALUES (2, 2)")
        _fail_after_writing_a_row(db)

    with pytest.raises(ArcadeDBError, match="cannot be committed"):
        db.run_in_transaction(fn, retries=3, backoff_s=0)
    assert _depth(db) == 1
    assert db.is_transaction_active()
    db.commit()
    assert _ids(db) == [1]


def test_a_with_block_refused_at_its_commit_outside_any_transaction_ends_it(
    uncommittable,
):
    db = uncommittable
    with pytest.raises(ArcadeDBError, match="cannot be committed"):
        with db.transaction():
            db.command("sql", "INSERT INTO T (id, k) VALUES (1, 1)")
            _fail_after_writing_a_row(db)
    assert not db.is_transaction_active()
    assert _ids(db) == []
