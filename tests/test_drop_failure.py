"""A drop() that raises because a file stayed leaves a closed handle (#554).

Since engine 26.12.1 (ArcadeData/arcadedb#13609) `LocalDatabase.drop()` closes the database, deletes the files, and then throws
when an entry is left. The handle then says what the engine says: closed, and a later close() does nothing.
"""

import os
import stat

import pytest

import arcadedb
from arcadedb.exceptions import ArcadeDBError

SINCE = (26, 12, 1)


def _engine_version(db):
    raw = str(db.query("sql", "SELECT version() AS v").first().get("v"))
    parts = [
        int(p) if p.isdigit() else 0
        for p in raw.split()[0].split("-")[0].split(".")[:3]
    ]
    return tuple(parts + [0] * (3 - len(parts)))


def test_a_drop_that_leaves_a_file_closes_the_handle(tmp_path):
    path = tmp_path / "drop_fails"
    db = arcadedb.create_database(str(path))
    raises = (
        _engine_version(db) >= SINCE
    )  # the engine before 26.12.1 logs the files it could not delete and returns
    db.command("sql", "CREATE DOCUMENT TYPE Note")
    old_mode = stat.S_IMODE(os.stat(path).st_mode)
    os.chmod(path, 0o500)  # no entry of the directory can be removed
    try:
        if raises:
            with pytest.raises(ArcadeDBError):
                db.drop()
        else:
            try:
                db.drop()
            except ArcadeDBError:
                pass
    finally:
        os.chmod(path, old_mode)
    assert db.is_open() is False
    with pytest.raises(ArcadeDBError, match="Database is closed"):
        db.get_name()  # the handle is closed, as it is after close()
    db.close()  # does nothing
    db.close()
    if raises:
        reopened = arcadedb.open_database(
            str(path)
        )  # the files stayed, and the path is free to open again
        try:
            assert (
                reopened.query("sql", "SELECT count(*) AS c FROM Note").first().get("c")
                == 0
            )
        finally:
            reopened.drop()
