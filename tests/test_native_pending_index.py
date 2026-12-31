"""Native wheel: an index that is pending a rebuild does not count as existing (#780).

From engine 27.1.1 (ArcadeData/arcadedb#15796) ``schema:indexes`` also lists an index that a ``TRUNCATE TYPE`` dropped and has not
created again, with ``pendingRebuild`` true and no ``fileId``. The Java schema, which the JVM build asks, does not hold it. The
engine's answer is a fake row here, so this runs on every engine.
"""

import pytest

from arcadedb import ArcadeDBError
from arcadedb._native.database import NativeSchema


def _row(name, index_type, prop, **extra):
    return {
        "name": name,
        "indexType": index_type,
        "typeName": "Doc",
        "properties": [[prop]],
        **extra,
    }


LIVE = [
    # 26.12.1 has no pendingRebuild key; a later engine may answer it as false
    _row("Doc[id]", "LSM_TREE", "id"),
    _row("Doc[embedding]", "LSM_VECTOR", "embedding", pendingRebuild=False),
]
PENDING = [
    _row("Doc[name]", "LSM_TREE", "name", valid=False, pendingRebuild=True),
    _row("Doc[other]", "LSM_VECTOR", "other", valid=False, pendingRebuild=True),
]


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def to_list(self):
        return self._rows


class _Database:
    """Answers the three ``schema:indexes`` statements of the native schema from fixed rows."""

    def query(self, language, text, *args):
        rows = LIVE + PENDING
        if text.endswith("WHERE name = ?"):
            rows = [r for r in rows if r["name"] == args[0]]
        elif text.endswith("WHERE indexType = 'LSM_VECTOR'"):
            rows = [r for r in rows if r["indexType"] == "LSM_VECTOR"]
        else:
            assert text == "SELECT FROM schema:indexes"
        return _Result(rows)


@pytest.fixture
def schema():
    return NativeSchema(_Database())


@pytest.mark.parametrize("row", PENDING, ids=lambda r: r["indexType"])
def test_a_pending_index_does_not_exist(schema, row):
    assert not schema.exists_index(row["name"])
    assert schema.get_index_by_name(row["name"]) is None


@pytest.mark.parametrize("row", LIVE, ids=lambda r: r["indexType"])
def test_an_index_without_the_flag_exists(schema, row):
    assert schema.exists_index(row["name"])
    assert schema.get_index_by_name(row["name"]).getName() == row["name"]


def test_only_force_drops_a_pending_index(schema, monkeypatch):
    statements = []
    monkeypatch.setattr(schema, "_run", statements.append)
    with pytest.raises(ArcadeDBError, match="does not exist"):
        schema.drop_index(PENDING[0]["name"])
    assert statements == []
    schema.drop_index(PENDING[0]["name"], force=True)
    schema.drop_index(LIVE[0]["name"])
    # a name with no row of its own goes to the engine, which knows it or refuses it
    schema.drop_index("Doc_Other[title]")
    assert statements == [
        "DROP INDEX `Doc[name]` IF EXISTS",
        "DROP INDEX `Doc[id]`",
        "DROP INDEX `Doc_Other[title]`",
    ]


def test_the_listing_leaves_pending_indexes_out(schema):
    assert [i.getName() for i in schema.get_indexes()] == [r["name"] for r in LIVE]


def test_a_pending_vector_index_is_left_out(schema):
    assert schema.list_vector_indexes() == ["Doc[embedding]"]
    assert schema.get_vector_index("Doc", "other") is None
    assert schema.get_vector_index("Doc", "embedding") is not None
