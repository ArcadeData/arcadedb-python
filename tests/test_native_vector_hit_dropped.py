"""Native wheel: a vector-search row that answers no record is dropped, on both paths of ``find_nearest`` (#637).

Since ArcadeData/arcadedb 9752381e9 (PR 14887) a ``vectorNeighbors`` row whose record was deleted, or whose RID another record
took after the ranking, answers no property and a null ``record``. The wrapper must not turn such a row into a hit: a hit pairs a
distance with the record the search ranked, or it is not in the list. The race itself is in ``test_vector_replaced_hit_race.py``;
here the engine's answer is a fake row, so this runs on every engine.
"""

import numpy as np
import pytest

DIM = 4


class _Row:
    def __init__(self, props):
        self._props = props

    def get(self, name):
        return self._props.get(name)

    def to_dict(self):
        return dict(self._props)


def _live(rid, type_name, id_, distance, extra=None):
    props = {"@rid": rid, "@type": type_name, "id": id_, "distance": distance}
    props.update(extra or {})
    return _Row(props)


def _gone(distance):
    # what the engine answers for a ranked record that is gone: the distance, no property, no record
    return _Row({"distance": distance, "record": None})


@pytest.fixture
def index_and_rows(temp_db, monkeypatch):
    temp_db.command("sql", "CREATE VERTEX TYPE Doc BUCKETS 1")
    temp_db.command("sql", "CREATE PROPERTY Doc.id INTEGER")
    temp_db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
    with temp_db.transaction():
        temp_db.command(
            "sql", "INSERT INTO Doc SET id = 1, embedding = ?", [[1.0, 0.0, 0.0, 0.0]]
        )
    index = temp_db.create_vector_index(
        "Doc", "embedding", dimensions=DIM, id_property="id"
    )
    rows = []
    original = type(temp_db).query

    def fake(self, language, text, *args, **kwargs):
        if "vectorNeighbors" in text:
            return list(rows)
        return original(self, language, text, *args, **kwargs)

    monkeypatch.setattr(type(temp_db), "query", fake)
    return index, rows


@pytest.mark.parametrize("include_vector", [True, False])
def test_a_row_without_a_record_is_dropped(index_and_rows, include_vector):
    index, rows = index_and_rows
    rows[:] = [
        _live("#1:0", "Doc", 1, 0.1),
        _gone(0.2),
        _live("#1:2", "Doc", 3, 0.3),
    ]
    hits = index.find_nearest(
        np.zeros(DIM, dtype=np.float32), k=3, include_vector=include_vector
    )
    assert [distance for _, distance in hits] == [
        pytest.approx(0.1),
        pytest.approx(0.3),
    ]
    assert [record.get("id") for record, _ in hits] == [1, 3]


@pytest.mark.parametrize("include_vector", [True, False])
def test_no_row_has_a_record_gives_an_empty_list(index_and_rows, include_vector):
    index, rows = index_and_rows
    rows[:] = [_gone(0.2), _gone(0.4)]
    assert (
        index.find_nearest(
            np.zeros(DIM, dtype=np.float32), k=2, include_vector=include_vector
        )
        == []
    )


@pytest.mark.parametrize("include_vector", [True, False])
def test_flat_hits_keep_the_private_row_copy(
    index_and_rows, monkeypatch, include_vector
):
    index, rows = index_and_rows
    rows[:] = [_live("#1:0", "Doc", 1, 0.1), _live("#1:1", "Doc", 2, 0.2)]
    originals = [row.to_dict() for row in rows]
    copies = {}
    to_dict = _Row.to_dict

    def capture(row):
        props = to_dict(row)
        copies[props["id"]] = props
        return props

    monkeypatch.setattr(_Row, "to_dict", capture)
    hits = index.find_nearest(
        np.zeros(DIM, dtype=np.float32), k=2, include_vector=include_vector
    )
    assert len(hits) == 2
    for hit, _ in hits:
        assert hit._props is copies[hit.get("id")]
        assert set(hit._props) == {"id"}
    assert [row._props for row in rows] == originals
    if not include_vector:
        first, second = (hit for hit, _ in hits)
        assert isinstance(first._lazy, frozenset)
        assert first._lazy is second._lazy


def test_nested_hit_does_not_take_ownership_of_the_source_record(index_and_rows):
    index, rows = index_and_rows
    nested = {"@rid": "#1:0", "@type": "Doc", "@cat": "v", "id": 1}
    rows[:] = [_Row({"record": nested, "distance": 0.1})]
    ((hit, _),) = index.find_nearest(np.zeros(DIM, dtype=np.float32), k=1)
    assert hit.get_rid() == "#1:0"
    assert hit._props == {"id": 1}
    assert nested == {"@rid": "#1:0", "@type": "Doc", "@cat": "v", "id": 1}
    nested["id"] = 2
    assert hit.get("id") == 1
