"""JVM wheel: a ranked hit whose record is gone is dropped, not raised (#637).

``findNeighborsFromVector`` answers ``(RID, score)`` pairs and the wrapper loads each record by RID. A record deleted after the
ranking is dropped from the list, on the one-crossing route and on the per-hit route. A record that took the freed RID cannot be
told apart (the index answers nothing but the RID): ``find_nearest`` documents that window.
"""

import numpy as np
import pytest

DIM = 4


@pytest.fixture
def ranked(temp_db):
    temp_db.command("sql", "CREATE VERTEX TYPE Doc BUCKETS 1")
    temp_db.command("sql", "CREATE PROPERTY Doc.id INTEGER")
    temp_db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
    rng = np.random.default_rng(2)
    vecs = rng.standard_normal((8, DIM)).astype(np.float32)
    with temp_db.transaction():
        for i in range(8):
            temp_db.command(
                "sql", "INSERT INTO Doc SET id = ?, embedding = ?", i, vecs[i].tolist()
            )
    index = temp_db.create_vector_index(
        "Doc", "embedding", dimensions=DIM, id_property="id"
    )
    return temp_db, index, vecs


def _ranked_pairs(index, vector, k):
    from arcadedb.vector import to_java_float_array

    (lsm,) = list(index._iter_lsm_indexes())
    return list(lsm.findNeighborsFromVector(to_java_float_array(vector), k))


@pytest.mark.parametrize("one_crossing", [True, False])
def test_a_deleted_hit_is_dropped(ranked, monkeypatch, one_crossing):
    db, index, vecs = ranked
    pairs = _ranked_pairs(index, vecs[0], 4)
    assert len(pairs) == 4
    gone = pairs[1]
    with db.transaction():
        db.command("sql", f"DELETE FROM {gone.getFirst()}")
    if not one_crossing:
        monkeypatch.setattr("arcadedb.graph._graph_calls", lambda: None)
    wrapped = index._wrap_pair_results(pairs)
    assert len(wrapped) == 3
    assert str(gone.getFirst()) not in {str(r.get_rid()) for r, _ in wrapped}
    assert [round(s, 4) for _, s in wrapped] == [
        round(float(p.getSecond()), 4) for p in pairs if p is not gone
    ]
