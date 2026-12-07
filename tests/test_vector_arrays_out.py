"""A vector search reads out as arrays, with no per-row Python object (ArcadeData/arcadedb-python#306, item 3).

A search is ``SELECT ... FROM (SELECT expand(vectorNeighbors(...)))``, so its result reads like any other result: ``to_columns()`` gives
one numpy array per column, the ids and the distances of the hits, and a 2-D matrix of queries is a loop of one call per row with
the row as the parameter. The test pins that this path gives the same hits as ``find_nearest``, on both wheels, so that a document can
point agent code at it instead of at a new call. It uses no Java object.
"""

import math
import random

import numpy as np

DIM = 8
N = 200
K = 5
EF_SEARCH = (
    400  # as large as the corpus, so the walk is exact and the two paths must agree
)


def _vec(i):
    rnd = random.Random(i)  # nosec B311 - deterministic test corpus, not security
    v = [rnd.uniform(-1.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return np.asarray([x / norm for x in v], dtype=np.float32)


def _corpus(db):
    db.command("sql", "CREATE VERTEX TYPE Doc")
    db.command("sql", "CREATE PROPERTY Doc.vid INTEGER")
    db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
    with db.transaction():
        for i in range(N):
            db.command("sql", "INSERT INTO Doc SET vid = ?, embedding = ?", i, _vec(i))
    return db.create_vector_index("Doc", "embedding", dimensions=DIM)


def test_a_matrix_of_queries_reads_out_as_arrays_and_matches_find_nearest(temp_db):
    index = _corpus(temp_db)
    wanted = [3, 41, 77, 120, 199]
    queries = np.stack([_vec(i) for i in wanted])  # one 2-D float32 matrix
    assert queries.shape == (len(wanted), DIM) and queries.dtype == np.float32

    for row, i in zip(queries, wanted):
        cols = temp_db.query(
            "sql",
            "SELECT vid, distance FROM "
            "(SELECT expand(vectorNeighbors('Doc[embedding]', ?, ?, ?)))",
            row,
            K,
            EF_SEARCH,
        ).to_columns()
        ids, distances = cols["vid"], cols["distance"]
        assert isinstance(ids, np.ndarray) and isinstance(distances, np.ndarray)
        assert ids.shape == (K,) and distances.shape == (K,)
        assert ids.dtype.kind in "iu" and distances.dtype.kind == "f"
        assert int(ids[0]) == i  # a vector is its own nearest neighbour, at distance 0
        assert abs(float(distances[0])) < 1e-4
        assert np.all(np.diff(np.sort(distances)) >= 0)

        hits = index.find_nearest(row, k=K, ef_search=EF_SEARCH)
        assert sorted(int(x) for x in ids) == sorted(r.get("vid") for r, _ in hits)
        found = sorted(float(d) for _, d in hits)
        assert np.allclose(np.sort(distances), found, atol=1e-4)
