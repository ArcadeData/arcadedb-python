"""A ``find_nearest`` hit never pairs a distance with a record the search did not rank, on both wheels (#637).

A delete frees the RID of a ranked record and an insert takes it before the hit is read. The engine answered the new record's
properties next to the old record's distance. ArcadeData/arcadedb 9752381e9 (PR 14887) answers no record for that row, and the
wrappers drop it. The engine ranks and reads in one call, so the window cannot be opened from Python in a fixed order: a writer
thread deletes and inserts without pause while the main thread searches, and every hit read must hold the distance of its own vector.

Skipped until the engine of the build has that commit: 26.12.1 does not. The drop logic itself runs on every engine, without the
race: ``test_native_vector_hit_dropped.py`` (fake engine rows) and ``test_vector_hit_dropped_jvm.py`` (a deleted record).
"""

import threading
import time

import numpy as np
import pytest

DIM = 8
N_DOC = 120
ROUNDS = 150
FIXED_IN = (26, 12, 2)  # the first release after 26.12.1, which has not got 9752381e9


def _engine_version(db):
    raw = str(db.query("sql", "SELECT version() AS v").first().get("v"))
    parts = [
        int(p) if p.isdigit() else 0
        for p in raw.split()[0].split("-")[0].split(".")[:3]
    ]
    return tuple(parts + [0] * (3 - len(parts)))


@pytest.fixture
def race_db(temp_db):
    version = _engine_version(temp_db)
    if version < FIXED_IN:
        pytest.skip(
            f"engine {'.'.join(map(str, version))} lacks ArcadeData/arcadedb 9752381e9 (PR 14887)"
        )
    temp_db.command("sql", "CREATE VERTEX TYPE Doc BUCKETS 1")
    temp_db.command("sql", "CREATE PROPERTY Doc.id INTEGER")
    temp_db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
    rng = np.random.default_rng(3)
    vecs = rng.standard_normal((N_DOC, DIM)).astype(np.float32)
    with temp_db.transaction():
        for i in range(N_DOC):
            temp_db.command(
                "sql",
                "INSERT INTO Doc SET id = ?, embedding = ?",
                i,
                vecs[i].tolist(),
            )
    index = temp_db.create_vector_index(
        "Doc", "embedding", dimensions=DIM, id_property="id"
    )
    return temp_db, index, rng, vecs


def _cosine_distance(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.mark.parametrize("include_vector", [True, False])
def test_a_hit_whose_rid_was_reused_is_dropped(race_db, include_vector):
    db, index, rng, vecs = race_db
    known = dict(enumerate(vecs))
    stop = threading.Event()
    errors = []

    def churn():
        next_id = N_DOC
        victim = 0
        try:
            while not stop.is_set():
                with db.transaction():
                    db.command("sql", "DELETE FROM Doc WHERE id = ?", victim)
                    fresh = rng.standard_normal(DIM).astype(np.float32)
                    known[next_id] = (
                        fresh  # before the insert: a reader may see the record at once
                    )
                    db.command(
                        "sql",
                        "INSERT INTO Doc SET id = ?, embedding = ?",
                        next_id,
                        fresh.tolist(),
                    )
                victim = (victim + 1) % next_id if next_id < 10**6 else 0
                next_id += 1
        except Exception as e:  # noqa: BLE001 - reported by the main thread
            errors.append(e)

    writer = threading.Thread(target=churn, daemon=True)
    writer.start()
    query = np.random.default_rng(9).standard_normal(DIM).astype(np.float32)
    checked = 0
    try:
        for _ in range(ROUNDS):
            for record, distance in index.find_nearest(
                query, k=10, include_vector=include_vector
            ):
                # the id is the one of the ranking; the distance must be the one of that record's own vector
                vector = known[record.get("id")]
                assert distance == pytest.approx(
                    _cosine_distance(query, vector), abs=1e-2
                ), "a distance next to a record that is not the one ranked"
                checked += 1
            time.sleep(0)
    finally:
        stop.set()
        writer.join(30)
    assert not errors, errors
    assert checked > 0
