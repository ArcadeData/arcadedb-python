"""The vector index answers correctly, on both wheels (ArcadeData/arcadedb-python#306, #355, #359).

The three issues hold timing studies of the vector index. Each needs the same fact first, that the index is right, and a timing of a wrong
answer is worth nothing. This file times nothing. It pins four things:

- recall@10 of ``find_nearest`` against brute force in numpy on 20,000 vectors of 96 dimensions, with the defaults of
  ``create_vector_index``;
- the same top 10 for every query before the database is closed and after it is reopened (the first search then loads the stored graph),
  and on a second pass over the same queries;
- read-your-writes under asyncio at 1,000 inserts: every vector a task committed is the nearest neighbour of itself in the next call, from
  the same task and from another task, while the graph rebuilds several times;
- (not here, in ``scripts/vector_parity.py compare`` and ``.github/workflows/vector-parity.yml``) the two wheels give the same answers.

The corpus, the queries and the checks are those of ``scripts/vector_parity.py``, so this tier and the nightly cross-wheel comparison share one
definition. The file has no Java object and no branch on ``arcadedb.__backend__``: it runs on the JVM wheel and on the native wheel.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

import arcadedb
from arcadedb.aio import AsyncDatabase

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "vector_parity", ROOT / "scripts" / "vector_parity.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["vector_parity"] = module
    spec.loader.exec_module(module)
    return module


vp = _load()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One build, search, close, reopen and search of the fixed corpus, shared by the tests below."""
    return vp.run(str(tmp_path_factory.mktemp("vector_parity") / "result.json"))


def test_recall_at_10_against_brute_force(run):
    assert (
        run["recall"] >= vp.RECALL_FLOOR
    ), f"recall@{vp.K} {run['recall']:.3f} on {vp.N} x {vp.DIM}, floor {vp.RECALL_FLOOR}"
    assert all(len(ids) == vp.K and len(set(ids)) == vp.K for ids in run["ids"])


def test_a_second_pass_over_the_same_queries_gives_the_same_top_10(run):
    assert run["ids_second_pass"] == run["ids"]


def test_the_top_10_is_the_same_after_close_and_reopen(run):
    changed = [
        i for i, (a, b) in enumerate(zip(run["ids"], run["ids_after_reopen"])) if a != b
    ]
    assert (
        changed == []
    ), f"the top {vp.K} of queries {changed[:10]} changed after close and reopen"
    assert run["recall_after_reopen"] == run["recall"]
    for before, after in zip(run["distances"], run["distances_after_reopen"]):
        assert np.allclose(before, after, rtol=1e-4, atol=1e-4)


def test_the_checks_of_the_nightly_comparison_hold_for_this_wheel(run):
    assert vp.check_run(run) == []


def test_parity_reports_recall_and_mismatch_together(run, capsys):
    reversed_ids = run["ids"][::-1]
    poor = dict(
        run,
        backend="native",
        ids=reversed_ids,
        ids_second_pass=reversed_ids,
        ids_after_reopen=reversed_ids,
        recall=0.9,
        recall_after_reopen=0.9,
    )
    problems = vp.compare(poor, dict(run, backend="jvm"), summary=True)
    assert any(p.startswith("native: recall") for p in problems)
    assert any("answers differ" in p for p in problems)
    assert "against jvm" in capsys.readouterr().out


def test_parity_requires_one_run_of_each_backend(run):
    assert vp.compare(run, run)
    assert vp.compare(dict(run, backend="jvm"), dict(run, backend="native")) == []


@pytest.mark.parametrize(
    "field",
    [
        "ids",
        "ids_second_pass",
        "ids_after_reopen",
        "distances",
        "distances_after_reopen",
    ],
)
def test_parity_rejects_missing_queries_and_short_rows(run, field):
    rows = run[field]
    for incomplete in (rows[:-1], [*rows[:-1], rows[-1][:-1]]):
        assert vp.check_run({**run, field: incomplete})


def test_parity_rejects_invalid_values(run):
    ids = run["ids"]
    for bad in (ids[0][1], -1, vp.N, True):
        damaged = [[bad, *ids[0][1:]], *ids[1:]]
        assert vp.check_run(
            dict(run, ids=damaged, ids_second_pass=damaged, ids_after_reopen=damaged)
        )
    for bad in (float("nan"), float("inf"), -1):
        distances = run["distances"]
        damaged = [[bad, *distances[0][1:]], *distances[1:]]
        assert vp.check_run(
            dict(run, distances=damaged, distances_after_reopen=damaged)
        )
        assert vp.check_run(dict(run, recall=bad, recall_after_reopen=bad))
    assert vp.check_run(dict(run, recall_after_reopen=run["recall"] - 0.001))


# --- read-your-writes at 1,000 inserts, through the asyncio facade -----------------------------------------------------------------

DIM = 8
BASE = 500
WRITERS = 4
PER_WRITER = 250
TOTAL = (
    WRITERS * PER_WRITER
)  # 1,000 inserts; the rebuild threshold is 20 percent of the graph, so the graph is rebuilt several times
READERS = 3
EF_SEARCH = (
    BASE + TOTAL + 100
)  # as large as the corpus: a miss cannot be the approximate walk of a large graph


def _vec(i):
    rnd = random.Random(i)  # nosec B311 - deterministic test corpus, not security
    v = [rnd.uniform(-1.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return np.asarray([x / norm for x in v], dtype=np.float32)


def _write(db, i):
    db.command("sql", "INSERT INTO Doc SET vid = ?, embedding = ?", i, _vec(i))


@contextlib.contextmanager
def _corpus(path):
    db = arcadedb.create_database(str(path))
    try:
        db.command("sql", "CREATE VERTEX TYPE Doc")
        db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
        with db.transaction():
            for i in range(BASE):
                _write(db, i)
        yield db, db.create_vector_index("Doc", "embedding", dimensions=DIM)
    finally:
        db.drop()


async def _insert(adb, db, i):
    await adb.run_in_transaction(lambda: _write(db, i), retries=60)


async def _nearest_ids(adb, index, i):
    hits = await adb.find_nearest(index, _vec(i), k=5, ef_search=EF_SEARCH)
    return [record.get("vid") for record, _distance in hits]


def _count(db):
    return db.query("sql", "SELECT count(*) AS n FROM Doc").first().get("n")


def _run(tmp_path, name, body):
    """`body(db, index)` on a fresh corpus."""
    with _corpus(tmp_path / name) as (db, index):
        body(db, index)


def test_1000_inserts_a_task_finds_the_vector_it_committed_in_the_call_before(
    tmp_path,
):
    def body(db, index):
        missed = []

        async def agent(adb, n):
            for step in range(PER_WRITER):
                i = BASE + n * PER_WRITER + step
                await _insert(adb, db, i)
                ids = await _nearest_ids(adb, index, i)
                if ids[:1] != [i]:
                    missed.append((i, ids))

        async def main():
            async with AsyncDatabase(db, max_workers=8) as adb:
                await asyncio.gather(*(agent(adb, n) for n in range(WRITERS)))

        asyncio.run(main())
        assert (
            missed == []
        ), f"{len(missed)} of {TOTAL} committed vectors were not found by the next search: {missed[:5]}"
        assert _count(db) == BASE + TOTAL

    _run(tmp_path, "task_reads_own_write", body)


def test_1000_inserts_another_task_finds_the_vector_once_the_writer_has_committed_it(
    tmp_path,
):
    def body(db, index):
        missed = []

        async def writer(adb, queue):
            for step in range(TOTAL):
                i = BASE + step
                await _insert(adb, db, i)
                await queue.put(i)  # announced only after the commit returned
            for _ in range(READERS):
                await queue.put(None)

        async def reader(adb, queue):
            while (i := await queue.get()) is not None:
                ids = await _nearest_ids(adb, index, i)
                if ids[:1] != [i]:
                    missed.append((i, ids))

        async def main():
            async with AsyncDatabase(db, max_workers=8) as adb:
                queue = asyncio.Queue()
                await asyncio.gather(
                    writer(adb, queue), *(reader(adb, queue) for _ in range(READERS))
                )

        asyncio.run(main())
        assert (
            missed == []
        ), f"{len(missed)} of {TOTAL} committed vectors were not found by another task: {missed[:5]}"
        assert _count(db) == BASE + TOTAL

    _run(tmp_path, "other_task_reads_write", body)


def test_the_nightly_comparison_is_reported_when_it_is_red():
    workflows = ROOT / ".github" / "workflows"
    parity = (workflows / "vector-parity.yml").read_text(encoding="utf-8")
    name = next(
        line.split(": ", 1)[1]
        for line in parity.splitlines()
        if line.startswith("name: ")
    )
    report = (workflows / "report-red-main.yml").read_text(encoding="utf-8")
    assert f'\n      - "{name}"\n' in report
    assert "schedule:" in parity and "pull_request" not in parity
