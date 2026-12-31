#!/usr/bin/env python3
"""Vector search correctness on one fixed corpus: exact recall, the same top 10 after a reopen, and the same answers on both wheels.

usage:
    vector_parity.py run OUT.json     # with the wheel under test installed (arcadedb or arcadedb-jvm)
    vector_parity.py compare A.json B.json

Issues ArcadeData/arcadedb-python#306, #355 and #359 each hold a timing study of the vector index, and each needs the same fact
first: the index answers correctly. This file checks only that, and times nothing. The corpus is 20,000 vectors of 96 dimensions (50
Gaussian clusters, seeded, written with `insert_columns`) and 100 queries (a stored vector plus noise). The truth is brute force: the
exact 10 nearest neighbours by Euclidean distance in numpy.

`run` builds the index with the defaults of `create_vector_index` (euclidean, INT8, beam width 100), searches with `find_nearest`
(k = 10), closes the database, reopens it (the first search loads the stored graph), and searches again. It writes the ids of every
answer and the recall to OUT.json. `compare` reads the files of two wheels. The answers must be equal id for id when both wheels run
the same engine (the same `engine` string in the files); when the engines differ, the mean overlap of the two answers must be at least
OVERLAP_BETWEEN_ENGINES and no query may share fewer than MIN_SHARED of its 10 ids. Both files must pass the recall and reopen checks
of `check_run`. The tests in tests/test_vector_correctness.py use the same functions, so the PR tier and the nightly run share one
definition.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

N, DIM, QUERIES, K = 20_000, 96, 100, 10
SEED = 20261207
RECALL_FLOOR = 0.95  # measured 0.975 on both wheels (euclidean, defaults)
OVERLAP_BETWEEN_ENGINES = 0.98
MIN_SHARED = 8


def make_corpus():
    """(data, queries, exact) for the fixed corpus; `exact[i]` is the brute-force top-10 ids of query i, nearest first."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    centers = rng.normal(size=(50, DIM)).astype(np.float32) * 3
    data = (
        centers[rng.integers(0, 50, N)] + rng.normal(size=(N, DIM)).astype(np.float32)
    ).astype(np.float32)
    picks = rng.integers(0, N, QUERIES)
    queries = (
        data[picks] + 0.5 * rng.normal(size=(QUERIES, DIM)).astype(np.float32)
    ).astype(np.float32)
    d2 = (queries.astype(np.float64) ** 2).sum(1)[:, None] - 2 * queries.astype(
        np.float64
    ) @ data.astype(np.float64).T
    d2 += (data.astype(np.float64) ** 2).sum(1)[None, :]
    exact = np.argsort(d2, axis=1, kind="stable")[:, :K]
    return data, queries, exact


def build(path: str, data):
    import numpy as np

    import arcadedb

    db = arcadedb.create_database(path)
    db.command("sql", "CREATE VERTEX TYPE Doc")
    db.command("sql", "CREATE PROPERTY Doc.vid INTEGER")
    db.command("sql", "CREATE PROPERTY Doc.embedding ARRAY_OF_FLOATS")
    db.insert_columns(
        "Doc", {"vid": np.arange(len(data), dtype=np.int64), "embedding": data}
    )
    index = db.create_vector_index(
        "Doc",
        "embedding",
        dimensions=DIM,
        id_property="vid",
        distance_function="euclidean",
    )
    return db, index


def search_all(index, queries):
    """The ids and the distances of every answer, nearest first."""
    ids, distances = [], []
    for query in queries:
        hits = index.find_nearest(query, k=K)
        ids.append([int(record.get("vid")) for record, _ in hits])
        distances.append([float(distance) for _, distance in hits])
    return ids, distances


def recall(ids, exact) -> float:
    return sum(len(set(got) & set(want.tolist())) for got, want in zip(ids, exact)) / (
        len(ids) * K
    )


def run(out: str) -> dict:
    import arcadedb

    data, queries, exact = make_corpus()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "db")
        db, index = build(path, data)
        engine = str(db.query("sql", "SELECT version() AS v").first().get("v"))
        before_ids, before_dist = search_all(index, queries)
        again_ids, _ = search_all(index, queries)
        db.close()
        db = arcadedb.open_database(path)
        try:
            after_ids, after_dist = search_all(
                db.schema.get_vector_index("Doc", "embedding"), queries
            )
        finally:
            db.close()
    result = {
        "backend": arcadedb.__backend__,
        "version": arcadedb.__version__,
        "engine": engine,
        "recall": recall(before_ids, exact),
        "recall_after_reopen": recall(after_ids, exact),
        "ids": before_ids,
        "ids_second_pass": again_ids,
        "ids_after_reopen": after_ids,
        "distances": before_dist,
        "distances_after_reopen": after_dist,
    }
    Path(out).write_text(json.dumps(result), encoding="utf-8")
    return result


def check_run(result: dict) -> list[str]:
    """The reasons a single wheel's run is wrong (empty when it is right)."""
    return _input_problems(result) or _answer_problems(result)


def _input_problems(result: dict) -> list[str]:
    if not isinstance(result, dict) or result.get("backend") not in ("native", "jvm"):
        return ["expected a native or JVM wheel result"]
    if not isinstance(result.get("engine"), str) or not result["engine"].strip():
        return ["missing engine version"]
    for field in (
        "ids",
        "ids_second_pass",
        "ids_after_reopen",
        "distances",
        "distances_after_reopen",
    ):
        rows = result.get(field)
        if not isinstance(rows, list) or len(rows) != QUERIES:
            return [f"{field}: expected {QUERIES} queries"]
        for i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != K:
                return [f"{field} at query {i}: expected {K} hits"]
            if field.startswith("ids"):
                if (
                    any(type(x) is not int or not 0 <= x < N for x in row)
                    or len(set(row)) != K
                ):
                    return [f"{field} at query {i}: expected {K} distinct corpus ids"]
            elif any(
                type(x) not in (int, float) or not 0 <= x <= sys.float_info.max
                for x in row
            ):
                return [f"{field} at query {i}: expected finite nonnegative distances"]

    for field in ("recall", "recall_after_reopen"):
        value = result.get(field)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return [f"{field}: expected a number between 0 and 1"]

    return []


def _answer_problems(result: dict) -> list[str]:
    problems = []
    if result["recall_after_reopen"] != result["recall"]:
        problems.append("recall changed after close and reopen")
    if result["recall"] < RECALL_FLOOR:
        problems.append(f"recall@{K} is {result['recall']:.3f}, below {RECALL_FLOOR}")
    if result["ids_second_pass"] != result["ids"]:
        problems.append("a second pass over the same queries returned other ids")
    if result["ids_after_reopen"] != result["ids"]:
        changed = sum(a != b for a, b in zip(result["ids"], result["ids_after_reopen"]))
        problems.append(
            f"the top {K} of {changed} of {len(result['ids'])} queries changed after close and reopen"
        )
    for a, b in zip(result["distances"], result["distances_after_reopen"]):
        if any(abs(x - y) > 1e-4 * max(1.0, abs(x)) for x, y in zip(a, b)):
            problems.append("a distance changed after close and reopen")
            break
    return problems


def compare(a: dict, b: dict, *, summary: bool = False) -> list[str]:
    problems = []
    for i, result in enumerate((a, b), 1):
        name = result.get("backend") if isinstance(result, dict) else None
        label = name if name in ("native", "jvm") else f"result {i}"
        problems.extend(f"{label}: {p}" for p in _input_problems(result))
    if problems:
        return problems
    if a["backend"] == b["backend"]:
        return ["expected one native and one JVM result"]
    if summary:
        equal = sum(x == y for x, y in zip(a["ids"], b["ids"]))
        print(
            f"{a['backend']} {a['engine']} against {b['backend']} {b['engine']}: "
            f"{equal} of {len(a['ids'])} answers equal, recall {a['recall']:.3f} and {b['recall']:.3f}"
        )
    problems = [f"{r['backend']}: {p}" for r in (a, b) for p in _answer_problems(r)]
    shared = [len(set(x) & set(y)) for x, y in zip(a["ids"], b["ids"])]
    if a["engine"] == b["engine"]:
        different = sum(x != y for x, y in zip(a["ids"], b["ids"]))
        if different:
            problems.append(
                f"same engine {a['engine']}, but {different} of {len(shared)} answers differ between the wheels"
            )
    else:
        mean = sum(shared) / (len(shared) * K)
        if mean < OVERLAP_BETWEEN_ENGINES:
            problems.append(
                f"engines {a['engine']} and {b['engine']}: mean overlap {mean:.3f}, below {OVERLAP_BETWEEN_ENGINES}"
            )
        if min(shared) < MIN_SHARED:
            problems.append(
                f"engines {a['engine']} and {b['engine']}: one answer shares only {min(shared)} of {K} ids"
            )
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run").add_argument("out")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run(args.out)
        problems = check_run(result)
        # a JVM log line may end without a newline: start on a line of our own
        print(
            f"\n{result['backend']} {result['version']}: recall@{K} {result['recall']:.3f}, after reopen {result['recall_after_reopen']:.3f}"
        )
    else:
        a = json.loads(Path(args.a).read_text(encoding="utf-8"))
        b = json.loads(Path(args.b).read_text(encoding="utf-8"))
        problems = compare(a, b, summary=True)
    for problem in problems:
        print("FAIL:", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
