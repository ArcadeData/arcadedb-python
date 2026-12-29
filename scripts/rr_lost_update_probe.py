#!/usr/bin/env python3
"""The REPEATABLE_READ lost-update probe of docs/modules/ROOT/pages/how-to/concurrency.adoc (ArcadeData/arcadedb-python#638).

usage: rr_lost_update_probe.py OUT.json [--threads 8] [--ops 1500] [--counters 4] [--dup-keys 200] [--seed 1]

Run it in an environment that holds one wheel (`uv run --no-project --with <wheel> python scripts/rr_lost_update_probe.py ...`).
It makes a fresh database in a temporary directory and runs two phases, then writes ONE JSON file with every count.
Sizes must be positive. Exit 0 means all operations and ledger rows matched and only duplicate keys were rejected.
A failed check exits 1 after writing the counts, so the file still shows which phase failed.

Phase `counters` (the probe of the page): THREADS threads share one Database. An operation is one transaction that starts with
`BEGIN ISOLATION REPEATABLE_READ`, reads one counter with `SELECT n`, writes `n + 1` back with `UPDATE`, and inserts one ledger
row with a key that is unique to the operation (a UNIQUE index on `Ledger.k`), through the retry loop of the page (up to 60
attempts, random backoff up to 100 ms, retry only on the three Java exception names). The counter is chosen by a fixed
pseudo-random sequence per thread (seed and thread number). A lost update is an operation whose transaction committed but whose
increment is not in the final counters: `committed - sum(counters)`. The ledger must hold `committed` rows.

Phase `dupkey`: DUP_KEYS keys, each inserted by every thread in its own REPEATABLE_READ transaction (a UNIQUE index on
`Dup.k`). Exactly one insert per key can commit, and the others must fail on the key. The file counts, per error class, what the
loop saw: `DuplicatedKeyException` is not in the retry list, so the loop raises it at once; `ConcurrentModificationException` is
retried, and a retried insert then meets the committed key. `per_key_rows_ok` is True when every key has exactly one row.

The file also holds the engine version and build number read from the engine jar, the Python version and the wheel version.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import tempfile
import threading
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

import arcadedb

RETRYABLE = (
    "ConcurrentModificationException",
    "NeedRetryException",
    "LockTimeoutException",
)
SEEN = RETRYABLE + ("DuplicatedKeyException",)


def chain_names(error):
    """The names of SEEN found in an error and its cause chain."""
    names = set()
    while error is not None:
        text = f"{type(error).__name__}: {error}"
        names.update(n for n in SEEN if n in text)
        error = error.__cause__ or error.__context__
    return names


def is_retryable(error):
    return any(n in RETRYABLE for n in chain_names(error))


def run_repeatable_read(db, fn, stats, attempts=60):
    for attempt in range(attempts):
        try:
            db.command("sql", "BEGIN ISOLATION REPEATABLE_READ")
            try:
                result = fn()
                db.commit()
                return result
            except BaseException:
                if db.is_transaction_active():
                    db.rollback()
                raise
        except Exception as error:
            for name in chain_names(error):
                stats[name] += 1
            if not is_retryable(error):
                raise
            stats["retries"] += 1
            time.sleep(random.random() * min(0.1, 0.002 * 2 ** min(attempt, 6)))
    raise RuntimeError("retry budget exhausted")


def run_threads(n, target):
    results = [None] * n
    errors = []

    def runner(i):
        try:
            results[i] = target(i)
        except BaseException as error:  # noqa: BLE001 - reported in the file
            errors.append(f"{type(error).__name__}: {error}")

    threads = [threading.Thread(target=runner, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


def counters_phase(db, threads, ops, counters, seed):
    db.command("sql", "CREATE DOCUMENT TYPE Counter")
    db.command("sql", "CREATE PROPERTY Counter.id INTEGER")
    db.command("sql", "CREATE PROPERTY Counter.n INTEGER")
    db.command("sql", "CREATE DOCUMENT TYPE Ledger")
    db.command("sql", "CREATE PROPERTY Ledger.k STRING")
    db.command("sql", "CREATE INDEX ON Ledger (k) UNIQUE")
    with db.transaction():
        for i in range(counters):
            db.command("sql", "INSERT INTO Counter SET id = ?, n = 0", i)

    def worker(t):
        rng = random.Random(f"{seed}-{t}")
        stats = Counter()
        committed = given_up = 0
        for op in range(ops):
            cid = rng.randrange(counters)

            def fn():
                n = (
                    db.query("sql", "SELECT n FROM Counter WHERE id = ?", cid)
                    .first()
                    .get("n")
                )
                db.command("sql", "UPDATE Counter SET n = ? WHERE id = ?", n + 1, cid)
                db.command("sql", "INSERT INTO Ledger SET k = ?", f"{t}-{op}")

            try:
                run_repeatable_read(db, fn, stats)
                committed += 1
            except (
                Exception
            ):  # noqa: BLE001 - an operation that did not commit is counted, not hidden
                given_up += 1
        return {
            "committed": committed,
            "not_committed": given_up,
            "errors": dict(stats),
        }

    start = time.monotonic()
    results, errors = run_threads(threads, worker)
    seconds = time.monotonic() - start
    ok = [r for r in results if r]
    committed = sum(r["committed"] for r in ok)
    final = sum(row.get("n") for row in db.query("sql", "SELECT n FROM Counter"))
    ledger = db.query("sql", "SELECT count(*) AS c FROM Ledger").first().get("c")
    errs = Counter()
    for r in ok:
        errs.update(r["errors"])
    return {
        "threads": threads,
        "ops_per_thread": ops,
        "operations": threads * ops,
        "committed": committed,
        "not_committed": sum(r["not_committed"] for r in ok),
        "counters_sum": final,
        "ledger_rows": ledger,
        "lost_updates": committed - final,
        "ledger_matches_committed": ledger == committed,
        "errors_seen": dict(errs),
        "thread_errors": errors,
        "seconds": round(seconds, 1),
    }


def dupkey_phase(db, threads, keys, seed):
    db.command("sql", "CREATE DOCUMENT TYPE Dup")
    db.command("sql", "CREATE PROPERTY Dup.k INTEGER")
    db.command("sql", "CREATE INDEX ON Dup (k) UNIQUE")
    barrier = threading.Barrier(threads)

    def worker(t):
        rng = random.Random(f"dup-{seed}-{t}")
        stats = Counter()
        won = lost = other = 0
        for k in range(keys):
            try:
                barrier.wait(timeout=120)
            except threading.BrokenBarrierError:
                pass
            time.sleep(rng.random() * 0.001)
            try:
                run_repeatable_read(
                    db, lambda: db.command("sql", "INSERT INTO Dup SET k = ?", k), stats
                )
                won += 1
            except Exception as error:  # noqa: BLE001
                if "DuplicatedKeyException" in chain_names(error):
                    lost += 1
                else:
                    other += 1
                    stats["other:" + type(error).__name__] += 1
        return {
            "committed": won,
            "duplicate_key": lost,
            "other_error": other,
            "errors": dict(stats),
        }

    results, errors = run_threads(threads, worker)
    ok = [r for r in results if r]
    errs = Counter()
    for r in ok:
        errs.update(r["errors"])
    rows = db.query("sql", "SELECT k, count(*) AS c FROM Dup GROUP BY k")
    counts = [row.get("c") for row in rows]
    return {
        "threads": threads,
        "keys": keys,
        "inserts_attempted": threads * keys,
        "committed": sum(r["committed"] for r in ok),
        "duplicate_key_raised": sum(r["duplicate_key"] for r in ok),
        "other_error": sum(r["other_error"] for r in ok),
        "errors_seen": dict(errs),
        "distinct_keys_in_table": len(counts),
        "per_key_rows_ok": len(counts) == keys and all(c == 1 for c in counts),
        "thread_errors": errors,
    }


def engine_info():
    import jpype

    cls = jpype.JClass("com.arcadedb.Constants")
    return {"version": str(cls.getRawVersion()), "build": str(cls.getBuildNumber())}


def positive_size(value):
    size = int(value)
    if size < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return size


def passed(counters, dup):
    # A worker can fail before it reports any commits, making lost_updates zero.
    return (
        not counters["thread_errors"]
        and not counters["not_committed"]
        and counters["committed"] == counters["operations"]
        and counters["lost_updates"] == 0
        and counters["ledger_matches_committed"]
        and not dup["thread_errors"]
        and not dup["other_error"]
        and dup["committed"] == dup["keys"]
        and dup["duplicate_key_raised"] == dup["inserts_attempted"] - dup["keys"]
        and dup["per_key_rows_ok"]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--threads", type=positive_size, default=8)
    ap.add_argument("--ops", type=positive_size, default=1500)
    ap.add_argument("--counters", type=positive_size, default=4)
    ap.add_argument("--dup-keys", type=positive_size, default=200)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    dist = next(d for d in ("arcadedb-jvm", "arcadedb") if _installed(d))
    with tempfile.TemporaryDirectory() as tmp:
        with arcadedb.create_database(str(Path(tmp) / "rr")) as db:
            info = {
                "wheel": dist,
                "wheel_version": metadata.version(dist),
                "python": platform.python_version(),
                "engine": engine_info() if dist == "arcadedb-jvm" else None,
            }
            counters = counters_phase(
                db, args.threads, args.ops, args.counters, args.seed
            )
            dup = dupkey_phase(db, args.threads, args.dup_keys, args.seed)
    ok = passed(counters, dup)
    Path(args.out).write_text(
        json.dumps(
            {**info, "passed": ok, "counters": counters, "dupkey": dup}, indent=2
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "passed": ok,
                "lost_updates": counters["lost_updates"],
                "operations": counters["operations"],
            }
        )
    )
    return 0 if ok else 1


def _installed(name):
    try:
        metadata.distribution(name)
        return True
    except metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    sys.exit(main())
