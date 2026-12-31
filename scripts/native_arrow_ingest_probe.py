"""Measure the cost of the native Arrow row fallback on Linux or macOS (#769).

uv run --no-project --with 'arcadedb[arrow,numpy]' python scripts/native_arrow_ingest_probe.py

A enables packed columns. B forces row JSON. Each pass gets a fresh process
and database. The inputs are identical, flat, and unindexed. This measures
the two routes, not the cost of adding nested metadata. Use --check for a
small untimed run. Each JSON line is one verified pass or a final summary.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch


def check_rows(db, ids, vectors, batch):
    import numpy as np

    order = np.argsort(ids)
    pos = 0
    result = db.query("sql", "SELECT ext, embedding FROM Reading ORDER BY ext")
    with result.to_arrow_reader(batch_size=batch) as reader:
        for chunk in reader:
            end = pos + chunk.num_rows
            indices = order[pos:end]
            actual = np.asarray(chunk.column("embedding").to_pylist(), dtype=np.float32)
            if (
                chunk.column("ext").to_pylist() != ids[indices].tolist()
                or actual.shape != (len(indices), vectors.shape[1])
                or actual.tobytes() != vectors[indices].tobytes()
            ):
                raise ValueError(f"mismatch after reopening at rows {pos}:{end}")
            pos = end
    if pos != len(ids):
        raise ValueError(f"expected {len(ids)} rows, got {pos}")


def load(db, ids, vectors, batch):
    import pyarrow as pa

    column = pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.reshape(-1)), vectors.shape[1]
    )
    table = pa.table({"ext": ids, "embedding": column})
    for start in range(0, len(ids), batch):
        slab = table.slice(start, batch)
        db.begin()
        try:
            count = db.insert_arrow("Reading", slab, batch_size=batch, parallel=False)
            if count != slab.num_rows or not db.is_transaction_active():
                raise RuntimeError("batch did not join the caller's transaction")
            db.commit()
        except BaseException:
            if db.is_transaction_active():
                db.rollback()
            raise


def one_pass(folder, arm, check):
    import resource

    import numpy as np
    import pyarrow as pa

    import arcadedb
    from arcadedb._native import bulk

    if arcadedb.__backend__ != "native":
        raise RuntimeError("use the native arcadedb wheel")
    rows, width, batch = (13, 8, 8) if check else (8192, 128, 1024)
    rng = np.random.default_rng(768)
    ids = rng.permutation(rows).astype(np.int64)
    vectors = rng.random((rows, width), dtype=np.float32)
    digest = hashlib.sha256(ids.tobytes() + vectors.tobytes()).hexdigest()
    filename = str(Path(folder) / "db")
    stats = dict(
        arm=arm,
        rows=rows,
        width=width,
        batch=batch,
        input_bytes=ids.nbytes + vectors.nbytes,
        affinity=(
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        sha256=digest,
        arrow=pa.__version__,
        numpy=np.__version__,
        wheel=arcadedb.__version__,
    )
    with arcadedb.create_database(filename) as db:
        db.command("sql", "CREATE DOCUMENT TYPE Reading")
        db.command("sql", "CREATE PROPERTY Reading.ext LONG")
        db.command("sql", "CREATE PROPERTY Reading.embedding ARRAY_OF_FLOATS")
        # Count crossings without retaining the payloads or copying the vectors.
        calls = {"A": 0, "B": 0}
        send, send_json = bulk._send, db._insert_rows_json

        def packed(database, name, columns, *args, **kwargs):
            if any(col.name == "embedding" and col.kind == "f" for col in columns):
                calls["A"] += 1
            return send(database, name, columns, *args, **kwargs)

        def as_json(*args, **kwargs):
            calls["B"] += 1
            return send_json(*args, **kwargs)

        with (
            patch.object(bulk, "_send", packed),
            patch.object(db, "_insert_rows_json", as_json),
        ):
            # The first conversion initializes PyArrow (and pandas, if installed).
            pa.array(vectors[:1, 0])
            import_module("pyarrow.compute")
            if not check:
                stats["start_ns"] = time.time_ns()
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
            load(db, ids, vectors, batch)
            if not check:
                elapsed = time.perf_counter_ns() - start
                stats["cpu_ms"] = (time.process_time_ns() - cpu) / 1e6
                stats["end_ns"] = time.time_ns()
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                stats["peak_rss_mib"] = peak / (
                    2**20 if sys.platform == "darwin" else 1024
                )
                stats["wall_ms"] = elapsed / 1e6
                stats["rows_s"] = rows * 1e9 / elapsed
        if (
            calls[arm] != (rows + batch - 1) // batch
            or sum(calls.values()) != calls[arm]
        ):
            raise RuntimeError(f"expected only {arm}, observed {calls}")
    with arcadedb.open_database(filename) as db:
        check_rows(db, ids, vectors, batch)
    stats["verified_rows"] = rows
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify both paths without timing"
    )
    parser.add_argument("--child", choices=("A", "B"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in {"linux", "darwin"}:
        parser.error("peak RSS measurement requires Linux or macOS")
    if args.child:
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            result = one_pass(folder, args.child, args.check)
        print(json.dumps(result), flush=True)
        return
    results = []
    for arm in ("AB" if args.check else "ABBA" * 3):
        bulk = "1" if arm == "A" else "0"
        env = dict(
            os.environ, ARCADEDB_NATIVE_BULK=bulk, ARCADEDB_NATIVE_INSERT_ROWS="1"
        )
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", arm]
        if args.check:
            cmd.append("--check")
        output = subprocess.check_output(cmd, env=env, text=True)
        result = json.loads(output.splitlines()[-1])
        if results and result["sha256"] != results[0]["sha256"]:
            raise ValueError("input changed between passes")
        results.append(result)
        print(json.dumps(result), flush=True)
    if not args.check:
        for arm in "AB":
            summary = {}
            for field in ("wall_ms", "cpu_ms", "peak_rss_mib", "rows_s"):
                values = [r[field] for r in results if r["arm"] == arm]
                summary[field] = dict(
                    median=median(values), low=min(values), high=max(values)
                )
            print(json.dumps(dict(arm=arm, summary=summary)))


if __name__ == "__main__":
    main()
