"""Compare embedded file imports on Linux or macOS (#774).

uv run --no-project --with 'arcadedb[arrow]' python scripts/file_import_probe.py csv --check
uv run --no-project --with 'arcadedb-jvm[arrow]' python scripts/file_import_probe.py parquet --check

Omit --check to time one format and size. CSV compares import_documents
(A) with typed PyArrow plus insert_arrow (B), one commit per file.
Parquet compares iter_batches (A) with reading the whole table (B),
both using insert_arrow and committing once per batch. File data is
warm. Measure parsing through commit and reader close, excluding setup
and verification. Peak process RSS includes setup.

Each ABBA block gives a ratio (B1 + B2) / (A1 + A2) of elapsed times.
Above one favors A. Alternate three blocks of each kind:
control (all A) and comparison. Extend the comparison by two full blocks
if the ratios straddle or touch one, or max/min exceeds 1.10. Retain all
passes. Control ratios measure order effects and are never subtracted.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

TYPES = {"ext": "LONG", "label": "STRING", "reading": "DOUBLE", "enabled": "BOOLEAN"}
SCHEMA = pa.schema(
    list(zip(TYPES, (pa.int64(), pa.string(), pa.float64(), pa.bool_()), strict=True))
)


def record(i, nullable):
    return {
        "ext": i,
        "label": None if nullable and i % 11 == 0 else f"café 東京, {i}",
        "reading": None if nullable and i % 7 == 0 else (i - 19) * 0.125,
        "enabled": i % 2 == 0,
    }


def generate(source, count, batch):
    if source.suffix == ".csv":
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(TYPES), lineterminator="\n")
            writer.writeheader()
            writer.writerows(record(i, False) for i in range(count))
    else:
        with pq.ParquetWriter(source, SCHEMA) as writer:
            for start in range(0, count, 2 * batch):
                rows = [
                    record(i, True) for i in range(start, min(start + 2 * batch, count))
                ]
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))


def load(db, source, arm, count, batch):
    def insert(data):
        with db.transaction():
            n = db.insert_arrow("Sample", data, batch_size=batch)
            if not db.is_transaction_active() or n != data.num_rows:
                raise RuntimeError("Unexpected transaction state or insert count")

    if source.suffix == ".csv":
        if arm == "A":
            result = db.import_documents(
                source,
                document_type="Sample",
                file_type="csv",
                parallel=1,
                wal=True,
                commit_every=count + 2,
            )
            if result.result != "OK":
                raise RuntimeError(result)
        else:
            insert(
                pc.read_csv(
                    source,
                    read_options=pc.ReadOptions(use_threads=False),
                    convert_options=pc.ConvertOptions(column_types=SCHEMA),
                )
            )
    else:
        with pq.ParquetFile(source, pre_buffer=False) as reader:
            if arm == "A":
                chunks = reader.iter_batches(batch_size=batch, use_threads=False)
            else:
                chunks = reader.read(use_threads=False).to_batches(max_chunksize=batch)
            remaining = count
            for chunk in chunks:
                if chunk.num_rows != min(batch, remaining):
                    raise RuntimeError("Mismatched Parquet commit boundary")
                insert(chunk)
                remaining -= chunk.num_rows
            if remaining:
                raise RuntimeError("Short Parquet read")


def verify(db, count, nullable):
    seen = bytearray(count)
    with db.query("sql", "SELECT ext, label, reading, enabled FROM Sample") as rows:
        for row in rows:
            i = row.get("ext")
            if type(i) is not int or not 0 <= i < count or seen[i]:
                raise ValueError(f"Unexpected or duplicate ID {i!r}")
            seen[i] = 1
            for name, value in record(i, nullable).items():
                actual = row.get(name)
                if type(actual) is not type(value) or actual != value:
                    raise ValueError((i, name, actual, value))
    if not all(seen):
        raise ValueError("Missing rows after reopen")


def child(source, arm, count, batch, check):
    import resource

    import numpy as np

    import arcadedb

    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        arm=arm,
        backend=arcadedb.__backend__,
        wheel=arcadedb.__version__,
        arrow=pa.__version__,
        numpy=np.__version__,
        rows=count,
        batch=batch,
        sha256=digest,
        size=source.stat().st_size,
        format=source.suffix[1:],
    )
    if hasattr(os, "sched_getaffinity"):
        result["affinity"] = sorted(os.sched_getaffinity(0))
    with TemporaryDirectory(dir=source.parent) as folder:
        path = str(Path(folder) / "db")
        with arcadedb.create_database(path) as db:
            db.command("sql", "CREATE DOCUMENT TYPE Sample")
            for key, typ in TYPES.items():
                db.command("sql", f"CREATE PROPERTY Sample.{key} {typ}")
            if not check:
                result["start_ns"] = time.time_ns()
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
            load(db, source, arm, count, batch)
            if not check:
                elapsed = time.perf_counter_ns() - start
                result.update(
                    cpu_ms=(time.process_time_ns() - cpu) / 1e6,
                    end_ns=time.time_ns(),
                    wall_ms=elapsed / 1e6,
                    rows_s=count * 1e9 / elapsed,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / (2**20 if sys.platform == "darwin" else 1024),
                )
            if db.is_transaction_active():
                raise RuntimeError("Import left a transaction open")
        with arcadedb.open_database(path) as db:
            verify(db, count, source.suffix == ".parquet")
    return dict(result, verified=count)


def compare(run):
    def block(number, control):
        times = []
        for slot in "ABBA":
            result = run("A" if control else slot)
            print(
                json.dumps(dict(result, control=control, block=number, slot=slot)),
                flush=True,
            )
            times.append(result["wall_ms"])
        a, b, c, d = times
        return (b + c) / (a + d)

    control_ratios = []
    ratios = []
    for i in range(1, 4):
        control_ratios.append(block(i, True))
        ratios.append(block(i, False))
    if min(ratios) <= 1 <= max(ratios) or max(ratios) > 1.1 * min(ratios):
        ratios.extend(block(i, False) for i in (4, 5))
    print(
        json.dumps(
            dict(
                control_ratios=control_ratios,
                elapsed_b_over_a=ratios,
                median=median(ratios),
                low=min(ratios),
                high=max(ratios),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("format", choices=("csv", "parquet"))
    parser.add_argument("--rows", type=int, choices=(2048, 32768, 65536), default=32768)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify both methods on 23 rows without timing",
    )
    parser.add_argument("--child", choices=("A", "B"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in {"linux", "darwin"}:
        parser.error("peak RSS requires Linux or macOS")
    count, batch = (23, 8) if args.check else (args.rows, 2048)
    filename = "sample." + args.format
    if args.child:
        result = child(Path(filename).resolve(), args.child, count, batch, args.check)
        with Path("result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream)
        return
    with TemporaryDirectory(dir=Path.cwd()) as home:
        source = Path(home) / filename
        generate(source, count, batch)
        baseline = {}

        def run(arm):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                args.format,
                "--rows",
                str(args.rows),
                "--child",
                arm,
            ]
            if args.check:
                cmd.append("--check")
            # The JVM can write diagnostics on stdout during shutdown.
            subprocess.run(cmd, check=True, cwd=home, stdout=sys.stderr)
            report = Path(home) / "result.json"
            result = json.loads(report.read_text(encoding="utf-8"))
            report.unlink()
            for key in ("sha256", "backend", "wheel", "arrow", "numpy", "affinity"):
                if baseline.setdefault(key, result.get(key)) != result.get(key):
                    raise RuntimeError(f"{key} changed between passes")
            return result

        if args.check:
            for arm in "AB":
                print(json.dumps(run(arm)), flush=True)
        else:
            compare(run)


if __name__ == "__main__":
    main()
