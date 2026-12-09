"""One fresh process, one engine, one small workload: the memory it holds, in bytes (ArcadeData/arcadedb-python#346).

usage: footprint_probe.py ENGINE SCENARIO DIR

ENGINE    python | sqlite | duckdb | arcadedb   (arcadedb is whichever wheel the environment holds, `arcadedb` or `arcadedb-jvm`)
SCENARIO  empty    a new database with the table, nothing in it
          rows1k   1,000 rows of an integer key and a 100 byte string, one transaction
          rows10k  10,000 rows of the same shape, one transaction
          arrow96  20,000 rows of an integer key and a 96-wide float32 vector column, loaded as one Arrow table in two batches
DIR       an empty directory for the database

Prints one JSON line: the process memory in kB from /proc/self/status when the script starts, and at the end (VmHWM is the peak,
VmRSS the resident set, RssAnon the anonymous part, RssFile the file-backed part), the size in bytes of the mapped libarcadedb.so
(0 when none is mapped: the JVM build, other engines), the row count the engine reports, and the row count it must report. Measures
bytes only: nothing here is timed, and a run whose row count is wrong is rejected by scripts/footprint_guard.py.
Linux only (/proc).
"""

from __future__ import annotations

import json
import sys

ROWS = {"empty": 0, "rows1k": 1_000, "rows10k": 10_000, "arrow96": 20_000}
PAYLOAD = "x" * 100
DIM = 96
ARROW_BATCH = 10_000


def status() -> dict[str, int]:
    out: dict[str, int] = {}
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
                out[key] = int(value.split()[0])
    return out


def lib_bytes() -> int:
    """Size of the mapped libarcadedb.so (the native wheel), 0 when the process maps none."""
    import os

    with open("/proc/self/maps", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").partition("/")[2]
            if p and p.endswith("/libarcadedb.so"):
                return os.stat("/" + p).st_size
    return 0


def vectors(n: int):
    """The same float32 matrix on every engine (a fixed seed), n rows of DIM values."""
    import numpy as np

    return np.random.default_rng(7).random((n, DIM), dtype=np.float32)


def arrow_table(n: int):
    import numpy as np
    import pyarrow as pa

    flat = pa.array(vectors(n).reshape(-1))
    return pa.table(
        {
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "vec": pa.FixedSizeListArray.from_arrays(flat, DIM),
        }
    )


def run_python(scenario: str, path: str) -> int:
    if scenario == "arrow96":
        arrow_table(ROWS[scenario])
    return 0


def run_sqlite(scenario: str, path: str) -> int:
    import sqlite3

    n = ROWS[scenario]
    con = sqlite3.connect(path + "/t.sqlite")
    if scenario == "arrow96":
        con.execute("create table t(id integer primary key, vec blob)")
        mat = vectors(n)
        con.executemany(
            "insert into t values(?, ?)", ((i, mat[i].tobytes()) for i in range(n))
        )
    else:
        con.execute("create table t(id integer primary key, v text)")
        con.executemany("insert into t values(?, ?)", ((i, PAYLOAD) for i in range(n)))
    con.commit()
    rows = con.execute("select count(*) from t").fetchone()[0]
    con.close()
    return rows


def run_duckdb(scenario: str, path: str) -> int:
    import duckdb

    n = ROWS[scenario]
    con = duckdb.connect(path + "/t.duckdb")
    if scenario == "arrow96":
        con.register("tbl", arrow_table(n))
        con.execute(f"create table t(id bigint primary key, vec float[{DIM}])")
        con.execute("insert into t select id, vec from tbl")
    else:
        con.execute("create table t(id integer primary key, v varchar)")
        if n:
            con.execute("insert into t select i, ? from range(?) r(i)", (PAYLOAD, n))
    rows = con.execute("select count(*) from t").fetchone()[0]
    con.close()
    return rows


def run_arcadedb(scenario: str, path: str) -> int:
    import arcadedb

    n = ROWS[scenario]
    db = arcadedb.create_database(path + "/adb")
    try:
        if scenario == "arrow96":
            db.command("sql", "CREATE VERTEX TYPE T")
            db.command("sql", "CREATE PROPERTY T.id LONG")
            db.command("sql", "CREATE PROPERTY T.vec ARRAY_OF_FLOATS")
            db.insert_arrow("T", arrow_table(n), batch_size=ARROW_BATCH)
        else:
            db.command("sql", "CREATE VERTEX TYPE T")
            db.command("sql", "CREATE PROPERTY T.id INTEGER")
            db.command("sql", "CREATE INDEX ON T (id) UNIQUE")
            if n:
                with db.transaction():
                    for i in range(n):
                        db.command("sql", "INSERT INTO T SET id = ?, v = ?", i, PAYLOAD)
        return db.query("sql", "SELECT count(*) AS n FROM T").to_list()[0]["n"]
    finally:
        db.close()


ENGINES = {
    "python": run_python,
    "sqlite": run_sqlite,
    "duckdb": run_duckdb,
    "arcadedb": run_arcadedb,
}


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] not in ENGINES or argv[2] not in ROWS:
        print(__doc__, file=sys.stderr)
        return 2
    engine, scenario, path = argv[1], argv[2], argv[3]
    start = status()
    rows = ENGINES[engine](scenario, path)
    end = status()
    expect = 0 if engine == "python" else ROWS[scenario]
    # a newline first: the engine's own log line may not end with one
    print(
        "\n"
        + json.dumps(
            {
                "engine": engine,
                "scenario": scenario,
                "rows": rows,
                "expect_rows": expect,
                "start_kb": start,
                "end_kb": end,
                "lib_bytes": lib_bytes(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
