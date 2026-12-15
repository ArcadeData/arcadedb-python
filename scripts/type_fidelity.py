#!/usr/bin/env python3
"""The type-fidelity matrix: one value, read through every path, written through every path, on either wheel (#453, #358, #369, #324).

usage:
    type_fidelity.py table    # print the descriptors of the installed wheel as JSON, for review

`Fid` is a document type with one row of every kind of value that has gone wrong in one form on one wheel: a DATE, a DATETIME with
milliseconds, a DECIMAL with a trailing zero, positive and negative infinity, and three float32 vectors (3, 128 and 768 values).
`describe` turns a value into a string that holds its Python type and its exact value, so two reads agree only when they have the
same value in the same form. The vectors are described by the Python container, the element type and a digest of the float64 value of
every element, so `0.1` and `0.10000000149011612` are two different vectors.

READ_PATHS read the row back through each path of the result API; `read_matrix(db)` returns `{(path, column): description}`. WRITE_PATHS
write the same row through each way to write, and `write_matrix` reads each back through `to_list()`. tests/test_type_fidelity.py holds
the expected description of every cell and the list of the cells where the two wheels differ today.
"""

from __future__ import annotations

import datetime
import decimal
import hashlib
import json
import sys

COLUMNS = ["d", "ts", "dec", "inf", "ninf", "v3", "v128", "v768"]
N_ROWS = 2

DAY = datetime.date(2026, 1, 2)
STAMP = datetime.datetime(2026, 1, 2, 3, 4, 5, 678000)
MONEY = decimal.Decimal("1.50")


def vector(size: int, seed: int):
    """A float32 vector whose values are not short in decimal text (so a shortest-text writer shows)."""
    import numpy as np

    return np.random.default_rng(seed).random(size).astype(np.float32)


def row(n: int) -> dict:
    """Row 0 holds the values; row 1 the same columns with other values, so a column is not constant."""
    if n == 0:
        return {
            "n": 0,
            "d": DAY,
            "ts": STAMP,
            "dec": MONEY,
            "inf": float("inf"),
            "ninf": float("-inf"),
            "v3": vector(3, 3),
            "v128": vector(128, 128),
            "v768": vector(768, 768),
        }
    return {
        "n": 1,
        "d": datetime.date(1999, 12, 31),
        "ts": datetime.datetime(1999, 12, 31, 23, 59, 59, 999000),
        "dec": decimal.Decimal("-0.01"),
        "inf": 1.5,
        "ninf": -2.5,
        "v3": vector(3, 4),
        "v128": vector(128, 129),
        "v768": vector(768, 769),
    }


def create_type(db, name: str = "Fid") -> None:
    db.command("sql", f"CREATE DOCUMENT TYPE {name}")
    for prop, kind in [
        ("n", "INTEGER"),
        ("d", "DATE"),
        ("ts", "DATETIME"),
        ("dec", "DECIMAL"),
        ("inf", "DOUBLE"),
        ("ninf", "DOUBLE"),
        ("v3", "ARRAY_OF_FLOATS"),
        ("v128", "ARRAY_OF_FLOATS"),
        ("v768", "ARRAY_OF_FLOATS"),
    ]:
        db.command("sql", f"CREATE PROPERTY {name}.{prop} {kind}")


def write_sql(db, name: str = "Fid") -> None:
    with db.transaction():
        for n in range(N_ROWS):
            r = row(n)
            db.command(
                "sql",
                f"INSERT INTO {name} SET n = ?, d = ?, ts = ?, dec = ?, inf = ?, ninf = ?, v3 = ?, v128 = ?, v768 = ?",
                *[r[c] for c in ["n"] + COLUMNS],
            )


def write_insert_many(db, name: str = "Fid") -> None:
    db.insert_many(name, [row(n) for n in range(N_ROWS)])


def _columns():
    import numpy as np

    rows = [row(n) for n in range(N_ROWS)]
    cols = {"n": np.array([r["n"] for r in rows], dtype=np.int64)}
    for c in COLUMNS:
        if c.startswith("v"):
            cols[c] = np.stack([r[c] for r in rows])
        else:
            cols[c] = [r[c] for r in rows]
    return cols


def write_insert_columns(db, name: str = "Fid") -> None:
    db.insert_columns(name, _columns())


def write_insert_arrow(db, name: str = "Fid") -> None:
    import pyarrow as pa

    rows = [row(n) for n in range(N_ROWS)]
    table = pa.table(
        {
            "n": pa.array([r["n"] for r in rows], pa.int64()),
            "d": pa.array([r["d"] for r in rows], pa.date32()),
            "ts": pa.array([r["ts"] for r in rows], pa.timestamp("ms")),
            "dec": pa.array([r["dec"] for r in rows], pa.decimal128(10, 2)),
            "inf": pa.array([r["inf"] for r in rows], pa.float64()),
            "ninf": pa.array([r["ninf"] for r in rows], pa.float64()),
            **{
                c: pa.FixedSizeListArray.from_arrays(
                    pa.array(sum((r[c].tolist() for r in rows), []), pa.float32()),
                    len(rows[0][c]),
                )
                for c in ("v3", "v128", "v768")
            },
        }
    )
    db.insert_arrow(name, table)


WRITE_PATHS = {
    "sql": write_sql,
    "insert_many": write_insert_many,
    "insert_columns": write_insert_columns,
    "insert_arrow": write_insert_arrow,
}


def _digest(values) -> str:
    import numpy as np

    return hashlib.sha1(
        np.asarray(values, dtype=np.float64).tobytes(), usedforsecurity=False
    ).hexdigest()[:10]


def describe(value) -> str:
    """The Python type and the exact value of `value`, as text."""
    import numpy as np

    if value is None:
        return "None"
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return f"ndarray[object]({', '.join(describe(v) for v in value.tolist())})"
        return f"ndarray[{value.dtype}]{value.shape}:{_digest(value.ravel())}"
    if isinstance(value, np.generic):
        # the repr of a numpy scalar differs between numpy 1 and 2 (`inf` and `np.float64(inf)`), so the value is described as text
        return f"numpy.{type(value).__name__}:{value.item()!r}"
    if isinstance(value, (list, tuple)):
        if (
            value
            and all(
                isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
                for v in value
            )
            and len(value) > 4
        ):
            kinds = sorted({type(v).__name__ for v in value})
            return f"{type(value).__name__}[{'|'.join(kinds)}]({len(value)}):{_digest(value)}"
        return f"{type(value).__name__}({', '.join(describe(v) for v in value)})"
    if isinstance(value, dict):
        return f"dict({', '.join(f'{k}: {describe(v)}' for k, v in value.items())})"
    if isinstance(value, datetime.datetime):
        return f"datetime:{value.isoformat()}"
    if isinstance(value, datetime.date):
        return f"date:{value.isoformat()}"
    if isinstance(value, decimal.Decimal):
        return f"Decimal:{value!r}"
    if isinstance(value, float):
        return f"float:{value!r}"
    if isinstance(value, (int, str, bool, bytes)):
        return f"{type(value).__name__}:{value!r}"
    if hasattr(value, "to_list") and hasattr(value, "dtype"):  # a polars Series
        return (
            f"Series[{value.dtype}]({', '.join(describe(v) for v in value.to_list())})"
        )
    return f"{type(value).__module__}.{type(value).__name__}:{value!r}"


def _json_value(text_or_value):
    return (
        json.loads(text_or_value) if isinstance(text_or_value, str) else text_or_value
    )


def _safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - an exception is the description
        return f"raises {type(exc).__name__}"


def _query(db, name="Fid"):
    return db.query(
        "sql",
        f"SELECT n, {', '.join(COLUMNS)} FROM {name} ORDER BY n",  # nosec B608 - fixed names of this module
    )


def _first_row_of_columns(per_column):
    return {c: per_column(c) for c in COLUMNS}


def read_iteration(db, name="Fid"):
    r = next(iter(_query(db, name)))
    return {c: describe(r.get(c)) for c in COLUMNS}


def read_to_dict(db, name="Fid"):
    r = next(iter(_query(db, name)))
    d = r.to_dict()
    return {c: describe(d[c]) for c in COLUMNS}


def read_to_list(db, name="Fid"):
    d = _query(db, name).to_list()[0]
    return {c: describe(d[c]) for c in COLUMNS}


def read_iter_dicts(db, name="Fid"):
    d = next(iter(_query(db, name).iter_dicts()))
    return {c: describe(d[c]) for c in COLUMNS}


def read_to_json(db, name="Fid"):
    text = next(iter(_query(db, name))).to_json()
    return {c: _safe(lambda c=c: describe(json.loads(text)[c])) for c in COLUMNS}


def read_to_json_list(db, name="Fid"):
    d = _query(db, name).to_json_list()[0]
    return {c: describe(d[c]) for c in COLUMNS}


def read_iter_json_batches(db, name="Fid"):
    batch = next(iter(_query(db, name).iter_json_batches()))
    d = batch[0]
    return {c: describe(d[c]) for c in COLUMNS}


def read_to_columns(db, name="Fid"):
    cols = _query(db, name).to_columns()
    return {
        c: describe(cols[c][0]) + f" | column {describe_column(cols[c])}"
        for c in COLUMNS
    }


def describe_column(col) -> str:
    import numpy as np

    if isinstance(col, np.ndarray):
        return f"ndarray[{col.dtype}]{col.shape}"
    return type(col).__name__


def read_to_arrow(db, name="Fid"):
    table = _query(db, name).to_arrow()
    return {
        c: f"{table.schema.field(c).type} | {describe(table[c][0].as_py())}"
        for c in COLUMNS
    }


def read_to_polars(db, name="Fid"):
    frame = _query(db, name).to_polars()
    return {c: f"{frame.schema[c]} | {describe(frame[c][0])}" for c in COLUMNS}


def read_to_dataframe(db, name="Fid"):
    frame = _query(db, name).to_dataframe()
    # the dtype is its kind only: the unit of a datetime64 column (ms or us) depends on the pandas version
    return {
        c: f"kind {frame[c].dtype.kind} | {describe(frame[c].iloc[0])}" for c in COLUMNS
    }


READ_PATHS = {
    "iteration": read_iteration,
    "to_dict": read_to_dict,
    "to_list": read_to_list,
    "iter_dicts": read_iter_dicts,
    "to_json": read_to_json,
    "to_json_list": read_to_json_list,
    "iter_json_batches": read_iter_json_batches,
    "to_columns": read_to_columns,
    "to_arrow": read_to_arrow,
    "to_polars": read_to_polars,
    "to_dataframe": read_to_dataframe,
}


def read_matrix(db, name="Fid") -> dict:
    """`{(path, column): description}` of the first row read through every read path."""
    out = {}
    for path, fn in READ_PATHS.items():
        try:
            described = fn(db, name)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - a path that raises is a result for every column
            described = {
                c: f"raises {type(exc).__name__}: {str(exc)[:80]}" for c in COLUMNS
            }
        for column in COLUMNS:
            out[(path, column)] = described[column]
    return out


# The engine range of ArcadeData/arcadedb-python#655 changed what four writes and conversions give back. `engine_cells(db)` runs each on
# the open database and describes what Python reads; tests/fixtures/type_fidelity_expected.json holds, for each cell, the description of an
# engine up to 26.12.1 (`before`) and of the engine after it (`now`). Both wheels give the same description for the same engine.
ENGINE_CELLS = (
    "list_map_datetime_second",  # arcadedb PR 15005
    "list_map_datetime",
    "list_map_datetime_micros",
    "update_list_element",  # PR 14990
    "update_map_value",
    "convert_date",  # PR 14890
    "binary_in_map_list",  # PR 14787
    "binary_in_map_bytes",
)


def _described(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - an exception is the description
        return f"raises {type(exc).__name__}"


def engine_cells(db) -> dict:
    """`{cell: description}` of the four engine conversions of ENGINE_CELLS; a failing statement is described by its error class."""
    out = {}
    stamp = datetime.datetime(2026, 1, 2, 3, 4, 5, 678901)
    for kind in ("DATETIME_SECOND", "DATETIME", "DATETIME_MICROS"):
        name = "EL" + kind.replace("_", "")
        db.command("sql", f"CREATE DOCUMENT TYPE {name}")
        db.command("sql", f"CREATE PROPERTY {name}.l LIST OF {kind}")
        db.command("sql", f"CREATE PROPERTY {name}.m MAP OF {kind}")
        with db.transaction():
            db.command(
                "sql", f"INSERT INTO {name} SET l = ?, m = ?", [stamp], {"k": stamp}
            )  # nosec B608
        row = db.query("sql", f"SELECT l, m FROM {name}").to_list()[0]  # nosec B608
        out[f"list_map_{kind.lower()}"] = (
            f"list {describe(row['l'])} map {describe(row['m'])}"
        )

    db.command("sql", "CREATE DOCUMENT TYPE ELUpdate")
    db.command("sql", "CREATE PROPERTY ELUpdate.l LIST OF INTEGER")
    db.command("sql", "CREATE PROPERTY ELUpdate.m MAP OF INTEGER")
    with db.transaction():
        db.command("sql", "INSERT INTO ELUpdate SET l = [1, 2], m = {'a': 1}")

    def update(statement, column):
        def run():
            with db.transaction():
                db.command("sql", statement)
            return describe(
                db.query("sql", "SELECT l, m FROM ELUpdate").to_list()[0][column]
            )

        return _described(run)

    out["update_list_element"] = update("UPDATE ELUpdate SET l[0] = '7'", "l")
    out["update_map_value"] = update("UPDATE ELUpdate SET m.a = '8'", "m")

    db.command("sql", "CREATE DOCUMENT TYPE ELDate")
    db.command("sql", "CREATE PROPERTY ELDate.d DATE")
    with db.transaction():
        db.command("sql", "INSERT INTO ELDate SET d = 1767312000000")
    out["convert_date"] = _described(
        lambda: describe(
            db.query("sql", "SELECT d.convert('date') AS c FROM ELDate").to_list()[0][
                "c"
            ]
        )
    )

    db.command("sql", "CREATE DOCUMENT TYPE ELBinary")
    db.command("sql", "CREATE PROPERTY ELBinary.k INTEGER")
    db.command("sql", "CREATE PROPERTY ELBinary.b BINARY")
    for key, value in (("list", [97, 98, 99]), ("bytes", b"abc")):

        def write(key=key, value=value):
            with db.transaction():
                db.command(
                    "sql",
                    "INSERT INTO ELBinary CONTENT :c",
                    {"c": {"k": len(key), "b": value}},
                )
            rows = db.query(
                "sql", "SELECT b FROM ELBinary WHERE k = ?", len(key)
            ).to_list()
            return describe(rows[0]["b"])

        out[f"binary_in_map_{key}"] = _described(write)
    return out


def main(argv: list[str]) -> int:
    import tempfile

    import arcadedb

    with tempfile.TemporaryDirectory() as tmp:
        db = arcadedb.create_database(f"{tmp}/db")
        try:
            create_type(db)
            write_sql(db)
            matrix = read_matrix(db)
            writes = {}
            for path, fn in WRITE_PATHS.items():
                create_type(db, f"W_{path}")
                try:
                    fn(db, f"W_{path}")
                    writes[path] = read_to_list(db, f"W_{path}")
                except Exception as exc:  # noqa: BLE001
                    writes[path] = {
                        c: f"raises {type(exc).__name__}: {str(exc)[:80]}"
                        for c in COLUMNS
                    }
            engine = engine_cells(db)
        finally:
            db.close()
    json.dump(
        {
            "backend": arcadedb.__backend__,
            "read": {f"{p}|{c}": v for (p, c), v in matrix.items()},
            "write": writes,
            "engine": engine,
        },
        sys.stdout,
        indent=1,
        sort_keys=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
