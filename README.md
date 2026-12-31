# ArcadeDB Python

[![PyPI arcadedb](https://img.shields.io/pypi/v/arcadedb?label=arcadedb)](https://pypi.org/project/arcadedb/)
[![PyPI arcadedb-jvm](https://img.shields.io/pypi/v/arcadedb-jvm?label=arcadedb-jvm)](https://pypi.org/project/arcadedb-jvm/)
[![Tests JVM](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-jvm.yml/badge.svg)](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-jvm.yml)
[![Tests native](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-native.yml/badge.svg)](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-native.yml)
[![Examples](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-python-examples.yml/badge.svg)](https://github.com/ArcadeData/arcadedb-python/actions/workflows/test-python-examples.yml)

Run [ArcadeDB](https://arcadedb.com) in your Python process. Query documents, graphs, vectors, key/value data, and time series with SQL or openCypher. Both `arcadedb` and `arcadedb-jvm` import as `arcadedb`. The bindings are in beta.

## Install

Choose **one** package per environment. Both support Python 3.11 to 3.15 on Linux x86-64 and ARM64, macOS Apple Silicon, and Windows x86-64.

| Package                                                | Install               | Use it for                                                                |
| ------------------------------------------------------ | --------------------- | ------------------------------------------------------------------------- |
| [Native](https://pypi.org/project/arcadedb/) (default) | `uv add arcadedb`     | Scripts, notebooks, and applications that need fast startup without a JVM |
| [JVM](https://pypi.org/project/arcadedb-jvm/)          | `uv add arcadedb-jvm` | Long-running workloads, Java APIs, or JVM tuning. Java 25 is bundled      |

See [Which package?](https://docs.arcadedb.com/arcadedb-python/which-package.html) for the trade-offs. To connect to a running server, use an [HTTP or gRPC driver](https://github.com/ArcadeData/arcadedb-drivers).

## Quick start

```python
import arcadedb

with arcadedb.create_database("./mydb") as db:
    db.command("sql", "CREATE DOCUMENT TYPE Person")
    db.command("sql", "CREATE PROPERTY Person.name STRING")
    db.command("sql", "CREATE PROPERTY Person.age INTEGER")

    # A statement outside a transaction commits by itself
    db.command("sql", "INSERT INTO Person SET name = ?, age = ?", "Alice", 30)

    for record in db.query("sql", "SELECT FROM Person WHERE age > 25"):
        print(f"Name: {record.get('name')}")
```

Run this in a fresh directory. It prints `Name: Alice`. Use `arcadedb.open_database("./mydb")` to reopen the database. Group writes in `with db.transaction():` when they must commit together.

## What is included

- Import from CSV, XML and ArcadeDB JSONL. Export to JSONL. A relative filename passed to `db.export_database()` goes under `exports/` in Python's current working directory.
- Columnar results with `to_columns()`, `to_arrow()` and `to_dataframe()`. Arrow preserves the text of single record IDs, including database links. `to_columns()`, `to_arrow()`, and `to_polars()` can read selected columns.
- Faceted queries: the `FACETS` clause of a `SELECT` with a `COLUMNAR` index, and the counts as a dict in `ResultSet.facets` (needs engine 26.12.1 or later).
- An optional [HTTP server](https://docs.arcadedb.com/arcadedb-python/how-to/server.html) with Studio in the JVM package.

## Documentation

- [Vector search](https://docs.arcadedb.com/arcadedb-python/how-to/vectors.html) and [faceted queries](https://docs.arcadedb.com/arcadedb-python/how-to/facets.html)
- [Installation and optional dependencies](https://docs.arcadedb.com/arcadedb-python/installation.html)
- [Python guides and API reference](https://docs.arcadedb.com/arcadedb-python/) and [runnable examples](https://github.com/ArcadeData/arcadedb-python/tree/main/examples)
- [ArcadeDB manual](https://docs.arcadedb.com/arcadedb/)

## Contributing

See [CONTRIBUTING.md](https://github.com/ArcadeData/arcadedb-python/blob/main/CONTRIBUTING.md) to build the wheels, run tests, and submit a change. Report bugs in the [issue tracker](https://github.com/ArcadeData/arcadedb-python/issues).

## Citation

Use [CITATION.cff](https://github.com/ArcadeData/arcadedb-python/blob/main/CITATION.cff) to cite the bindings.

## License

Apache License 2.0, like ArcadeDB. See [`LICENSE`](https://github.com/ArcadeData/arcadedb-python/blob/main/LICENSE).
