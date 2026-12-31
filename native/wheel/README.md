# arcadedb (native build)

`arcadedb` runs ArcadeDB inside your Python process. GraalVM compiles the engine to a shared library that Python loads with `ctypes`. For Java APIs or JVM tuning, choose [`arcadedb-jvm`](https://pypi.org/project/arcadedb-jvm/) instead. Install only one package per environment.

## Install

```bash
uv add arcadedb
```

Supports Python 3.11 to 3.15 on Linux x86-64 and ARM64 (glibc 2.28+), macOS Apple Silicon, and Windows x86-64. Optional extras include `numpy`, `arrow`, `pandas`, and `polars`.

## Use

Run this in a fresh directory.

```python
import arcadedb

print(arcadedb.__backend__)   # "native"

with arcadedb.create_database("./demo") as db:
    db.schema.create_vertex_type("Person")
    with db.transaction():
        db.command("sql", "CREATE VERTEX Person SET name = ?", "Ada")
    print(db.query("sql", "SELECT FROM Person").to_list())
```

The native package includes SQL, openCypher, and an optional HTTP server. For Studio, use the JVM package.

[Quickstart](https://docs.arcadedb.com/arcadedb-python/quickstart.html) · [Native build limits](https://docs.arcadedb.com/arcadedb-python/installation.html#native-limits) · [Package comparison](https://docs.arcadedb.com/arcadedb-python/which-package.html) · [Source](https://github.com/ArcadeData/arcadedb-python)

## Licence

Apache-2.0 for ArcadeDB and these bindings. The library also contains the GraalVM Community Edition runtime and JDK class library code, licensed GPLv2 **with the Classpath Exception**, plus the Apache/BSD/MIT/UPL/EDL third-party Java libraries listed in `THIRD_PARTY_NOTICES.md`. All texts and the source locations are in the wheel's `*.dist-info/licenses/`.
