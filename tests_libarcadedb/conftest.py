"""Tests of the libarcadedb prototype (ArcadeData/arcadedb-python#656).

They run apart from ``tests/`` (that suite needs a built wheel and its conftest imports the package): this directory has no dependency
but pytest. The module under test is loaded by path so that ``arcadedb/__init__.py`` (JPype or the native wheel) is not imported.
A run without ``ARCADEDB_LIBARCADEDB`` collects nothing, as ``tests/conftest.py`` does for files that cannot run (the repo has a
no-skips policy); the CI job ``test-libarcadedb.yml`` sets it to the unpacked release.
"""

import importlib.util
import os
from pathlib import Path

_MODULE = Path(__file__).resolve().parents[1] / "src" / "arcadedb" / "_libarcadedb.py"
_spec = importlib.util.spec_from_file_location("_libarcadedb", _MODULE)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

collect_ignore = [] if lib.library_available() else ["test_libarcadedb.py"]
if not os.environ.get("ARCADEDB_LIBARCADEDB") and os.environ.get("CI"):
    raise RuntimeError(
        "ARCADEDB_LIBARCADEDB is not set in CI: the job would test nothing"
    )
