"""Switches off the two workarounds of the bindings for jpype-project/jpype#1496 and #1497 (ArcadeData/arcadedb-python#562).

Put this directory first on PYTHONPATH (.github/workflows/external-waits.yml does) and every Python process of the test run, the
tests' child processes included, takes it up at start. It replaces the two functions in place and changes no file of the package:

- `arcadedb.jvm._restore_python_signal_handlers` gives SIGINT and SIGTERM back to Python after JPype took them (#1497, and the
  SIGINT that does not wake a sleeping main thread);
- `arcadedb.callbacks._is_jpype_interrupt_race` turns JPype's `RuntimeError: Fatal error occurred` into a KeyboardInterrupt (#1496).
"""

try:
    import arcadedb.callbacks
    import arcadedb.jvm

    arcadedb.jvm._restore_python_signal_handlers = lambda: None
    arcadedb.callbacks._is_jpype_interrupt_race = lambda error: False
except (
    ImportError
):  # the interpreter of a tool that has no arcadedb: nothing to switch off
    pass
