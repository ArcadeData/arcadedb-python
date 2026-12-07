"""The sitecustomize of .github/workflows/external-waits.yml switches both JPype workarounds off (ArcadeData/arcadedb-python#562)."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - the test's own interpreter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / ".github" / "external-waits" / "workarounds-off"
CODE = (
    "import json, arcadedb.jvm as j, arcadedb.callbacks as c\n"
    "print(json.dumps([j._restore_python_signal_handlers.__name__, c._is_jpype_interrupt_race(RuntimeError('Fatal error occurred'))]))\n"
)


def _run(env):
    result = subprocess.run(
        [sys.executable, "-c", CODE],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )  # nosec B603
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_the_sitecustomize_replaces_both_workarounds_in_a_fresh_process():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    assert _run(env) == [
        "_restore_python_signal_handlers",
        True,
    ]  # without it: the workarounds
    assert _run({**env, "PYTHONPATH": str(OFF)}) == [
        "<lambda>",
        False,
    ]  # with it: switched off
