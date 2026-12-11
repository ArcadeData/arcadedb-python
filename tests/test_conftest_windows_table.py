"""The Windows exclusions of tests/conftest.py and the native parity runner.

conftest.py ignores a file with `collect_ignore`, but the native parity runner passes every test file to pytest by name, and a file
named on the command line is collected anyway. The runner therefore imports conftest.py in the wheel's environment and drops every
file of the computed `collect_ignore` (no second table of its own, #643).
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFTEST = ROOT / "tests" / "conftest.py"
PARITY = ROOT / "native" / "wheel" / "parity_wheel.py"


def test_every_file_of_the_windows_table_exists():
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"), filename=str(CONFTEST))
    table = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "WINDOWS_NOT_APPLICABLE"
    )
    missing = [n for n in table if not (ROOT / "tests" / n).is_file()]
    assert not missing, missing


def test_the_parity_runner_drops_the_files_of_the_computed_collect_ignore():
    src = PARITY.read_text(encoding="utf-8")
    assert "c.collect_ignore" in src and "not in ignored" in src
    assert (
        "ast.literal_eval" not in src
    ), "the parity runner reads a table of conftest.py again: use the computed collect_ignore"
