"""scripts/flake_loop.py adds up the legs of the Windows flake loop (flake-loop-windows.yml, ArcadeData/arcadedb-python#409)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "flake_loop", ROOT / "scripts" / "flake_loop.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["flake_loop"] = module
    spec.loader.exec_module(module)
    return module


fl = _load()


def _leg(tmp_path, name, iterations):
    d = tmp_path / name
    d.mkdir()
    (d / f"flake-loop-{name}.json").write_text(
        json.dumps(
            {
                "leg": name,
                "files": "a.py,b.py",
                "count": len(iterations),
                "iterations": iterations,
            }
        ),
        encoding="utf-8",
    )


def _it(i, passed=54, failed=0, race=None, no_result=False):
    if no_result:
        return {"iteration": i, "harness_exit": 1, "no_result": "boom"}
    return {
        "iteration": i,
        "harness_exit": 1 if failed else 0,
        "total": {
            "passed": passed,
            "failed": failed,
            "error": 0,
            "timeouts": 0,
            "crash": 0,
        },
        "failing": ["a.py [FAILED] t"] if failed else [],
        "race_events": [{"file": "a.py", "test": "t", "reruns": "1"}] if race else [],
        "wheel_version": "26.12.1.dev0",
    }


def test_the_total_row_is_read(tmp_path):
    tsv = tmp_path / "p.tsv"
    tsv.write_text(
        "file\tpassed\n"
        "TOTAL\t54\t1\t0\t0\t0\t0\ttimeouts=0 flaky_crash=0 crash=2 flaky_race=1\t\t\n",
        encoding="utf-8",
    )
    assert fl.read_total(str(tsv)) == {
        "passed": 54,
        "failed": 1,
        "error": 0,
        "notyet": 0,
        "na_jvm": 0,
        "skipped": 0,
        "timeouts": 0,
        "flaky_crash": 0,
        "crash": 2,
        "flaky_race": 1,
    }


def test_a_clean_loop_adds_up_and_exits_zero(tmp_path, capsys):
    _leg(tmp_path, "1", [_it(1), _it(2)])
    _leg(tmp_path, "2", [_it(1), _it(2)])
    assert fl.main(["merge", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "| iterations | 4 |" in out
    assert "Misses of the property under test: 0 in 4 iterations" in out


def test_a_race_that_a_rerun_hid_is_a_miss_but_not_a_failure(tmp_path, capsys):
    _leg(tmp_path, "1", [_it(1, race=True), _it(2)])
    assert fl.main(["merge", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (
        "Misses of the property under test: 1 in 2 iterations (1 hidden by the rerun, 0 not)"
        in out
    )


def test_a_failed_test_or_a_missing_result_exits_one(tmp_path, capsys):
    _leg(tmp_path, "1", [_it(1, failed=1), _it(2, no_result=True)])
    assert fl.main(["merge", str(tmp_path)]) == 1
    assert "iterations with no result at all | 1" in capsys.readouterr().out


def test_a_failing_test_is_listed_even_without_a_status(tmp_path):
    tsv = tmp_path / "p.tsv"
    tsv.write_text(
        "file\tpassed\tfailed\terror\tnotyet\tna_jvm\tskipped\tstatus\tfailing_tests\tattempts\texit\n"
        "test_a.py\t5\t1\t0\t0\t0\t0\t\ttest_x\t1\t1\n"
        "test_b.py\t6\t0\t0\t0\t0\t0\t\t\t1\t0\n"
        "TOTAL\t11\t1\t0\t0\t0\t0\ttimeouts=0 flaky_crash=0 crash=0 flaky_race=0\t\t\t\n",
        encoding="utf-8",
    )
    assert fl.read_failing(str(tsv)) == ["test_a.py [] test_x"]
