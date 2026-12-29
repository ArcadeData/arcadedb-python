"""A broken run must not count as zero lost updates (#756)."""

import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rr_lost_update_probe.py"


@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("rr_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("option", ["--threads", "--ops", "--counters", "--dup-keys"])
@pytest.mark.parametrize("size", ["0", "-1"])
def test_invalid_size_fails_before_open(probe, monkeypatch, option, size):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "unused.json", option, size])
    monkeypatch.setattr(
        probe.arcadedb, "create_database", lambda _: pytest.fail("opened a database")
    )
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "counter_changes, duplicate_changes",
    [
        ({}, {}),
        ({"thread_errors": ["failed worker"]}, {}),
        ({"committed": 0, "counters_sum": 0, "ledger_rows": 0}, {}),
        ({"not_committed": 1}, {}),
        ({"lost_updates": 1, "counters_sum": 3}, {}),
        ({"ledger_rows": 3, "ledger_matches_committed": False}, {}),
        ({}, {"thread_errors": ["failed worker"]}),
        ({}, {"committed": 1}),
        ({}, {"duplicate_key_raised": 1}),
        ({}, {"other_error": 1}),
        ({}, {"per_key_rows_ok": False}),
    ],
)
def test_exit_status_and_report(
    probe, tmp_path, monkeypatch, capsys, counter_changes, duplicate_changes
):
    counters = dict(
        operations=4,
        committed=4,
        not_committed=0,
        counters_sum=4,
        lost_updates=0,
        ledger_rows=4,
        ledger_matches_committed=True,
        thread_errors=[],
    )
    dup = dict(
        threads=2,
        keys=2,
        inserts_attempted=4,
        committed=2,
        duplicate_key_raised=2,
        other_error=0,
        per_key_rows_ok=True,
        thread_errors=[],
    )
    counters.update(counter_changes)
    dup.update(duplicate_changes)
    target = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), str(target), "--threads", "2", "--ops", "2", "--dup-keys", "2"],
    )
    monkeypatch.setattr(probe.arcadedb, "create_database", lambda _: nullcontext())
    monkeypatch.setattr(probe, "engine_info", lambda: {})
    monkeypatch.setattr(probe, "counters_phase", lambda *args: counters)
    monkeypatch.setattr(probe, "dupkey_phase", lambda *args: dup)

    failed = bool(counter_changes or duplicate_changes)
    assert probe.main() == int(failed)
    report = json.loads(target.read_text())
    assert report["counters"] == counters
    assert report["dupkey"] == dup
    assert json.loads(capsys.readouterr().out)["passed"] is not failed
