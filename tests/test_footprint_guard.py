"""The memory-footprint guard (scripts/footprint_guard.py, ArcadeData/arcadedb-python#346): which release it compares with, and when it fails."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load():
    path = ROOT / "scripts" / "footprint_guard.py"
    spec = importlib.util.spec_from_file_location("footprint_guard", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["footprint_guard"] = module
    spec.loader.exec_module(module)
    return module


fg = _load()

PYPI = [
    "26.11.1",
    "26.11.1.post2",
    "26.11.1.post10",
    "26.11.1.post4",
    "26.12.1.dev0",
    "26.12.1.dev2",
    "26.12.1",
    "26.12.1.post1",
]


@pytest.mark.parametrize(
    "candidate, expected",
    [
        (
            "26.12.1.dev2",
            "26.11.1.post10",
        ),  # a dev build is compared with the last release before it, never with another dev
        (
            "26.12.1",
            "26.11.1.post10",
        ),  # the final release of the line is compared with the line before
        ("26.12.1.post1", "26.12.1"),
        ("26.11.1.post4", "26.11.1.post2"),
    ],
)
def test_the_baseline_is_the_newest_release_older_than_the_candidate(
    candidate, expected
):
    assert fg.newest_release_before(PYPI, candidate) == expected


def test_post_releases_order_by_number_not_by_text():
    assert fg.version_key("26.11.1.post10") > fg.version_key("26.11.1.post4")
    assert (
        fg.version_key("26.11.1.dev9")
        < fg.version_key("26.11.1")
        < fg.version_key("26.11.1.post1")
    )


@pytest.mark.parametrize(
    "bad", ["26.12.1rc1", "26.12.1a2", "26.12", "26.12.1+local", ""]
)
def test_a_version_that_is_not_ours_is_refused(bad):
    with pytest.raises(ValueError):
        fg.version_key(bad)


def test_no_release_older_than_the_candidate_is_an_error():
    with pytest.raises(ValueError):
        fg.newest_release_before(["26.12.1.dev0", "26.12.1"], "26.11.1")


def test_a_wheel_file_name_gives_its_version():
    name = "dist/arcadedb_jvm-26.12.1.dev2-py3-none-manylinux_2_28_x86_64.whl"
    assert fg.wheel_version(name) == "26.12.1.dev2"


def _runs(candidate, baseline):
    return {
        ("candidate", "empty"): [{"anon_mib": v} for v in candidate],
        ("baseline", "empty"): [{"anon_mib": v} for v in baseline],
    }


def test_the_guard_compares_means_and_passes_inside_the_limit():
    verdict, ok = fg.compare(_runs([110, 112, 114], [100, 101, 99]), ["empty"], 15)
    assert ok
    assert verdict[0]["over"] == pytest.approx(12)


def test_two_levels_of_one_wheel_do_not_fail_it():
    # two wheels with the same two levels, 196 and 208: seven of twelve processes on the upper one against five
    candidate = [208] * 7 + [196] * 5
    baseline = [208] * 5 + [196] * 7
    verdict, ok = fg.compare(_runs(candidate, baseline), ["empty"], 8)
    assert ok  # the medians are 12 apart, the means 2
    assert verdict[0]["over"] == pytest.approx(2)


def test_the_guard_fails_above_the_limit():
    verdict, ok = fg.compare(_runs([120, 121, 122], [100, 101, 99]), ["empty"], 15)
    assert not ok
    assert not verdict[0]["passed"]


def test_a_smaller_wheel_passes():
    _, ok = fg.compare(_runs([80, 81, 82], [100, 101, 99]), ["empty"], 0)
    assert ok


@pytest.mark.parametrize(
    "name, backend", [("test-jvm.yml", "jvm"), ("test-native.yml", "native")]
)
def test_both_test_workflows_call_the_guard_on_the_wheel_they_built(name, backend):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    assert "uses: ./.github/workflows/footprint.yml" in text
    assert f"backend: {backend}" in text


def test_the_limits_cover_both_backends():
    assert set(fg.THRESHOLD_MIB) == set(fg.PACKAGES)


def test_an_accepted_excess_raises_the_limit_of_its_cell_only():
    runs = {
        ("candidate", "a"): [{"anon_mib": 150}],
        ("baseline", "a"): [{"anon_mib": 100}],
        ("candidate", "b"): [{"anon_mib": 110}],
        ("baseline", "b"): [{"anon_mib": 100}],
    }
    verdict, ok = fg.compare(runs, ["a", "b"], 8, {"a": 45})
    assert [v["limit"] for v in verdict] == [53, 8]
    assert [v["passed"] for v in verdict] == [True, False]
    assert not ok


def test_the_accepted_table_names_known_cells_only():
    scenarios = {"empty", "rows1k", "rows10k", "arrow96"}
    for backend, scenario in fg.ACCEPTED_OVER_MIB:
        assert backend in fg.PACKAGES and scenario in scenarios


def test_a_cell_above_its_ceiling_fails_even_when_the_release_is_as_high():
    runs = {
        ("candidate", "a"): [{"anon_mib": 41}],
        ("baseline", "a"): [{"anon_mib": 41}],
        ("candidate", "b"): [{"anon_mib": 40}],
        ("baseline", "b"): [{"anon_mib": 40}],
    }
    verdict, ok = fg.compare(runs, ["a", "b"], 3, ceilings={"a": 40, "b": 40})
    assert [v["passed"] for v in verdict] == [False, True]
    assert not ok


def test_the_ceiling_does_not_lift_the_limit_over_the_release():
    _, ok = fg.compare(_runs([30, 30], [20, 20]), ["empty"], 3, ceilings={"empty": 40})
    assert not ok


def test_every_package_has_a_ceiling_for_every_scenario():
    assert set(fg.CEILING_MIB) == {(b, sc) for b in fg.PACKAGES for sc in fg.SCENARIOS}


def test_the_workflow_checks_the_ceilings():
    lines = (WORKFLOWS / "footprint.yml").read_text(encoding="utf-8").splitlines()
    (args,) = [line for line in lines if line.strip().startswith("args=(")]
    assert " --ceilings " in args


@pytest.mark.parametrize(
    "candidate_mib, flags, code",
    [(29.0, ["--ceilings"], 0), (31.0, ["--ceilings"], 1), (31.0, [], 0)],
)
def test_the_guard_run_fails_a_wheel_above_its_ceiling_when_asked(
    monkeypatch, capsys, candidate_mib, flags, code
):
    def measure(withs, engine, scenario):
        anon = candidate_mib if scenario == "empty" else 20.0
        keys = ("peak_mib", "rss_mib", "file_mib", "lib_mib")
        return {"anon_mib": anon, "valid": True, **{k: 1.0 for k in keys}}

    monkeypatch.setattr(fg, "measure", measure)
    argv = ["native", "27.1.1", "--baseline", "26.12.1", "--reps", "1", *flags]
    assert fg.main(argv) == code
    assert ("OVER THE LIMIT" in capsys.readouterr().out) == bool(code)
