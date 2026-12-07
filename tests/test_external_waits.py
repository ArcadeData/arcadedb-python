"""The probes for waits on other projects (scripts/external_waits.py, .github/workflows/external-waits.yml, ArcadeData/arcadedb-python#535, #562)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "external_waits", ROOT / "scripts" / "external_waits.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["external_waits"] = module
    spec.loader.exec_module(module)
    return module


ew = _load()

LINUX_X86 = "{}-1.0-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
LINUX_ARM = "{}-1.0-cp315-cp315-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl"
MAC = "{}-1.0-cp315-cp315-macosx_11_0_arm64.whl"
WIN = "{}-1.0-cp315-cp315-win_amd64.whl"


@pytest.mark.parametrize(
    "python_tag, abi_tag, expected",
    [
        ("cp315", "cp315", True),
        ("cp314", "cp314", False),
        ("cp315", "cp315t", False),  # the free-threaded build is another interpreter
        (
            "cp39",
            "abi3",
            True,
        ),  # a stable-ABI wheel of an older Python installs on 3.15
        ("cp316", "abi3", False),
        ("cp39", "cp39", False),
        ("py3", "none", True),  # a pure Python wheel
        ("py2.py3", "none", True),
        ("cp312", "none", False),
    ],
)
def test_which_tags_install_on_cpython_315(python_tag, abi_tag, expected):
    assert ew.covers_cp315(python_tag, abi_tag) is expected


def test_platforms_of_a_wheel_tag():
    assert ew.platforms_of(
        "manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64"
    ) == {"linux-x86_64"}
    assert ew.platforms_of("manylinux_2_24_aarch64") == {"linux-aarch64"}
    assert ew.platforms_of("macosx_10_13_universal2") == {"macos-arm64"}
    assert ew.platforms_of("macosx_10_13_x86_64") == set()
    assert (
        ew.platforms_of("musllinux_1_2_x86_64") == set()
    )  # the example legs run on manylinux
    assert ew.platforms_of("win_amd64") == {"windows-amd64"}
    assert ew.platforms_of("any") == set(ew.PLATFORMS)


def test_covered_platforms_needs_each_platform_from_a_cp315_file():
    names = [
        LINUX_X86.format("p"),
        MAC.format("p"),
        "p-1.0-cp314-cp314-win_amd64.whl",
        "p-1.0.tar.gz",
    ]
    assert ew.covered_platforms(names) == {"linux-x86_64", "macos-arm64"}
    names += [LINUX_ARM.format("p"), WIN.format("p")]
    assert ew.covered_platforms(names) == set(ew.PLATFORMS)


def _pypi(monkeypatch, by_package):
    def fetch(url):
        package = url.split("/")[-2]
        files = by_package[package]
        return {
            "info": {"version": "1.0"},
            "urls": [{"filename": f.format(package)} for f in files],
        }

    monkeypatch.setattr(ew, "fetch_json", fetch)


def test_the_py315_wait_fires_only_when_all_three_cover_all_platforms(monkeypatch):
    full = [LINUX_X86, LINUX_ARM, MAC, WIN]
    _pypi(monkeypatch, {"inflate64": full, "pybcj": full, "pyppmd": full})
    state = ew.check_py315()
    assert state["fired"] and state["key"] == "inflate64=1.0,pybcj=1.0,pyppmd=1.0"
    _pypi(monkeypatch, {"inflate64": full, "pybcj": full[:3], "pyppmd": full})
    assert not ew.check_py315()["fired"]
    _pypi(
        monkeypatch, {"inflate64": [], "pybcj": [], "pyppmd": full}
    )  # the state of 2026-12-07
    assert not ew.check_py315()["fired"]


def test_stable_versions_leave_out_prereleases_and_yanked_releases():
    releases = {
        "1.8.0": [{"yanked": True}],
        "1.8.1": [{"yanked": False}],
        "1.9.0": [{"yanked": False}],
        "1.10.0": [{"yanked": False}],
        "1.11.0rc1": [{"yanked": False}],
        "1.12.0.dev0": [{"yanked": False}],
        "1.7.0": [],
    }
    assert ew.stable_versions(releases) == ["1.10.0", "1.9.0", "1.8.1"]


@pytest.mark.parametrize(
    "status, expected",
    [("ahead", True), ("identical", True), ("behind", False), ("diverged", False)],
)
def test_a_release_has_the_fix_when_the_commit_is_an_ancestor_of_its_tag(
    monkeypatch, status, expected
):
    calls = []

    def gh(path, *args):
        calls.append(path)
        return status + "\n"

    monkeypatch.setattr(ew, "gh_api", gh)
    assert ew.release_has_fix("1.8.2") is expected
    assert calls == [f"repos/jpype-project/jpype/compare/{ew.FIX_COMMIT}...v1.8.2"]


def test_a_release_without_a_tag_has_no_fix(monkeypatch):
    def gh(path, *args):
        raise RuntimeError("404")

    monkeypatch.setattr(ew, "gh_api", gh)
    assert ew.release_has_fix("1.8.2") is False


def test_the_jpype_wait_looks_at_the_newest_release_only(monkeypatch):
    monkeypatch.setattr(
        ew, "fetch_json", lambda url: {"releases": {"1.8.1": [{}], "1.8.2": [{}]}}
    )
    seen = []
    monkeypatch.setattr(ew, "release_has_fix", lambda v: seen.append(v) or v == "1.8.2")
    assert ew.check_jpype() == {
        "fired": True,
        "key": "1.8.2",
        "version": "1.8.2",
        "latest": "1.8.2",
    }
    monkeypatch.setattr(ew, "release_has_fix", lambda v: False)
    assert ew.check_jpype()["fired"] is False
    assert seen == ["1.8.2"]


def _decide(monkeypatch, state, bodies):
    posted = []
    monkeypatch.setattr(ew, "issue_state", lambda repo, number: (state, bodies))
    monkeypatch.setattr(
        ew, "post_comment", lambda repo, number, body: posted.append((number, body))
    )
    fired = {"key": "1.8.2", "version": "1.8.2"}
    outputs = ew.decide("o/r", 562, "jpype", fired, ew.fired_comment_jpype, True)
    return outputs, posted


def test_a_condition_that_holds_is_reported_once(monkeypatch):
    outputs, posted = _decide(monkeypatch, "open", ["an older comment"])
    assert outputs == {"jpype": "true", "jpype-key": "1.8.2"}
    assert len(posted) == 1 and posted[0][0] == 562
    assert ew.MARKER.format(wait="jpype", key="1.8.2") in posted[0][1]
    # the next day: the comment is there, nothing starts and nothing is written
    outputs, posted = _decide(monkeypatch, "open", [posted[0][1]])
    assert outputs == {} and posted == []


def test_a_new_state_is_reported_again_and_a_closed_issue_is_left_alone(monkeypatch):
    outputs, posted = _decide(
        monkeypatch, "open", [ew.MARKER.format(wait="jpype", key="1.8.1")]
    )
    assert outputs["jpype"] == "true" and len(posted) == 1
    outputs, posted = _decide(monkeypatch, "closed", [])
    assert outputs == {} and posted == []


def test_the_result_comment_says_what_ran():
    steps = {"wk_on": {"outcome": "success"}, "wk_off": {"outcome": "failure"}}
    body = ew.result_body("jpype", "1.8.2", steps)
    assert "stay" in body and "| With the workarounds off | failure |" in body
    steps["wk_off"]["outcome"] = "success"
    assert "can go" in ew.result_body("jpype", "1.8.2", steps)
    steps = {
        "env": {"outcome": "success"},
        "data": {"outcome": "success"},
        "run": {
            "outcome": "failure",
            "outputs": {"total": "30", "passed": "29", "failed": "1", "skipped": "0"},
        },
    }
    body = ew.result_body("py315", "k", steps)
    assert "do not pass" in body and "29 passed, 1 failed, 0 skipped of 30" in body


def test_the_workflow_writes_issues_only_where_it_reports():
    text = (ROOT / ".github" / "workflows" / "external-waits.yml").read_text(
        encoding="utf-8"
    )
    assert "permissions: {}" in text and "cron:" in text
    assert text.count("issues: write") == 3  # the probe and the two test jobs
    assert (
        "pull_request" not in text
    )  # a daily and by-hand workflow: no code of a pull request runs with these permissions
