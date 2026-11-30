"""Which platform x Python legs CI runs per event: the fast tier (linux/amd64) on pull requests, the full tier everywhere else."""

from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess  # nosec B404 - test-controlled child processes, no untrusted input
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "select_matrix.py"
WORKFLOWS = {
    "jvm": ROOT / ".github" / "workflows" / "test-jvm.yml",
    "examples": ROOT / ".github" / "workflows" / "test-python-examples.yml",
}

# The full matrix: 4 platforms x 5 Pythons for the unit tests, x 4 for the examples (no example leg on 3.15 yet). Written out
# here on purpose, not imported from the script, so the full matrix cannot shrink unnoticed.
PLATFORMS = {
    "linux/amd64": "ubuntu-24.04",
    "linux/arm64": "ubuntu-24.04-arm",
    "darwin/arm64": "macos-15",
    "windows/amd64": "windows-2025",
}
PYTHONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]
FULL = {(p, v) for p, v in itertools.product(PLATFORMS, PYTHONS)}
EXAMPLES_PYTHONS = ["3.11", "3.12", "3.13", "3.14"]
EXAMPLES_FULL = {(p, v) for p, v in itertools.product(PLATFORMS, EXAMPLES_PYTHONS)}
NON_PULL_REQUEST_EVENTS = [
    "pull_request_full",
    "push",
    "schedule",
    "workflow_dispatch",
    "workflow_call",
    "",
    "some_new_event",
]


def _load():
    spec = importlib.util.spec_from_file_location("select_matrix", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["select_matrix"] = module
    spec.loader.exec_module(module)
    return module


sm = _load()


def _pairs(matrix):
    """The platform x Python pairs of the legs; the shards of one pair count once."""
    legs = matrix["include"]
    listed = [
        (leg["platform"], leg["python-version"], leg.get("shard")) for leg in legs
    ]
    assert len(listed) == len(set(listed)), "a leg is listed twice"
    for leg in legs:
        keys = {"platform", "runs-on", "python-version"}
        assert set(leg) in (keys, keys | {"shard", "suffix"})
        assert leg["runs-on"] == PLATFORMS[leg["platform"]]
    return {(platform, python) for platform, python, _shard in listed}


@pytest.mark.parametrize("event", NON_PULL_REQUEST_EVENTS)
def test_every_event_but_pull_request_runs_the_full_examples_matrix(event):
    matrix = sm.select("examples", event)
    assert len(matrix["include"]) == 16
    assert _pairs(matrix) == EXAMPLES_FULL


@pytest.mark.parametrize("event", ["pull_request_full", "push", "schedule"])
def test_jvm_tests_the_one_wheel_of_a_platform_on_eleven_legs_on_a_push_the_nightly_and_a_full_tier_pull_request(
    event,
):
    # The wheel is py3-none-<platform>: every Python of linux/amd64, the oldest and the newest elsewhere (as test-native.yml)
    pairs = _pairs(sm.select("jvm", event))
    assert {v for p, v in pairs if p == "linux/amd64"} == set(PYTHONS)
    for platform in ("linux/arm64", "darwin/arm64", "windows/amd64"):
        assert {v for p, v in pairs if p == platform} == {"3.11", "3.15"}, platform
    assert len(pairs) == 11


@pytest.mark.parametrize(
    "event", ["release", "workflow_dispatch", "workflow_call", "", "some_new_event"]
)
def test_jvm_tests_every_platform_and_python_for_a_release_a_dispatch_and_any_other_event(
    event,
):
    # What is published (release-jvm.yml passes release: true, test-jvm.yml turns it into the event `release`), a run
    # started by hand before a release, and any event the script does not know (it fails open) get all 20 legs
    matrix = sm.select("jvm", event)
    assert len(matrix["include"]) == 20
    assert _pairs(matrix) == FULL


def test_a_pull_request_runs_the_fast_tier_of_the_jvm_tests():
    # one platform and one Python, the newest (#517): no macOS, Windows or arm64 runner is waited for
    assert _pairs(sm.select("jvm", "pull_request")) == {("linux/amd64", "3.15")}
    # in shards that run side by side, every one from 1 to N
    legs = sm.select("jvm", "pull_request")["include"]
    count = sm.PULL_REQUEST_SHARDS
    assert count > 1
    assert [(leg["shard"], leg["suffix"]) for leg in legs] == [
        (f"{i}/{count}", f"-shard{i}") for i in range(1, count + 1)
    ]
    assert sm.select_wheels("jvm", "pull_request") == {
        "include": [{"platform": "linux/amd64", "runs-on": "ubuntu-24.04"}]
    }


@pytest.mark.parametrize("workflow", ["jvm", "examples"])
def test_a_pull_request_that_asks_for_the_full_tier_runs_the_legs_of_a_push_to_main(
    workflow,
):
    # scripts/ci_tier.py passes pull_request_full for the label ci:full and for a Dependabot pull request
    assert sm.select(workflow, "pull_request_full") == sm.select(workflow, "push")
    assert sm.select_wheels(workflow, "pull_request_full") == sm.select_wheels(
        workflow, "push"
    )


@pytest.mark.parametrize("event", NON_PULL_REQUEST_EVENTS)
def test_jvm_builds_one_wheel_for_each_platform_whatever_the_python(event):
    # One build leg for each platform of the test legs, in the order of RUNNERS; no Python in it
    assert sm.select_wheels("jvm", event) == {
        "include": [{"platform": p, "runs-on": r} for p, r in PLATFORMS.items()]
    }


def test_a_pull_request_has_no_example_leg():
    # the fast tier has no example leg and builds no wheel for one, whatever the pull request changes: the examples are the
    # slowest jobs
    assert sm.select("examples", "pull_request") == {"include": []}
    assert sm.select_wheels("examples", "pull_request") == {"include": []}


@pytest.mark.parametrize(
    "event", ["push", "schedule", "release", "workflow_dispatch", "pull_request_full"]
)
@pytest.mark.parametrize("workflow", ["jvm", "examples"])
def test_only_the_fast_tier_is_sharded(workflow, event):
    # main, the nightly run, a manual run and a release run each suite whole, in one job for each leg
    assert all("shard" not in leg for leg in sm.select(workflow, event)["include"])


def test_the_examples_workflow_skips_its_jobs_when_the_matrix_is_empty_and_the_summary_with_them():
    # An empty matrix is an error for a job. The first job says whether the run has legs, and the two jobs that take the matrix are
    # skipped when it has none, as is the summary: it has nothing to check. A first job that failed leaves `run` empty, so the
    # summary runs and is red.
    text = WORKFLOWS["examples"].read_text(encoding="utf-8")
    one_line = subprocess.run(  # nosec B603 - fixed argument list, no untrusted input
        [sys.executable, "-I", str(SCRIPT_PATH), "examples", "--event", "pull_request"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert one_line == '{"include":[]}\n'
    assert (
        """if [ "$matrix" = '{"include":[]}' ]; then run=false; else run=true; fi"""
        in text
    )
    assert "      run: ${{ steps.matrix.outputs.run }}\n" in text
    build, rest = text.split("\n  build:\n")[1].split("\n  test-examples:\n")
    test, summary = rest.split("\n  test-examples-summary:\n")
    for job in (build, test):
        condition = job.split("    if: ", 1)[1].split("\n", 1)[0]
        assert condition.endswith("&& needs.download-jars.outputs.run == 'true'")
    assert "needs: [download-jars, build, test-examples]" in summary
    assert "always() &&" in summary
    assert "&& needs.download-jars.outputs.run != 'false'\n" in summary
    for line in (
        "PLAN: ${{ needs.download-jars.result }}",
        "RUN: ${{ needs.download-jars.outputs.run }}",
        "BUILD: ${{ needs.build.result }}",
        "LEGS: ${{ needs.test-examples.result }}",
    ):
        assert f"          {line}\n" in summary, line


@pytest.mark.parametrize("workflow", ["jvm", "examples"])
def test_pull_request_matrix_is_part_of_the_full_matrix(workflow):
    assert _pairs(sm.select(workflow, "pull_request")) < FULL
    assert _pairs(sm.select(workflow, "pull_request")) <= _pairs(
        sm.select(workflow, "push")
    )


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS))
def test_workflow_asks_ci_tier_for_the_event_before_it_selects_the_legs(workflow):
    # the tier of a pull request is decided in one place (scripts/ci_tier.py), and before the matrix is selected
    text = WORKFLOWS[workflow].read_text(encoding="utf-8")
    step = text.split("      - name: Select the test matrix\n", 1)[1].split(
        "\n      - name:", 1
    )[0]
    tier = step.index('EVENT_NAME="$(python3 scripts/ci_tier.py "$EVENT_NAME")"')
    assert tier < step.index(f"scripts/select_matrix.py {workflow}")
    for name in ("GH_TOKEN", "PR_NUMBER", "PR_AUTHOR", "PR_LABELS"):
        assert f"          {name}: ${{{{ " in step, name


def test_unknown_workflow_is_refused():
    with pytest.raises(ValueError):
        sm.select("docs", "pull_request")


def test_pythons_match_the_classifiers_of_pyproject():
    # The Pythons the CI covers and the Pythons the wheel claims are one list; a Python added to
    # one place and not the other would be tested without a classifier, or claimed without a test.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    prefix = "Programming Language :: Python :: 3."
    classifiers = [
        c.rsplit(" ", 1)[1] for c in project["classifiers"] if c.startswith(prefix)
    ]
    assert classifiers, "no Python version classifiers found in pyproject.toml"
    assert list(sm.PYTHONS) == classifiers
    # The oldest Python of the matrix is the floor of requires-python, so dropping or adding the
    # oldest one cannot leave the install metadata saying something else. There is no upper bound.
    assert project["requires-python"] == f">={sm.PYTHONS[0]}"


def test_jpype1_skips_1_8_0_below_python_3_12_and_is_floored_on_python_3_15():
    # Below 3.12, jpype1 1.8.0 can end the process and 1.8.1 fixes it (tests/test_jpype_bare_exceptions.py). 1.8.0 was
    # also the first jpype1 with cp315 wheels and is yanked: one older than 1.8.1 on 3.15 is 1.8.0 or a source archive.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert project["dependencies"] == [
        "jpype1>=1.5.0,!=1.8.0; python_version < '3.12'",
        "jpype1>=1.5.0; python_version >= '3.12' and python_version < '3.15'",
        "jpype1>=1.8.1; python_version >= '3.15'",
    ]


def test_the_example_pythons_are_supported_pythons():
    assert set(sm.EXAMPLES_PYTHONS) < set(sm.PYTHONS)
    assert list(sm.EXAMPLES_PYTHONS) == EXAMPLES_PYTHONS


def test_command_line_prints_one_line_of_matrix_json():
    for event, count in (
        ("pull_request", 2),
        ("pull_request_full", 11),
        ("push", 11),
        ("release", 20),
    ):
        out = subprocess.run(  # nosec B603 - fixed argument list, no untrusted input
            [sys.executable, "-I", str(SCRIPT_PATH), "jvm", "--event", event],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert out.count("\n") == 1
        assert len(json.loads(out)["include"]) == count


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS))
def test_workflow_takes_its_matrix_from_the_script(workflow):
    text = WORKFLOWS[workflow].read_text(encoding="utf-8")
    assert f"scripts/select_matrix.py {workflow}" in text
    assert "matrix: ${{ fromJSON(needs.download-jars.outputs.matrix) }}" in text
    # the lists are in the script; a copy left in the workflow would say one thing and run another
    for strategy in text.split("strategy:")[1:]:
        assert "python-version:\n" not in strategy.split("steps:", 1)[0]


def test_a_jvm_release_run_asks_for_the_full_matrix():
    # In a workflow_call github.event_name is the caller's (a tag push), so the release says so through an input
    text = WORKFLOWS["jvm"].read_text(encoding="utf-8")
    call = text.split("  workflow_call:\n", 1)[1].split("\n  workflow_dispatch:\n", 1)[
        0
    ]
    assert (
        "      release:\n" in call
        and "type: boolean" in call.split("      release:\n", 1)[1]
    )
    assert "EVENT_NAME: ${{ inputs.release && 'release' || github.event_name }}" in text
    release = (ROOT / ".github" / "workflows" / "release-jvm.yml").read_text(
        encoding="utf-8"
    )
    job = release.split("    uses: ./.github/workflows/test-jvm.yml\n", 1)[1].split(
        "\n\n", 1
    )[0]
    assert "      release: true" in job


def test_the_jvm_workflow_builds_each_platform_once_and_tests_that_wheel():
    text = WORKFLOWS["jvm"].read_text(encoding="utf-8")
    assert 'scripts/select_matrix.py jvm --event "$EVENT_NAME" --wheels' in text
    assert "matrix: ${{ fromJSON(needs.download-jars.outputs.wheel-matrix) }}" in text
    build, test = text.split("\n  build:\n")[1].split("\n  test:\n")
    # a sharded leg hands its shard to pytest and names its artifact after it
    assert '--shard="$SHARD"' in test and "SHARD: ${{ matrix.shard }}" in test
    assert "py${{ matrix.python-version }}${{ matrix.suffix }}" in test
    # the summary of a pull request of the fast tier would be one more job to wait for; a failed first job still runs it
    summary = test.split("\n  test-summary:\n")[1]
    assert "needs: [download-jars, build, test]" in summary
    assert "&& needs.download-jars.outputs.fast-pr != 'true'\n" in summary
    assert (
        'if [ "$EVENT_NAME" = pull_request ]; then fast_pr=true; else fast_pr=false; fi'
        in text
    )
    # no Python in the build matrix, and the test job builds nothing: it installs the wheel the build job uploaded
    assert "python-version: ${{ matrix.python-version }}" not in build
    assert (
        "scripts/build.sh" in build
        and "scripts/build.sh" not in test.split("\n  test-summary:")[0]
    )
    assert "actions/download-artifact" in test and "name: wheel-" in test


def test_the_examples_workflow_builds_each_platform_once_and_runs_the_examples_against_that_wheel():
    text = WORKFLOWS["examples"].read_text(encoding="utf-8")
    assert 'scripts/select_matrix.py examples --event "$EVENT_NAME" --wheels' in text
    assert "matrix: ${{ fromJSON(needs.download-jars.outputs.wheel-matrix) }}" in text
    build, rest = text.split("\n  build:\n")[1].split("\n  test-examples:\n")
    test = rest.split("\n  test-examples-summary:")[0]
    # no Python in the build matrix, and the examples job builds nothing: it installs the wheel the build job uploaded
    assert "python-version: ${{ matrix.python-version }}" not in build
    assert "scripts/build.sh" in build and "scripts/verify_wheel_tag.py" in build
    assert "scripts/build.sh" not in test
    assert "actions/download-artifact" in test and "name: examples-wheel-" in test
    assert "dist/" not in test
    # release-jvm.yml publishes every wheel-* artifact of the run, and the release runs this workflow beside test-jvm.yml
    assert "name: wheel-" not in text
    # every event but a pull request (the fast tier, one platform) builds the same four platforms, one build each
    for event in NON_PULL_REQUEST_EVENTS:
        assert sm.select_wheels("examples", event) == {
            "include": [{"platform": p, "runs-on": r} for p, r in PLATFORMS.items()]
        }
