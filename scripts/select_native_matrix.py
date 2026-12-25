#!/usr/bin/env python3
"""Choose the legs of the native test workflow (.github/workflows/test-native.yml) for one event.

A native image build takes about 5 to 30 minutes per platform and the ArcadeData organisation shares a runner cap with
upstream ArcadeDB, so a pull request (the fast tier) builds one platform (linux-x86_64) and runs the parity suite on one Python, the
newest (3.15), cut into PULL_REQUEST_SHARDS shards that run side by side (scripts/shard_tests.py), and only when native paths changed
(the workflow's `paths` filter). It runs no `pyver` leg and no example leg: its checks are meant to finish in about 10 minutes
(ArcadeData/arcadedb-python#517). Push to main, the nightly run and a dispatch build all four
platforms and test Python 3.12 and 3.15 on each. A release (release-native.yml calls the workflow with `release: true`) tests every
supported Python (3.11 to 3.15) on all four. A pull request that asks for the full tier (the label `ci:full`, or a Dependabot author;
scripts/ci_tier.py decides and passes the event `pull_request_full`) runs the legs of a push to main.

usage: select_native_matrix.py [--combined] EVENT     EVENT: pull_request | pull_request_full | push | schedule | workflow_dispatch | release

Prints `build=<json>`, `test=<json>`, `pyver=<json>` and `examples=<json>` lines (GITHUB_OUTPUT format). Publishing is not decided here:
release-native.yml does it. `pyver` is the cheap Python-version job (see PYVER_NOTE): a subset of the tests against the built
linux-x86_64 wheel on the Pythons the full parity run of the event does not cover, and always on the free-threaded 3.14t. A release
needs its legs to pass (release-native.yml, `verify`). The GraalVM CE archives are pinned by sha256 per platform (GraalVM Community Edition only, never Oracle GraalVM).
"""

from __future__ import annotations

import argparse
import json
import sys

GRAALVM_VERSION = "25.4.4.1.1"

# key -> the build leg. `graalvm_sha256` is the release asset's digest (GitHub API), equal to the release's own <asset>.sha256.
PLATFORMS: dict[str, dict] = {
    "linux-x86_64": {
        "kind": "linux",
        "runner": "ubuntu-latest",
        "container": "quay.io/pypa/manylinux_2_28_x86_64:latest",
        "graalvm_asset": "graalvm-community-jdk-25i4-25.0.4.1.1_linux-x64_bin.tar.gz",
        "graalvm_sha256": "05ccbbe783210b6886ff7b08fcd0b061c5dce4852b05db87284fc0e24abb08e2",
        "plat_re": "manylinux_2_28_x86_64",
        "xmx": "12g",
        "ni_extra": "",
        "macos_target": "",
        "build_minutes": 150,
        "test_minutes": 120,
    },
    "linux-aarch64": {
        "kind": "linux",
        "runner": "ubuntu-24.04-arm",
        "container": "quay.io/pypa/manylinux_2_28_aarch64:latest",
        "graalvm_asset": "graalvm-community-jdk-25i4-25.0.4.1.1_linux-aarch64_bin.tar.gz",
        "graalvm_sha256": "e5f5e2f59643cf96765c741dc00b206f86c69c8c1bf843fe26050c871e0e2dbc",
        "plat_re": "manylinux_2_28_aarch64",
        "xmx": "12g",
        "ni_extra": "",
        "macos_target": "",
        "build_minutes": 150,
        "test_minutes": 120,
    },
    "macos-arm64": {
        "kind": "macos",
        "runner": "macos-15",
        "container": "",
        "graalvm_asset": "graalvm-community-jdk-25i4-25.0.4.1.1_macos-aarch64_bin.tar.gz",
        "graalvm_sha256": "4ec9932aa4aab1afca0ea31982d32d6f956615c61fe21a227b49756b25adda4f",
        "plat_re": "macosx_[0-9]+_[0-9]+_arm64",
        # 7 GB runner: a capped builder heap and two threads; -mmacosx-version-min because the link ignores
        # MACOSX_DEPLOYMENT_TARGET alone
        "xmx": "5g",
        "ni_extra": "-H:NumberOfThreads=2 -H:NativeLinkerOption=-mmacosx-version-min=11.0",
        "macos_target": "11.0",
        "build_minutes": 180,
        "test_minutes": 150,
    },
    "windows-x64": {
        "kind": "windows",
        "runner": "windows-latest",
        "container": "",
        "graalvm_asset": "graalvm-community-jdk-25i4-25.0.4.1.1_windows-x64_bin.zip",
        "graalvm_sha256": "2733ea1331f1a98b05dd55a768b07347051dad48f030dbbfa191b11a2ccf4144",
        "plat_re": "win_amd64",
        "xmx": "12g",
        "ni_extra": "",
        "macos_target": "",
        "build_minutes": 150,
        "test_minutes": 150,
    },
}

# Python versions the wheel supports (the classifiers of native/wheel/pyproject.toml).
ALL_PYTHONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]

# Pythons the wheel supports (classifiers too) that only the `pyver` job covers, because the full parity run installs test dependencies that
# have no wheel for them yet. None today; a new CPython goes here until jpype1, ladybug and the others publish wheels for it. The wheel
# itself is py3-none: the library is loaded with ctypes, so only the pure-Python layer depends on the interpreter.
PYVER_ONLY_PYTHONS: list[str] = []
# Pythons whose pyver leg runs without jpype1, and so without the test files that need it (test-native.yml drops them). None today.
NO_JPYPE_PYTHONS: list[str] = []

# Platforms whose parity run must pass before a pre-release (A.B.C.devN) is published. Windows is the newest wheel and is
# informational for a pre-release; a FINAL release needs all four (see ALL_PLATFORMS and release-native.yml).
PRERELEASE_REQUIRED = ["linux-x86_64", "linux-aarch64", "macos-arm64"]
ALL_PLATFORMS = list(PLATFORMS)

# The `pyver` job of test-native.yml installs the already built linux-x86_64 wheel (py3-none, no rebuild) into every Python below that the
# full parity run of the event does not cover, and runs a subset of the test files there. 3.14t is the free-threaded build of 3.14:
# it is not a classifier of the wheel and has no polars (polars ships abi3 wheels only, which a free-threaded Python cannot install).
FREE_THREADED_PYTHONS = ["3.14t"]
PYVER_NOTE = "gates a release: release-native.yml requires a native-passed-pyver-py<version> marker for each leg of a release"

PULL_REQUEST_PLATFORMS = ["linux-x86_64"]
# The newest Python the full parity suite runs on.
PULL_REQUEST_PYTHONS = [ALL_PYTHONS[-1]]
# The shards of the parity run of a pull request: the suite takes about 9 minutes in one job, and after a native image build
# (9 to 12 minutes, when the pull request changes the library) the shards must be short. With three shards such a pull request
# could wait more than 15 minutes (ArcadeData/arcadedb-python#528). The longest file takes about 1.5 minutes, so more shards than
# this gain little.
PULL_REQUEST_SHARDS = 5
MAIN_PYTHONS = ["3.12", ALL_PYTHONS[-1]]
# The Pythons of the `examples` job (the examples of examples/ against the installed wheel), on every platform of a full-tier run. Not 3.15
# yet: inflate64, pybcj and pyppmd (compiled dependencies of py7zr, which the examples use) publish no cp315 wheel, so the job would compile
# them. A release runs the parity suite on every supported Python, but the examples only on these two.
EXAMPLES_PYTHONS = ["3.12", "3.14"]


def pyver_legs(covered: list[str]) -> list[dict]:
    """The legs of the cheap Python-version job: every supported Python that `covered` (the full parity run) leaves out, and the free-threaded 3.14t."""
    return [
        {
            "python": py,
            "freethreaded": py in FREE_THREADED_PYTHONS,
            "polars": py not in FREE_THREADED_PYTHONS,
            "jpype": py not in NO_JPYPE_PYTHONS,
        }
        for py in ALL_PYTHONS + PYVER_ONLY_PYTHONS + FREE_THREADED_PYTHONS
        if py not in covered
    ]


def select(event: str) -> dict:
    if event == "pull_request_full":
        event = "push"
    if event == "pull_request":
        platforms, pythons = PULL_REQUEST_PLATFORMS, PULL_REQUEST_PYTHONS
    elif event in ("push", "schedule", "workflow_dispatch"):
        platforms, pythons = ALL_PLATFORMS, MAIN_PYTHONS
    elif event == "release":
        platforms, pythons = ALL_PLATFORMS, ALL_PYTHONS
    else:
        raise ValueError(f"unknown event {event!r}")
    build = [{"key": k, **PLATFORMS[k]} for k in platforms]
    test = [
        {
            "key": k,
            "runner": PLATFORMS[k]["runner"],
            "python": py,
            "test_minutes": PLATFORMS[k]["test_minutes"],
        }
        for k in platforms
        for py in pythons
    ]
    # the examples have their own Pythons: not every one of them is a parity Python of every event
    examples = [
        {
            "key": k,
            "runner": PLATFORMS[k]["runner"],
            "python": py,
            "test_minutes": PLATFORMS[k]["test_minutes"],
        }
        for k in platforms
        for py in EXAMPLES_PYTHONS
    ]
    pyver = pyver_legs(pythons)
    if event == "pull_request":
        # The fast tier is one platform and one Python: the other Pythons (the `pyver` job) and the examples, the slowest job (about
        # 20 minutes), run on main, every night, on a manual run and for a release (where 3.14t is a gate).
        # test-native.yml skips a job when its list is empty.
        pyver, examples = [], []
        test = [
            {
                **leg,
                "shard": f"{i}/{PULL_REQUEST_SHARDS}",
                "suffix": f"-shard{i}",
            }
            for leg in test
            for i in range(1, PULL_REQUEST_SHARDS + 1)
        ]
    return {
        "build": build,
        "test": test,
        "pyver": pyver,
        "examples": examples,
    }


def combined_legs(event: str) -> list[dict]:
    """The platforms of test-native-combined.yml (the combined image, #660): the Linux legs of the event. Its build and export check
    are for Linux only, so macOS and Windows have no leg yet."""
    return [leg for leg in select(event)["build"] if leg["kind"] == "linux"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "event",
        choices=[
            "pull_request",
            "pull_request_full",
            "push",
            "schedule",
            "workflow_dispatch",
            "release",
        ],
    )
    ap.add_argument(
        "--combined",
        action="store_true",
        help="print the platforms and the GraalVM version of test-native-combined.yml",
    )
    a = ap.parse_args(argv)
    if a.combined:
        legs = combined_legs(a.event)
        print(f"combined={json.dumps(legs, separators=(',', ':'))}")
        print(f"graalvm={GRAALVM_VERSION}")
        return 0
    chosen = select(a.event)
    print(f"build={json.dumps(chosen['build'], separators=(',', ':'))}")
    print(f"test={json.dumps(chosen['test'], separators=(',', ':'))}")
    print(f"pyver={json.dumps(chosen['pyver'], separators=(',', ':'))}")
    print(f"examples={json.dumps(chosen['examples'], separators=(',', ':'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
