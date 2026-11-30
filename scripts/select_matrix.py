#!/usr/bin/env python3
"""Pick the platform x Python legs a CI workflow runs for the event that started it.

The wheels support four platforms and five Python versions.

CI has two tiers. A pull request runs the fast tier: one platform (linux/amd64), one Python (the newest) and no
example legs, so that its checks finish in about 10 minutes (ArcadeData/arcadedb-python#517) and it does not wait
for the macOS and Windows runners the organisation shares with ArcadeData/arcadedb. Every other event runs the full
tier, and a pull request that asks for it (the label `ci:full`, or a Dependabot author; scripts/ci_tier.py decides
and passes the event `pull_request_full`) runs the legs of a push to main.

- `jvm` (test-jvm.yml) runs one leg on a pull request (linux/amd64, the newest Python), cut into
  PULL_REQUEST_SHARDS shards that run side by side (scripts/shard_tests.py), 11 legs on
  a push to main and the nightly schedule, and all 20 for a release (release-jvm.yml calls the workflow with
  `release: true`, which test-jvm.yml passes as the event `release`) and a manual dispatch. The JVM wheel is one
  file for each platform (py3-none-<platform>, built once by the `build` job), so a Python version is a test leg,
  not a build. The 11 legs are all five Pythons on linux/amd64 and the oldest and the newest on the other
  platforms: a bug that depends on the interpreter shows on the ends of the range, and one that depends on the
  platform shows on any version of it. What is published, and a run started by hand before a release, gets every
  combination, like test-native.yml.
- `examples` (test-python-examples.yml) runs no leg on a pull request (the matrix is empty and the workflow skips
  its jobs), also when it changes the examples, and every platform on Python 3.11 to 3.14 (16 legs) on every other
  event. 3.15 has no example leg yet (see EXAMPLES_PYTHONS).

The selection fails open to the full matrix: an event name this script does not know runs everything, never less
(for `jvm` too: only a pull request, a push and the nightly schedule get fewer than 20 legs).

usage:
    select_matrix.py jvm [--event NAME]             # test-jvm.yml: the test legs
    select_matrix.py jvm [--event NAME] --wheels    # test-jvm.yml: the build legs, one for each platform of the test legs
    select_matrix.py examples [--event NAME]        # test-python-examples.yml
    select_matrix.py examples [--event NAME] --wheels   # test-python-examples.yml: the build legs, one for each platform

`--event` defaults to $GITHUB_EVENT_NAME. The output is one line of JSON for
`strategy.matrix`: {"include": [{"platform": ..., "runs-on": ..., "python-version": ...}, ...]}, and with
`--wheels` {"include": [{"platform": ..., "runs-on": ...}, ...]}. A sharded leg (a pull request) also has
"shard" ("I/N", for pytest --shard) and "suffix" ("-shardI", for the name of its artifact).
The names of the jobs stay "Test arcadedb (<platform>, Python <version>)", with ", shard I/N" after the Python
on a sharded leg.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Temporarily limited to four platforms: macOS x86_64 (runner macos-15-intel) is off. Windows ARM64 (runner
# windows-11-arm exists) is off because neither package can be built there: jpype1 1.8.1 ships no win_arm64 wheel
# (win_amd64 only) and GraalVM CE 25.4.4.1.1 has no Windows ARM64 build (windows-x64 only). This is the platform
# column both workflows had before this script.
RUNNERS = {
    "linux/amd64": "ubuntu-24.04",
    "linux/arm64": "ubuntu-24.04-arm",
    "darwin/arm64": "macos-15",
    "windows/amd64": "windows-2025",
}

# Every Python the package supports. tests/test_select_matrix.py compares this with the
# classifiers of pyproject.toml, so adding a version there without adding it here fails.
PYTHONS = ("3.11", "3.12", "3.13", "3.14", "3.15")
OLDEST = PYTHONS[0]
NEWEST = PYTHONS[-1]

# The Pythons of the example legs. 3.15 waits for the example dependencies: inflate64, pybcj and pyppmd (compiled
# dependencies of py7zr, which unpacks the datasets) publish no cp315 wheel yet, so a 3.15 leg would compile them.
# Add 3.15 here when all three do.
EXAMPLES_PYTHONS = ("3.11", "3.12", "3.13", "3.14")

# The legs of `jvm` on a push and the nightly run (and on a pull request that asks for the full tier): all Pythons on linux/amd64
# (the cheap, fast runner and the one most contributors use), the oldest and the newest on the three other platforms (the shape of
# test-native.yml). The wheel is py3-none-<platform>, one file for each platform, so these are test legs against that file, not builds.
JVM_LEGS = {
    "linux/amd64": PYTHONS,
    "linux/arm64": (OLDEST, NEWEST),
    "darwin/arm64": (OLDEST, NEWEST),
    "windows/amd64": (OLDEST, NEWEST),
}

# The events on which `jvm` runs only JVM_LEGS. Every other event (a release, a manual dispatch, an event this
# script does not know) runs every platform x Python combination, so the selection fails open.
JVM_REDUCED_EVENTS = ("push", "schedule")

# The fast tier: the legs of a pull request, one platform (linux/amd64) and one Python, the newest
# (ArcadeData/arcadedb-python#517). The other Pythons and platforms run after the merge (the push to main) and every
# night, and before the merge when the pull request carries the label `ci:full`.
#
# jvm: the newest Python, in shards that run side by side, so that no job of a pull request is long.
# examples: no leg. The examples are the slowest jobs (about 20 to 30 minutes: they build the vectors of a dataset
# and run 30 scripts), so they run in the full tier only, also for a pull request that changes them; their
# platform-specific code (`os.name == "nt"` branches in examples 07 to 12) and the per-platform steps of the
# workflow (a CPU torch index on macOS, UTF-8 on Windows) are covered there too.
FAST_PLATFORM = "linux/amd64"
PULL_REQUEST_LEGS = {
    "jvm": {FAST_PLATFORM: (NEWEST,)},
    "examples": {},
}
# The shards of the one unit-test leg of a pull request: the suite takes about 9 minutes in one job.
PULL_REQUEST_SHARDS = 2
# The event scripts/ci_tier.py passes for a pull request that asks for the full tier: the legs of a push to main.
PULL_REQUEST_FULL = "pull_request_full"

WORKFLOWS = ("jvm", "examples")


def _legs(per_platform: dict[str, tuple[str, ...]]) -> list[dict[str, str]]:
    return [
        {"platform": platform, "runs-on": RUNNERS[platform], "python-version": python}
        for platform in RUNNERS
        for python in per_platform.get(platform, ())
    ]


def _sharded(legs: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    return [
        {**leg, "shard": f"{i}/{count}", "suffix": f"-shard{i}"}
        for leg in legs
        for i in range(1, count + 1)
    ]


def select(workflow: str, event: str) -> dict[str, list[dict[str, str]]]:
    """The `strategy.matrix` of `workflow` ("jvm" or "examples") for `event`."""
    if workflow not in WORKFLOWS:
        raise ValueError(
            f"unknown workflow {workflow!r}; use one of {sorted(WORKFLOWS)}"
        )
    if event == PULL_REQUEST_FULL:
        event = "push"
    if event == "pull_request":
        legs = _legs(PULL_REQUEST_LEGS[workflow])
        return {"include": _sharded(legs, PULL_REQUEST_SHARDS)}
    if workflow == "jvm" and event in JVM_REDUCED_EVENTS:
        return {"include": _legs(JVM_LEGS)}
    pythons = EXAMPLES_PYTHONS if workflow == "examples" else PYTHONS
    return {"include": _legs({platform: pythons for platform in RUNNERS})}


def select_wheels(workflow: str, event: str) -> dict[str, list[dict[str, str]]]:
    """The build legs of `workflow` for `event`: one for each platform that has a test leg, whatever the Python."""
    runners: dict[str, str] = {}
    for leg in select(workflow, event)["include"]:
        runners.setdefault(leg["platform"], leg["runs-on"])
    return {"include": [{"platform": p, "runs-on": r} for p, r in runners.items()]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workflow", choices=sorted(WORKFLOWS))
    parser.add_argument(
        "--event",
        default=os.environ.get("GITHUB_EVENT_NAME", ""),
        help="the event that started the workflow (default: $GITHUB_EVENT_NAME)",
    )
    parser.add_argument(
        "--wheels",
        action="store_true",
        help="print the build legs (one for each platform) instead of the test legs",
    )
    args = parser.parse_args(argv)
    chosen = select_wheels if args.wheels else select
    print(json.dumps(chosen(args.workflow, args.event), separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
