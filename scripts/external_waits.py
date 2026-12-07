#!/usr/bin/env python3
"""Daily probes for two waits on other projects (ArcadeData/arcadedb-python#535 and #562).

usage:
    external_waits.py probe  [--publish] [--github-output FILE] [--simulate py315|jpype|both] [--jpype-version V]
    external_waits.py report WAIT --key KEY --steps JSON [--publish] [--summary FILE]

Each wait is an open issue that says "do this when the other project has done that". `probe` checks the condition with the PyPI JSON
API and the public GitHub API (standard library and `gh` only, no secret, no model), and tells the workflow which test jobs to run.

  py315   #535  inflate64, pybcj and pyppmd (the compiled dependencies of py7zr, which the examples need) each publish a wheel for
                CPython 3.15 on the four platforms of the example legs. Then the examples run on 3.15 once.
  jpype   #562  a JPype release on PyPI that contains jpype-project/jpype#1499 (merge commit FIX_COMMIT, the fix of jpype#1496 and
                jpype#1497): the commit is an ancestor of the release tag. Then the SIGINT and SIGTERM tests run on that release with
                the two workarounds of the bindings switched off (and once with them on, as the control).

De-duplication: a condition that holds is reported once. The comment that says so carries a hidden marker with the state that
fired it (`<!-- external-waits:py315:inflate64=1.0.5,... -->`), and a run that finds the marker in a comment of the open issue does
nothing. A new release of one of the packages changes the state and so reports again. A closed issue is never written to: closing it
is how a person says the wait is over. `report` adds the result of the test job to the same issue as a second comment.

`--simulate` pretends the condition holds (for a test of the workflow) and writes nothing to GitHub.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess  # nosec B404 - fixed `gh` calls, no shell
import sys
import urllib.error
import urllib.request

PY315_ISSUE = 535
JPYPE_ISSUE = 562
PY315_PACKAGES = ("inflate64", "pybcj", "pyppmd")
# The platforms of the example legs (scripts/select_matrix.py RUNNERS); a wheel must exist for each.
PLATFORMS = ("linux-x86_64", "linux-aarch64", "macos-arm64", "windows-amd64")
JPYPE_REPO = "jpype-project/jpype"
FIX_COMMIT = "185ee6b627"  # jpype-project/jpype#1499, merged 2026-12-01
MARKER = "<!-- external-waits:{wait}:{key} -->"


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": "arcadedb-python-external-waits"}
    )  # noqa: S310
    with urllib.request.urlopen(
        request, timeout=30
    ) as response:  # nosec B310 - fixed https URL
        return json.load(response)


def gh_api(path: str, *args: str) -> str:
    result = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
        ["gh", "api", path, *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"gh api {path}: {result.stderr.strip()}")
    return result.stdout


# --- wheels for CPython 3.15 ---------------------------------------------------------------------------------------------


def wheel_tags(filename: str) -> tuple[str, str, str] | None:
    """(python tag, abi tag, platform tag) of a wheel file name, or None for anything else."""
    if not filename.endswith(".whl"):
        return None
    parts = filename[: -len(".whl")].split("-")
    if len(parts) < 5:
        return None
    return parts[-3], parts[-2], parts[-1]


def covers_cp315(python_tag: str, abi_tag: str) -> bool:
    """True when a wheel with these tags installs on CPython 3.15 (the regular build, not the free-threaded `t` one)."""
    for tag in python_tag.split("."):
        if tag == "cp315" and abi_tag.split(".")[0] in ("cp315", "abi3"):
            return True
        match = re.fullmatch(r"cp3(\d+)", tag)
        if match and int(match.group(1)) <= 15 and "abi3" in abi_tag.split("."):
            return True
        if tag in ("py3", "py315") and abi_tag == "none":
            return True
    return False


def platforms_of(platform_tag: str) -> set[str]:
    found = set()
    for tag in platform_tag.split("."):
        if tag == "any":
            found.update(PLATFORMS)
        elif tag.startswith("manylinux") and tag.endswith("x86_64"):
            found.add("linux-x86_64")
        elif tag.startswith("manylinux") and tag.endswith("aarch64"):
            found.add("linux-aarch64")
        elif tag.startswith("macosx") and (
            tag.endswith("arm64") or tag.endswith("universal2")
        ):
            found.add("macos-arm64")
        elif tag == "win_amd64":
            found.add("windows-amd64")
    return found


def covered_platforms(filenames: list[str]) -> set[str]:
    covered: set[str] = set()
    for name in filenames:
        tags = wheel_tags(name)
        if tags and covers_cp315(tags[0], tags[1]):
            covered |= platforms_of(tags[2])
    return covered


def check_py315() -> dict:
    """The state of the three packages: version, platforms with a cp315 wheel, and whether all three are complete."""
    rows = {}
    for package in PY315_PACKAGES:
        data = fetch_json(f"https://pypi.org/pypi/{package}/json")
        files = [f["filename"] for f in data["urls"] if not f.get("yanked")]
        rows[package] = {
            "version": data["info"]["version"],
            "platforms": sorted(covered_platforms(files)),
        }
    fired = all(set(row["platforms"]) == set(PLATFORMS) for row in rows.values())
    key = ",".join(f"{p}={rows[p]['version']}" for p in PY315_PACKAGES)
    return {"fired": fired, "key": key, "rows": rows}


def py315_table(state: dict) -> str:
    lines = [
        "| Package | Latest release | Platforms with a CPython 3.15 wheel |",
        "| --- | --- | --- |",
    ]
    for package, row in state["rows"].items():
        lines.append(
            f"| `{package}` | {row['version']} | {', '.join(row['platforms']) or 'none'} |"
        )
    return "\n".join(lines)


# --- a JPype release with the fix ----------------------------------------------------------------------------------------


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def stable_versions(releases: dict) -> list[str]:
    """Release versions (A.B.C) of a PyPI `releases` mapping that have a file that is not yanked, newest first."""
    found = []
    for version, files in releases.items():
        if re.fullmatch(r"\d+(\.\d+)*", version) and any(
            not f.get("yanked") for f in files
        ):
            found.append(version)
    return sorted(found, key=version_key, reverse=True)


def release_has_fix(version: str) -> bool:
    """True when FIX_COMMIT is an ancestor of the tag `v<version>` (compare base...head is `ahead` or `identical`)."""
    try:
        status = gh_api(
            f"repos/{JPYPE_REPO}/compare/{FIX_COMMIT}...v{version}", "--jq", ".status"
        ).strip()
    except RuntimeError as error:
        print(f"jpype {version}: no tag to compare ({error})")
        return False
    return status in ("ahead", "identical")


def check_jpype() -> dict:
    data = fetch_json("https://pypi.org/pypi/jpype1/json")
    versions = stable_versions(data["releases"])
    newest = versions[
        0
    ]  # the release users get; an older one cannot have a fix that the newest lacks
    if release_has_fix(newest):
        return {"fired": True, "key": newest, "version": newest, "latest": newest}
    return {"fired": False, "key": newest, "version": None, "latest": newest}


# --- the issues ----------------------------------------------------------------------------------------------------------


def issue_state(repo: str, number: int) -> tuple[str, list[str]]:
    state = gh_api(f"repos/{repo}/issues/{number}", "--jq", ".state").strip()
    bodies = gh_api(
        f"repos/{repo}/issues/{number}/comments", "--paginate", "--jq", ".[].body"
    )
    return state, [bodies]


def post_comment(repo: str, number: int, body: str) -> None:
    gh_api(
        f"repos/{repo}/issues/{number}/comments",
        "--method",
        "POST",
        "-f",
        f"body={body}",
        "--jq",
        ".html_url",
    )


def run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


def fired_comment_py315(state: dict) -> str:
    return (
        f"{MARKER.format(wait='py315', key=state['key'])}\n"
        "The daily probe found a wheel for CPython 3.15 on every example platform for all three packages:\n\n"
        f"{py315_table(state)}\n\n"
        f"The examples now run once on Python 3.15 (linux/amd64, the wheel of the newest run on `main`): [run]({run_url()}). "
        "The result follows in the next comment. After that, add 3.15 to `EXAMPLES_PYTHONS` in `scripts/select_matrix.py`, "
        "update `tests/test_select_matrix.py` and `development/ci.adoc`, and close this issue. "
        "The probe never writes to a closed issue."
    )


def fired_comment_jpype(state: dict) -> str:
    return (
        f"{MARKER.format(wait='jpype', key=state['key'])}\n"
        f"The daily probe found JPype {state['version']} on PyPI. It contains jpype-project/jpype#1499 "
        f"(`{FIX_COMMIT}` is an ancestor of the tag `v{state['version']}`).\n\n"
        f"`tests/test_sigint.py` and `tests/test_python_function_interrupt.py` now run on JPype {state['version']} with the "
        "workarounds off, and once with them on as the control: "
        f"[run]({run_url()}). The result follows in the next comment. "
        "The oldest JPype the package allows does not have the fix, so a workaround may have to stay for it. "
        "The probe never writes to a closed issue."
    )


def probe(args: argparse.Namespace) -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "ArcadeData/arcadedb-python")
    outputs = {
        "py315": "false",
        "jpype": "false",
        "jpype-version": "",
        "py315-key": "",
        "jpype-key": "",
    }
    simulate = args.simulate
    publish = args.publish and not simulate

    state = check_py315()
    print("py315:", state["key"])
    print(py315_table(state))
    jpype = check_jpype()
    print(
        "jpype: newest release",
        jpype["latest"],
        "fix in a release:",
        jpype["version"] or "none",
    )

    if simulate in ("py315", "both"):
        outputs.update({"py315": "true", "py315-key": "simulated"})
    elif state["fired"]:
        outputs.update(
            decide(repo, PY315_ISSUE, "py315", state, fired_comment_py315, publish)
        )

    if simulate in ("jpype", "both"):
        outputs.update(
            {
                "jpype": "true",
                "jpype-version": args.jpype_version,
                "jpype-key": "simulated",
            }
        )
    elif jpype["fired"]:
        outputs.update(
            decide(repo, JPYPE_ISSUE, "jpype", jpype, fired_comment_jpype, publish)
        )
        if outputs["jpype"] == "true":
            outputs["jpype-version"] = jpype["version"]

    for name, value in outputs.items():
        print(f"{name}={value}")
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as handle:
            for name, value in outputs.items():
                handle.write(f"{name}={value}\n")
    return 0


def decide(repo, number, wait, state, make_comment, publish) -> dict:
    """The outputs for a wait whose condition holds: fire when the issue is open and has no marker for this state."""
    marker = MARKER.format(wait=wait, key=state["key"])
    issue, bodies = issue_state(repo, number)
    if issue != "open":
        print(
            f"{wait}: the condition holds, but issue #{number} is {issue}: nothing to do"
        )
        return {}
    if any(marker in body for body in bodies):
        print(f"{wait}: already reported on #{number} for {state['key']}")
        return {}
    print(f"{wait}: the condition holds and #{number} has no report for {state['key']}")
    if publish:
        post_comment(repo, number, make_comment(state))
    return {wait: "true", f"{wait}-key": state["key"]}


# --- the result of a test job --------------------------------------------------------------------------------------------


def outcome(steps: dict, step_id: str) -> str:
    return steps.get(step_id, {}).get("outcome", "not run")


def result_body(wait: str, key: str, steps: dict) -> str:
    link = f"[run]({run_url()})"
    if wait == "py315":
        table = ["| Step | Result |", "| --- | --- |"]
        for step_id, label in (
            ("env", "Install the wheel and the example dependencies"),
            ("data", "Download the datasets"),
            ("run", "Run the examples"),
        ):
            table.append(f"| {label} | {outcome(steps, step_id)} |")
        counts = steps.get("run", {}).get("outputs", {}) or {}
        extra = ""
        if counts:
            extra = (
                f"\n\nExamples: {counts.get('passed', '?')} passed, {counts.get('failed', '?')} failed, "
                f"{counts.get('skipped', '?')} skipped of {counts.get('total', '?')}."
            )
        green = all(outcome(steps, s) == "success" for s in ("env", "data", "run"))
        verdict = (
            "The examples pass on Python 3.15."
            if green
            else "The examples do not pass on Python 3.15 yet; the log of the run says why."
        )
        return (
            f"Result of the Python 3.15 examples ({key}): {verdict} {link}\n\n"
            + "\n".join(table)
            + extra
        )
    table = [
        "| Run | Result |",
        "| --- | --- |",
        f"| With the workarounds on (control) | {outcome(steps, 'wk_on')} |",
        f"| With the workarounds off | {outcome(steps, 'wk_off')} |",
    ]
    if outcome(steps, "wk_off") == "success":
        verdict = "Both tests pass with the workarounds off, so they can go for this JPype and stay only for the older ones."
    else:
        verdict = "A test fails with the workarounds off, so they stay; the log of the run says which."
    return f"Result on JPype {key}: {verdict} {link}\n\n" + "\n".join(table)


def report(args: argparse.Namespace) -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "ArcadeData/arcadedb-python")
    number = PY315_ISSUE if args.wait == "py315" else JPYPE_ISSUE
    body = result_body(args.wait, args.key, json.loads(args.steps))
    print(body)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(body + "\n")
    if args.publish:
        post_comment(repo, number, body)
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument(
        "--publish",
        action="store_true",
        help="comment on the issue when a condition holds",
    )
    p.add_argument("--github-output")
    p.add_argument(
        "--simulate",
        choices=["py315", "jpype", "both"],
        help="pretend the condition holds; writes nothing",
    )
    p.add_argument(
        "--jpype-version",
        default="1.8.1",
        help="the JPype release the simulated jpype wait tests",
    )
    p.set_defaults(func=probe)
    r = sub.add_parser("report")
    r.add_argument("wait", choices=["py315", "jpype"])
    r.add_argument("--key", required=True)
    r.add_argument(
        "--steps", required=True, help="the `steps` context of the job as JSON"
    )
    r.add_argument("--publish", action="store_true")
    r.add_argument("--summary")
    r.set_defaults(func=report)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
