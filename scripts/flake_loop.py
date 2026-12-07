#!/usr/bin/env python3
"""Flake loop: run the parity harness on a few test files again and again, and count how often each one fails (#409, #295, #352).

usage:
  flake_loop.py run --repo DIR --out DIR --count N [--files a.py,b.py] [--leg NAME]
  flake_loop.py merge DIR [--summary FILE]

`run` calls native/wheel/parity_wheel.py N times, each time on a fresh process per file and without the Windows crash retry (a crash
is a result here, not something to hide), and keeps one record per iteration: the counts of the TOTAL row, the failing tests, the
tests that passed only after the rerun of the known engine race of #409 (tests/conftest.py), and the crash events. It writes
DIR/flake-loop-<leg>.json. The Python that runs this script must be the one with the wheel installed (`uv run --with <wheel>`).

`merge` reads every flake-loop-*.json under DIR (one for each leg of the workflow) and prints the totals: iterations, file runs,
tests that failed, died or timed out, and tests that met the race (they passed on a rerun, or failed all of their runs). A test body
that met the race on its first run is a miss of the property under test even when the rerun hid it, so it counts as one.

Exit status: `run` exits 0 when the loop ran to its end, whatever it found (the count is the result). `merge` exits 1 when a test
failed, died or timed out in any iteration.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess  # nosec B404 - runs this repository's own harness with a fixed argument list
import sys
import time

HARNESS = os.path.join("native", "wheel", "parity_wheel.py")
DEFAULT_FILES = "test_vector_read_your_writes.py,test_vector.py"


def read_total(tsv: str) -> dict[str, int]:
    """The counts of the TOTAL row and its status column (timeouts, crashes, flaky_race)."""
    out: dict[str, int] = {}
    with open(tsv, encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if cols[0] != "TOTAL":
                continue
            for key, val in zip(
                ("passed", "failed", "error", "notyet", "na_jvm", "skipped"),
                cols[1:7],
                strict=False,
            ):
                out[key] = int(val)
            for token in cols[7].split():
                key, _, value = token.partition("=")
                if value.isdigit():
                    out[key] = int(value)
    return out


def read_failing(tsv: str) -> list[str]:
    """`file [status] failing tests` for each row of a file that has a status (timeout, crash) or a failing test."""
    rows = []
    with open(tsv, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if cols[0] != "TOTAL" and len(cols) > 8 and (cols[7] or cols[8]):
                rows.append(f"{cols[0]} [{cols[7]}] {cols[8]}")
    return rows


def run(args: argparse.Namespace) -> int:
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    iterations = []
    started = time.time()
    for i in range(1, args.count + 1):
        d = os.path.join(out, f"iter-{i:04d}")
        os.makedirs(d, exist_ok=True)
        tsv = os.path.join(d, "parity.tsv")
        r = subprocess.run(  # nosec B603 - fixed argument list
            [
                sys.executable,
                os.path.join(args.repo, HARNESS),
                "--repo",
                args.repo,
                "--out",
                tsv,
                "--files",
                args.files,
                "--timeout",
                str(args.timeout),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        rec: dict = {
            "iteration": i,
            "harness_exit": r.returncode,
            "seconds": round(time.time() - started),
        }
        if os.path.exists(tsv):
            rec["total"] = read_total(tsv)
            rec["failing"] = read_failing(tsv)
            meta = os.path.splitext(tsv)[0] + ".meta.json"
            if os.path.exists(meta):
                with open(meta, encoding="utf-8") as fh:
                    m = json.load(fh)
                rec["race_events"] = m.get("race_events", [])
                rec["crash_events"] = m.get("crash_events", [])
                rec["wheel_version"] = m.get("wheel_version", "")
        else:
            rec["no_result"] = (r.stdout[-1500:] + r.stderr[-1500:]).strip()
        iterations.append(rec)
        t = rec.get("total", {})
        counts = sum(t.get(k, 0) for k in ("failed", "error", "timeouts", "crash"))
        bad = (
            rec.get("failing")
            or rec.get("no_result")
            or rec.get("race_events")
            or counts
        )
        print(
            f"iteration {i}/{args.count} exit {r.returncode} {'HIT ' + json.dumps(bad)[:300] if bad else 'clean'}",
            flush=True,
        )
        if (
            not bad
        ):  # keep the logs of the iterations that found something, drop the rest
            for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
                if os.path.isfile(p) and not p.endswith("parity.tsv"):
                    os.remove(p)
    with open(
        os.path.join(out, f"flake-loop-{args.leg}.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(
            {
                "leg": args.leg,
                "files": args.files,
                "count": args.count,
                "iterations": iterations,
            },
            fh,
            indent=1,
        )
    return 0


def merge(args: argparse.Namespace) -> int:
    legs = []
    for path in sorted(
        glob.glob(os.path.join(args.dir, "**", "flake-loop-*.json"), recursive=True)
    ):
        with open(path, encoding="utf-8") as fh:
            legs.append(json.load(fh))
    its = [it for leg in legs for it in leg["iterations"]]
    tot = {
        k: 0 for k in ("passed", "failed", "error", "timeouts", "crash", "flaky_race")
    }
    races = failing = no_result = 0
    race_tests: dict[str, int] = {}
    for it in its:
        t = it.get("total", {})
        for k in tot:
            tot[k] += t.get(k, 0)
        for ev in it.get("race_events", []):
            races += 1
            key = f"{ev['file']}::{ev['test']}"
            race_tests[key] = race_tests.get(key, 0) + 1
        failing += len(it.get("failing", []))
        no_result += 1 if "no_result" in it else 0
    wheel = next((it["wheel_version"] for it in its if it.get("wheel_version")), "")
    lines = [
        "## Flake loop",
        "",
        f"Wheel `{wheel}`, files `{legs[0]['files'] if legs else ''}`, {len(legs)} leg(s), {len(its)} iterations, one fresh process per file and iteration.",
        "",
        "| figure | count |",
        "|---|---:|",
        f"| iterations | {len(its)} |",
        f"| tests passed | {tot['passed']} |",
        f"| tests that failed | {tot['failed']} |",
        f"| tests that errored | {tot['error']} |",
        f"| file runs that timed out | {tot['timeouts']} |",
        f"| file runs that died without a result (crash) | {tot['crash']} |",
        f"| iterations with no result at all | {no_result} |",
        f"| tests that met the known race and passed on a rerun (#409) | {races} |",
        "",
    ]
    if race_tests:
        lines += ["| test | iterations in which it met the race |", "|---|---:|"]
        lines += [f"| `{k}` | {v} |" for k, v in sorted(race_tests.items())]
        lines.append("")
    hard = tot["failed"] + tot["error"] + tot["timeouts"] + tot["crash"] + no_result
    lines.append(
        f"Misses of the property under test: {races + tot['failed']} in {len(its)} iterations ({races} hidden by the rerun, {tot['failed']} not)."
    )
    lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 1 if hard else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--count", type=int, required=True)
    r.add_argument("--files", default=DEFAULT_FILES)
    r.add_argument("--leg", default="1")
    r.add_argument("--timeout", type=int, default=900)
    m = sub.add_parser("merge")
    m.add_argument("dir")
    m.add_argument("--summary", default="")
    args = ap.parse_args(argv)
    return run(args) if args.cmd == "run" else merge(args)


if __name__ == "__main__":
    sys.exit(main())
