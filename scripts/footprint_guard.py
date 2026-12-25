#!/usr/bin/env python3
"""Memory-footprint guard: anonymous memory of a wheel at four small sizes, against the last release (ArcadeData/arcadedb-python#346).

usage: footprint_guard.py BACKEND CANDIDATE [--baseline SPEC] [--reps N] [--max-over-mib X] [--ceilings] [--json FILE] [--summary FILE]

BACKEND    jvm (package arcadedb-jvm) or native (package arcadedb)
CANDIDATE  a wheel file, or a version of the package on PyPI (26.12.1.dev2)
--baseline the wheel to compare with: a wheel file or a version; default the newest release on PyPI that is older than the candidate
           (a release is A.B.C or A.B.C.postN, never a .devN)

For each scenario of scripts/footprint_probe.py (an empty database, 1,000 rows, 10,000 rows, an Arrow load with a 96-wide float32
vector column) it runs a fresh process per engine, `--reps` times with the engine order rotated by the repetition: bare Python,
SQLite, DuckDB, the baseline wheel and the candidate wheel. The figure is VmHWM (the peak resident set) at the end of the process, in
MiB, mean of the repetitions. The guard gates RssAnon (anonymous memory: what the wheel allocates) at the same point: the candidate's
mean must be at most --max-over-mib above the baseline's in every scenario, and with --ceilings at most its ceiling (CEILING_MIB). VmHWM, RssFile (mapped pages of the library, which grow
whenever the engine ships more code) and the size of libarcadedb.so (native) are reported beside it and not gated. The guard also fails
when a run reports a wrong row count. Bytes only: nothing is timed. The baseline runs on the same machine in the same
job, so the machine's kernel and runner type cancel out; only the run-to-run spread of one wheel is left, which the threshold must
exceed (docs: development/ci.adoc, "Memory footprint").

Linux only. Needs `uv` on the PATH. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess  # nosec B404 - fixed commands (uv, this repository's probe), no untrusted input
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE / "footprint_probe.py"

PACKAGES = {"jvm": "arcadedb-jvm", "native": "arcadedb"}
SCENARIOS = ["empty", "rows1k", "rows10k", "arrow96"]
# The versions of the Python-side libraries are pinned so that the figures of two runs differ by the wheel only. Raise them together.
LIBS = ["numpy==2.5.5", "pyarrow==26.0.1"]
REFERENCE_LIBS = ["duckdb==2.0.1"]
PYTHON = "3.12"

# How many MiB over the newest release a wheel may be before the guard fails, per backend. Measured on hosted ubuntu-24.04 runners
# (2026-12-07, five A/A legs per backend: the same release as candidate and baseline, medians of three fresh processes per cell, four scenarios):
# the difference of the two medians was at most 0.2 MiB for native and at most 4.2 MiB (standard deviation 1.7) for jvm. The limit is
# about twice the largest difference seen. development/ci.adoc, "Memory footprint", has the table.
# The guard compares means, not medians: the processes of one JVM wheel end on one of two levels, about 12 MiB apart, in the Arrow cell, and
# a median jumps from one level to the other when a few processes change sides, where a mean moves a little.
THRESHOLD_MIB = {"jvm": 8.0, "native": 3.0}

# MiB of anonymous memory (RssAnon) over the newest release that the current wheel is known to hold, per (backend, scenario), each with the
# issue that tracks it. The limit of such a cell is the figure here plus THRESHOLD_MIB. The table may only shrink: a fix lowers a figure,
# and the line goes when it reaches 0. A cell that is not here has 0. It is empty now: the JVM lines measured against 26.11.1.post4 went
# once 26.12.1 and 26.12.1.post1 held that memory themselves.
ACCEPTED_OVER_MIB: dict[tuple[str, str], float] = {}

# The memory target per package (#346): the most anonymous memory (MiB, mean of the cell) a wheel may hold, whatever the last release
# holds. The relative limit above lets every release add its threshold to the one before; this one does not move by itself. Set on
# 2026-12-25 from four runs of footprint.yml per wheel of main on separate hosted runners: native 26.6, 36.1, 72.6 and 99.7 to 99.8 in every
# run; jvm 97.1 to 97.7, 117.7 to 121.1, 180.6 to 183.5 and 196.0 to 204.0. Each target is above the highest by more than THRESHOLD_MIB.
# They hold for that runner only (x86-64, 16 GB; the JVM's default heap, and so its figure, follows the RAM of the machine), so they are
# checked with --ceilings, which footprint.yml passes. A change that raises what the runner holds (a new Python or LIBS pin, a new runner
# image) or a wheel that needs more raises the figure in the same pull request, with the reason.
CEILING_MIB: dict[tuple[str, str], float] = {
    ("native", "empty"): 30.0,
    ("native", "rows1k"): 40.0,
    ("native", "rows10k"): 76.0,
    ("native", "arrow96"): 105.0,
    ("jvm", "empty"): 108.0,
    ("jvm", "rows1k"): 130.0,
    ("jvm", "rows10k"): 195.0,
    ("jvm", "arrow96"): 215.0,
}


def ceilings_for(backend: str) -> dict[str, float]:
    """The targets of one backend, per scenario."""
    return {sc: v for (b, sc), v in CEILING_MIB.items() if b == backend}


VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:\.(dev|post)(\d+))?$")


def version_key(version: str) -> tuple[int, int, int, int, int]:
    """Order of A.B.C.devN < A.B.C < A.B.C.postN < the next A.B.C. Raises ValueError for any other form (aN, bN, rcN, local)."""
    m = VERSION_RE.match(version)
    if not m:
        raise ValueError(f"not A.B.C, A.B.C.devN or A.B.C.postN: {version!r}")
    a, b, c, kind, n = m.groups()
    phase = {None: 0, "dev": -1, "post": 1}[kind]
    return int(a), int(b), int(c), phase, int(n or 0)


def is_release(version: str) -> bool:
    return version_key(version)[3] >= 0


def newest_release_before(versions: list[str], candidate: str) -> str:
    """The newest release (not a devN) among versions that is older than candidate."""
    limit = version_key(candidate)
    usable = []
    for v in versions:
        try:
            key = version_key(v)
        except ValueError:
            continue
        if key[3] >= 0 and key < limit:
            usable.append((key, v))
    if not usable:
        raise ValueError(
            f"no release older than {candidate} among {len(versions)} versions"
        )
    return max(usable)[1]


def wheel_version(wheel: str) -> str:
    """The version in a wheel file name: name-version-tags.whl."""
    return os.path.basename(wheel).split("-")[1]


def pypi_versions(package: str) -> list[str]:
    url = f"https://pypi.org/pypi/{package}/json"
    with urllib.request.urlopen(url, timeout=60) as r:  # nosec B310 - fixed https URL
        return list(json.load(r)["releases"])


def with_args(package: str, spec: str) -> list[str]:
    """uv arguments that put one wheel in the environment: a file, or a version from PyPI."""
    if spec.endswith(".whl"):
        return ["--with", str(Path(spec).resolve())]
    return ["--with", f"{package}=={spec}"]


def uv_run(withs: list[str], args: list[str], **kw) -> subprocess.CompletedProcess:
    cmd = [
        "uv",
        "run",
        "--no-project",
        "--python",
        PYTHON,
        *withs,
        "python",
        "-I",
        *args,
    ]
    return subprocess.run(
        cmd, capture_output=True, text=True, check=False, **kw
    )  # nosec B603 B607


def measure(withs: list[str], engine: str, scenario: str) -> dict:
    """One fresh process: its memory in MiB at its end (peak, anonymous, file-backed, libarcadedb.so), and whether its row count was right."""
    with tempfile.TemporaryDirectory(prefix="footprint-") as d:
        r = uv_run(withs, [str(PROBE), engine, scenario, d])
    line = next(
        (x for x in reversed(r.stdout.splitlines()) if x.startswith('{"engine"')), None
    )
    if r.returncode != 0 or line is None:
        raise RuntimeError(
            f"{engine}/{scenario} failed (exit {r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
        )
    d_ = json.loads(line)
    return {
        "peak_mib": d_["end_kb"]["VmHWM"] / 1024,
        "rss_mib": d_["end_kb"]["VmRSS"] / 1024,
        "anon_mib": d_["end_kb"]["RssAnon"] / 1024,
        "file_mib": d_["end_kb"]["RssFile"] / 1024,
        "lib_mib": d_["lib_bytes"] / 1048576,
        "valid": d_["rows"] == d_["expect_rows"],
        "rows": d_["rows"],
        "expect_rows": d_["expect_rows"],
    }


def mean_range(values: list[float]) -> tuple[float, float, float]:
    return statistics.fmean(values), min(values), max(values)


def compare(
    runs: dict,
    scenarios: list[str],
    threshold: float,
    accepted: dict[str, float] | None = None,
    ceilings: dict[str, float] | None = None,
) -> tuple[list[dict], bool]:
    """Per scenario: candidate mean minus baseline mean of the anonymous memory in MiB, whether it is within the limit (accepted + threshold),
    and whether the candidate mean is at or under its ceiling."""
    rows, ok = [], True
    for sc in scenarios:
        c = statistics.fmean(r["anon_mib"] for r in runs[("candidate", sc)])
        b = statistics.fmean(r["anon_mib"] for r in runs[("baseline", sc)])
        over = c - b
        known = (accepted or {}).get(sc, 0.0)
        limit = known + threshold
        ceiling = (ceilings or {}).get(sc)
        passed = over <= limit and (ceiling is None or c <= ceiling)
        ok = ok and passed
        rows.append(
            {
                "scenario": sc,
                "candidate": c,
                "baseline": b,
                "over": over,
                "accepted": known,
                "limit": limit,
                "ceiling": ceiling,
                "passed": passed,
            }
        )
    return rows, ok


def summary_markdown(args, cand_v, base_v, runs, verdict, ok, engines) -> str:
    out = [f"## Memory footprint, {args.backend} wheel", ""]
    out.append(
        f"Candidate `{PACKAGES[args.backend]} {cand_v}` against the last release `{base_v}`, in MiB, mean of the fresh processes of the "
        f"cell [min, max] ({args.reps} each, more for a cell that was over and measured again). The gate is anonymous memory (RssAnon): a "
        f"cell fails when it is more than {args.max_over_mib:g} MiB over the release, beyond the figure accepted for it, or above its "
        "ceiling where one is shown. Peak resident set "
        "(VmHWM), file-backed pages (RssFile) and the size of `libarcadedb.so` are reported and not gated."
    )
    for title, key in (
        ("Anonymous memory (RssAnon), gated", "anon_mib"),
        ("Peak resident set (VmHWM), not gated", "peak_mib"),
        ("File-backed pages (RssFile), not gated", "file_mib"),
    ):
        out += [
            "",
            f"{title}:",
            "",
            "| engine | " + " | ".join(SCENARIOS) + " |",
            "|---|" + "---:|" * len(SCENARIOS),
        ]
        for e in engines:
            cells = []
            for sc in SCENARIOS:
                m, lo, hi = mean_range([r[key] for r in runs[(e, sc)]])
                cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]")
            out.append(f"| {e} | " + " | ".join(cells) + " |")
    out += ["", "Size of `libarcadedb.so` in MiB (not gated, 0 = none mapped):", ""]
    out += ["| build | size |", "|---|---:|"]
    for e in ("baseline", "candidate"):
        out.append(
            f"| {e} | {statistics.median(r['lib_mib'] for r in runs[(e, 'empty')]):.1f} |"
        )
    out += [
        "",
        "| scenario | candidate | release | over (MiB) | accepted | limit | ceiling | |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in verdict:
        out.append(
            f"| {v['scenario']} | {v['candidate']:.1f} | {v['baseline']:.1f} | {v['over']:+.1f} | {v['accepted']:g} | {v['limit']:g} | "
            f"{'-' if v['ceiling'] is None else format(v['ceiling'], 'g')} | {'ok' if v['passed'] else 'OVER'} |"
        )
    out += ["", "Result: " + ("within the limit." if ok else "OVER THE LIMIT."), ""]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("backend", choices=sorted(PACKAGES))
    ap.add_argument("candidate")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument(
        "--confirm-reps",
        type=int,
        default=7,
        help="extra repetitions of a scenario that is over its limit, pooled with the first ones; 0 = report at once",
    )
    ap.add_argument("--max-over-mib", type=float, default=None)
    ap.add_argument(
        "--ceilings",
        action="store_true",
        help="also fail a scenario above its CEILING_MIB (the figures of the runner of footprint.yml)",
    )
    ap.add_argument("--json", default="")
    ap.add_argument("--summary", default="")
    args = ap.parse_args(argv)
    if args.max_over_mib is None:
        args.max_over_mib = THRESHOLD_MIB[args.backend]
    package = PACKAGES[args.backend]

    cand_v = (
        wheel_version(args.candidate)
        if args.candidate.endswith(".whl")
        else args.candidate
    )
    if args.baseline:
        base_v = (
            wheel_version(args.baseline)
            if args.baseline.endswith(".whl")
            else args.baseline
        )
    else:
        base_v = newest_release_before(pypi_versions(package), cand_v)
    base_spec = args.baseline or base_v
    print(
        f"{package}: candidate {cand_v}, baseline {base_v}, {args.reps} repetitions",
        flush=True,
    )

    libs = [x for lib in LIBS for x in ("--with", lib)]
    envs = {
        "python": [*libs],
        "sqlite": [*libs],
        "duckdb": [*libs, *[x for lib in REFERENCE_LIBS for x in ("--with", lib)]],
        "baseline": [*with_args(package, base_spec), *libs],
        "candidate": [*with_args(package, args.candidate), *libs],
    }
    probe_engine = {
        "python": "python",
        "sqlite": "sqlite",
        "duckdb": "duckdb",
        "baseline": "arcadedb",
        "candidate": "arcadedb",
    }
    engines = list(envs)

    # one run per environment first, so the environments are built before the first measured process
    for name, w in envs.items():
        measure(w, probe_engine[name], "empty")

    runs: dict[tuple[str, str], list[dict]] = {
        (e, sc): [] for e in engines for sc in SCENARIOS
    }
    bad = []
    for rep in range(args.reps):
        order = engines[rep % len(engines) :] + engines[: rep % len(engines)]
        for sc in SCENARIOS:
            for e in order:
                r = measure(envs[e], probe_engine[e], sc)
                runs[(e, sc)].append(r)
                if not r["valid"]:
                    bad.append(
                        f"{e}/{sc}: {r['rows']} rows, expected {r['expect_rows']}"
                    )
            print(f"rep {rep + 1}/{args.reps} {sc} done", flush=True)

    accepted = {sc: v for (b, sc), v in ACCEPTED_OVER_MIB.items() if b == args.backend}
    ceilings = ceilings_for(args.backend) if args.ceilings else {}
    verdict, ok = compare(runs, SCENARIOS, args.max_over_mib, accepted, ceilings)
    # A JVM process holds more or less memory depending on when its garbage collector ran, so a cell over its limit is measured again,
    # more times, the two wheels alternating, and judged on all of its figures together. Only a cell that stays over fails the guard.
    for v in verdict:
        if v["passed"] or args.confirm_reps <= 0:
            continue
        sc = v["scenario"]
        print(
            f"{sc} is over its limit ({v['candidate']:.1f} MiB, {v['over']:+.1f} on the release): {args.confirm_reps} more repetitions",
            flush=True,
        )
        for rep in range(args.confirm_reps):
            for e in (
                ("baseline", "candidate") if rep % 2 == 0 else ("candidate", "baseline")
            ):
                r = measure(envs[e], probe_engine[e], sc)
                runs[(e, sc)].append(r)
                if not r["valid"]:
                    bad.append(
                        f"{e}/{sc}: {r['rows']} rows, expected {r['expect_rows']}"
                    )
    if any(not v["passed"] for v in verdict) and args.confirm_reps > 0:
        verdict, ok = compare(runs, SCENARIOS, args.max_over_mib, accepted, ceilings)
    text = summary_markdown(args, cand_v, base_v, runs, verdict, ok, engines)
    print(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    data = {
        "backend": args.backend,
        "candidate": cand_v,
        "baseline": base_v,
        "reps": args.reps,
        "limit_mib": args.max_over_mib,
        "verdict": verdict,
        **{
            key: {
                f"{e}/{sc}": [round(r[key], 2) for r in v]
                for (e, sc), v in runs.items()
            }
            for key in ("anon_mib", "peak_mib", "file_mib", "lib_mib")
        },
    }
    # every figure, in the log of the job: the means above hide the spread of the repetitions
    print("::group::all figures (MiB), one per fresh process")
    print("FOOTPRINT-JSON " + json.dumps(data, sort_keys=True))
    print("::endgroup::")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    if bad:
        print("INVALID RUNS:\n" + "\n".join(bad), file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
