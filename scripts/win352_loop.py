"""TEST ONLY, branch win352-avx-flag-loop, never merged into main (ArcadeData/arcadedb-python#352).

Runs examples/11_vector_index_build.py over and over, one fresh process and JVM per repeat, with the arguments that
scripts/run_examples.sh gives it, in two arms: A without extra JVM flags, B with the AVX flags below.

usage:
  win352_loop.py host   record the CPU and Windows build of the runner; output go=false on a host without AVX-512
  win352_loop.py loop   check the flags in force, time both arms in pairs, then repeat the arm(s) of this job

environment of `loop`: EX_PY (interpreter with the wheel), ARM (A, B or AB), REPEATS (per arm), BUDGET_MIN (time budget
of the repeat phase), TIMING_PAIRS.
"""

import csv
import ctypes
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

FLAGS = {"A": "", "B": "-XX:UseAVX=2 -XX:MaxVectorSize=16"}
FRAME = "VamanaDiversityProvider.isDiverse"
EXAMPLE = "11_vector_index_build.py"
RUN_TIMEOUT_S = 600
MIN_FREE_BYTES = 3 * 1024**3

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUT = ROOT / "win352-out"
FIELDS = [
    "phase",
    "arm",
    "index",
    "start_utc",
    "wall_s",
    "exit_code",
    "hs_err",
    "same_frame",
    "frame",
    "siginfo",
    "elapsed",
    "av_in_output",
    "create_index_s",
    "phases_json",
]


def append_env_file(variable, text):
    target = os.environ.get(variable)
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def host():
    import winreg

    def reg(path, name):
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, name)[0]

    version_key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    present = ctypes.windll.kernel32.IsProcessorFeaturePresent
    info = {
        "cpu": reg(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString"
        ).strip(),
        "logical_cpus": os.cpu_count(),
        "windows_build": f"{reg(version_key, 'CurrentBuild')}.{reg(version_key, 'UBR')}",
        "product": reg(version_key, "ProductName"),
        # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
        "avx2": bool(present(40)),
        "avx512f": bool(present(41)),
        "runner_image": os.environ.get("ImageVersion", ""),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "host.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    go = info["avx512f"]
    append_env_file("GITHUB_OUTPUT", f"go={'true' if go else 'false'}")
    append_env_file(
        "GITHUB_STEP_SUMMARY",
        f"Host: {info['cpu']}, Windows {info['windows_build']}, AVX-512: {info['avx512f']}\n",
    )
    if not go:
        print(
            "::warning title=No AVX-512::this host cannot show the crash, so this job ran no repeat"
        )


def example_args():
    """The argument list scripts/run_examples.sh gives the example, read from that script."""
    text = (ROOT / "scripts" / "run_examples.sh").read_text(encoding="utf-8")
    match = re.search(r'"11_vector_index_build\.py"\)\s+example_args="([^"$]*)"', text)
    if not match:
        sys.exit("cannot read the arguments of example 11 from scripts/run_examples.sh")
    return match.group(1).split()


def child_env(jvm_args):
    env = dict(os.environ)
    # the same three variables as scripts/run_examples.sh sets for this example
    env["ARCADEDB_JVM_ARGS"] = jvm_args
    env["JAVA_TOOL_OPTIONS"] = ""
    env["_JAVA_OPTIONS"] = ""
    return env


def probe(arm):
    """The values of the flags in a JVM started by the package with the environment of this arm."""
    code = (
        "import arcadedb, jpype\n"
        "from arcadedb.jvm import start_jvm\n"
        "start_jvm()\n"
        "print('PROBE_JAVA', jpype.JClass('java.lang.System').getProperty('java.runtime.version'), flush=True)\n"
    )
    done = subprocess.run(
        [os.environ["EX_PY"], "-c", code],
        cwd=EXAMPLES,
        env=child_env((FLAGS[arm] + " -XX:+PrintFlagsFinal").strip()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=RUN_TIMEOUT_S,
    )
    text = done.stdout.decode("utf-8", errors="replace")
    (OUT / f"probe-{arm}.txt").write_text(text, encoding="utf-8")
    values = dict(
        re.findall(
            r"\b(UseAVX|MaxVectorSize|UseCompactObjectHeaders)\s+:?=\s+(\S+)", text
        )
    )
    java = re.search(r"PROBE_JAVA (\S+)", text)
    values["java"] = java.group(1) if java else ""
    values["exit_code"] = done.returncode
    print(f"flags in force, arm {arm}: {values}", flush=True)
    return values


def hs_files(log_dir):
    # with the time of the last write: Windows reuses process ids, so a later crash can write a name that exists
    found = set()
    for folder in (log_dir, EXAMPLES):
        if folder.is_dir():
            for path in folder.glob("hs_err_pid*.log"):
                found.add((path, path.stat().st_mtime_ns))
    return found


def parse_hs(path):
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "")
    frame = re.search(r"^# Problematic frame:\n# (.*)$", text, re.M)
    siginfo = re.search(r"^siginfo: (.*)$", text, re.M)
    elapsed = re.search(r"elapsed time: ([\d.]+) seconds", text)
    return (
        frame.group(1).strip() if frame else "",
        siginfo.group(1).strip() if siginfo else "",
        elapsed.group(1) if elapsed else "",
    )


def phase_times():
    pattern = "*run=ci11_arcadedb_sql/results_ci11_arcadedb_sql.json"
    for path in (EXAMPLES / "my_test_databases").glob(pattern):
        stack = [json.loads(path.read_text(encoding="utf-8"))]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if isinstance(node.get("phases"), dict):
                    return {
                        name: value.get("time_sec")
                        for name, value in node["phases"].items()
                        if isinstance(value, dict)
                    }
                stack.extend(node.values())
    return {}


def run_once(phase, arm, index, args):
    log_dir = Path(os.environ["LOCALAPPDATA"]) / "arcadedb" / "log"
    before = hs_files(log_dir)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.perf_counter()
    try:
        done = subprocess.run(
            [os.environ["EX_PY"], EXAMPLE, *args],
            cwd=EXAMPLES,
            env=child_env(FLAGS[arm]),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=RUN_TIMEOUT_S,
        )
        code, output = done.returncode, done.stdout
    except subprocess.TimeoutExpired as expired:
        code, output = "timeout", expired.output or b""
    wall = time.perf_counter() - clock
    new = sorted(path for path, _ in hs_files(log_dir) - before)
    row = dict.fromkeys(FIELDS, "")
    row.update(
        phase=phase,
        arm=arm,
        index=index,
        start_utc=started,
        wall_s=f"{wall:.3f}",
        exit_code=code,
        hs_err=len(new),
        same_frame=0,
        av_in_output=int(b"EXCEPTION_ACCESS_VIOLATION" in output),
    )
    tag = f"{arm}-{phase}-{index:04d}"
    for path in new:
        frame, siginfo, elapsed = parse_hs(path)
        row.update(frame=frame, siginfo=siginfo, elapsed=elapsed)
        if FRAME in frame:
            row["same_frame"] = 1
        shutil.copy2(path, OUT / "crash" / f"{tag}-{path.name}")
    if code == 0:
        times = phase_times()
        row["create_index_s"] = times.get("create_index", "")
        row["phases_json"] = json.dumps(times)
    # the output of every failed repeat, and of the first repeats of each arm (provider and flag warnings show there)
    if code != 0 or new or phase == "warmup":
        (OUT / "logs" / f"{tag}.log").write_bytes(output)
    print(
        f"{phase:7s} {arm} {index:4d} exit={code} wall={wall:.1f}s hs_err={len(new)} {row['frame']}",
        flush=True,
    )
    return row


def summarize(rows):
    lines = [
        "| Phase | Arm | Repeats | Non-zero exits | Crash reports | Same frame | Median wall (s) | Median create_index (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    table = []
    for phase in ("warmup", "timing", "loop"):
        for arm in ("A", "B"):
            part = [r for r in rows if r["phase"] == phase and r["arm"] == arm]
            if not part:
                continue
            good = [r for r in part if r["exit_code"] == 0]
            builds = [
                float(r["create_index_s"]) for r in good if r["create_index_s"] != ""
            ]
            entry = {
                "phase": phase,
                "arm": arm,
                "repeats": len(part),
                "nonzero": sum(r["exit_code"] != 0 for r in part),
                "crash_reports": sum(r["hs_err"] > 0 for r in part),
                "same_frame": sum(r["same_frame"] for r in part),
                "median_wall_s": (
                    round(statistics.median(float(r["wall_s"]) for r in good), 3)
                    if good
                    else None
                ),
                "median_create_index_s": (
                    round(statistics.median(builds), 3) if builds else None
                ),
            }
            table.append(entry)
            lines.append("| " + " | ".join(str(v) for v in entry.values()) + " |")
    return table, "\n".join(lines)


def loop():
    job_arm = os.environ["ARM"]
    arms = ["A", "B"] if job_arm == "AB" else [job_arm]
    repeats = int(os.environ["REPEATS"])
    budget_s = float(os.environ["BUDGET_MIN"]) * 60
    pairs = int(os.environ["TIMING_PAIRS"])
    args = example_args()
    for folder in ("crash", "logs"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    flags = {arm: probe(arm) for arm in ("A", "B")}
    meta = {
        "job_arm": job_arm,
        "example": EXAMPLE,
        "args": args,
        "extra_flags": FLAGS,
        "flags_in_force": flags,
        "free_bytes_at_start": shutil.disk_usage(EXAMPLES).free,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if flags["B"].get("UseAVX") != "2" or flags["B"].get("MaxVectorSize") != "16":
        sys.exit("the flags of arm B are not in force")
    if flags["A"].get("UseAVX") != "3":
        sys.exit("arm A does not run with UseAVX=3 on this host")

    rows = []
    stop_reason = "repeat count reached"
    with open(OUT / "repeats.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()

        def record(phase, arm, index):
            row = run_once(phase, arm, index, args)
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            return row

        for arm in ("A", "B"):
            first = record("warmup", arm, 0)
            if first["exit_code"] != 0 and not first["hs_err"]:
                sys.exit(f"the first repeat of arm {arm} failed without a crash report")
        for pair in range(pairs):
            for arm in ("A", "B") if pair % 2 == 0 else ("B", "A"):
                record("timing", arm, pair)

        clock = time.perf_counter()
        plain_failures = 0
        stopped = False
        for index in range(repeats):
            for arm in arms:
                if time.perf_counter() - clock > budget_s:
                    stop_reason, stopped = "time budget reached", True
                elif shutil.disk_usage(EXAMPLES).free < MIN_FREE_BYTES:
                    stop_reason, stopped = "disk nearly full", True
                elif plain_failures >= 5:
                    stop_reason, stopped = (
                        "5 failures in a row without a crash report",
                        True,
                    )
                if stopped:
                    break
                row = record("loop", arm, index)
                plain = row["exit_code"] != 0 and not row["hs_err"]
                plain_failures = plain_failures + 1 if plain else 0
            if stopped:
                break

    table, markdown = summarize(rows)
    summary = {
        "stop_reason": stop_reason,
        "loop_seconds": round(time.perf_counter() - clock, 1),
        "free_bytes_at_end": shutil.disk_usage(EXAMPLES).free,
        "table": table,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"stopped: {stop_reason}\n{markdown}")
    append_env_file("GITHUB_STEP_SUMMARY", f"Stopped: {stop_reason}\n\n{markdown}\n")
    if stop_reason.startswith("5 failures"):
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["host"]:
        host()
    elif sys.argv[1:] == ["loop"]:
        loop()
    else:
        sys.exit("usage: win352_loop.py host|loop")
