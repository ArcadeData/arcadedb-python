"""The example runner treats a timeout as a hang: it prints the stacks, runs the example once more, and fails on a second timeout (#577).

scripts/run_examples.sh gave example 13 a timeout of 30 minutes, and on 2026-12-04 one run of it used all of them with no output after the
model load, while it takes 5 to 15 minutes on every platform otherwise. These tests run the real script on a copy of its tree with tiny
fake examples and EXAMPLES_TIMEOUT=3: a hang that goes away on the second run passes and is named, a hang that stays fails after exactly
two runs and the log holds the stack of every thread, and a plain failure is never run twice. The file is not collected on Windows
(tests/conftest.py WINDOWS_NOT_APPLICABLE): the runner is bash code for a runner, and SIGABRT is not delivered there.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404 - test-controlled child processes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The fake example counts its runs in a file next to it, then hangs, fails or passes as its first line says.
FAKE = """\
import pathlib
import sys
import time

runs = pathlib.Path(__file__).with_suffix(".runs")
count = int(runs.read_text()) + 1 if runs.exists() else 1
runs.write_text(str(count))
print(f"run {count}", flush=True)
mode = pathlib.Path(__file__).with_suffix(".mode").read_text().strip()
if mode == "hang" or (mode == "hang-once" and count == 1):
    time.sleep(600)
if mode == "fail":
    sys.exit(3)
"""


# GNU `timeout -s SIGNAL SECONDS COMMAND...` for a machine that has neither timeout nor gtimeout (the macOS runners have no coreutils
# unless a job installs them): signal the child at the deadline, wait for it, exit 124.
TIMEOUT_SHIM = """\
#!{python}
import signal
import subprocess
import sys

args = sys.argv[1:]
sig = signal.SIGTERM
if args[0] == "-s":
    sig = getattr(signal, "SIG" + args[1])
    args = args[2:]
child = subprocess.Popen(args[1:])
try:
    sys.exit(child.wait(timeout=float(args[0])))
except subprocess.TimeoutExpired:
    child.send_signal(sig)
    child.wait()
    sys.exit(124)
"""


def run_runner(tmp_path: Path, mode: str):
    """Run the runner on a copy of its tree with one fake example; return (process, output file text, runs of the example)."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "run_examples.sh", tmp_path / "scripts")
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "99_fake.py").write_text(FAKE)
    (examples / "99_fake.mode").write_text(mode)
    out = tmp_path / "github_output.txt"
    env = dict(os.environ)
    env.update(
        EX_PY=sys.executable,
        EXAMPLES="99_fake.py",
        EXAMPLES_TIMEOUT="3",
        GITHUB_OUTPUT=str(out),
    )
    env.pop("EXAMPLES_SKIP_FILE", None)
    if not (shutil.which("timeout") or shutil.which("gtimeout")):
        shim = tmp_path / "bin" / "timeout"
        shim.parent.mkdir()
        shim.write_text(TIMEOUT_SHIM.format(python=sys.executable))
        shim.chmod(0o755)
        env["PATH"] = str(shim.parent) + os.pathsep + env["PATH"]
    done = subprocess.run(  # nosec B603 B607 - fixed argument list, no shell
        ["bash", str(tmp_path / "scripts" / "run_examples.sh"), "run"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    runs_file = examples / "99_fake.runs"
    runs = int(runs_file.read_text()) if runs_file.exists() else 0
    return done, out.read_text(), runs


def test_a_hang_that_goes_away_on_the_second_run_passes_and_is_named(tmp_path):
    done, github_output, runs = run_runner(tmp_path, "hang-once")
    assert done.returncode == 0, done.stdout + done.stderr
    assert runs == 2
    assert "passed=1" in github_output and "failed=0" in github_output
    assert "PASSED ON ITS RETRY after a timeout" in done.stdout
    assert "::warning title=99_fake.py hit its timeout" in done.stdout


def test_a_hang_that_stays_fails_after_two_runs_and_the_log_has_the_stacks(tmp_path):
    done, github_output, runs = run_runner(tmp_path, "hang")
    assert done.returncode == 1, done.stdout + done.stderr
    assert runs == 2
    assert "failed=1" in github_output
    assert "TIMEOUT: 99_fake.py (exceeded 3 seconds twice)" in done.stdout
    # SIGABRT with PYTHONFAULTHANDLER=1: the stack of the thread that sleeps, in the log the runner prints
    assert "most recent call first" in done.stdout
    assert "time.sleep" in done.stdout or "in <module>" in done.stdout


def test_a_failing_example_is_never_run_twice(tmp_path):
    done, github_output, runs = run_runner(tmp_path, "fail")
    assert done.returncode == 1, done.stdout + done.stderr
    assert runs == 1
    assert "failed=1" in github_output
    assert "FAILED: 99_fake.py (exit code: 3)" in done.stdout
    assert "RETRY" not in done.stdout
