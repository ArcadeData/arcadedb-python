"""native-combined/check-wheel-licenses.py (#660, check 10) accepts a wheel that carries the pinned libarcadedb LICENSE and NOTICE and refuses the rest."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "native-combined" / "check-wheel-licenses.py"
)
spec = importlib.util.spec_from_file_location("check_wheel_licenses", SCRIPT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

INFO = "arcadedb-27.1.1.dev0.dist-info/licenses/licenses/"


def _case(tmp_path, members):
    libdir = tmp_path / "lib"
    (libdir / "libarcadedb-src").mkdir(parents=True)
    (libdir / "libarcadedb-src" / "LICENSE").write_bytes(b"Apache licence text\n")
    (libdir / "libarcadedb-src" / "NOTICE").write_bytes(b"libarcadedb notice\n")
    wheel = tmp_path / "arcadedb-27.1.1.dev0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return gate.main([str(wheel), str(libdir)])


GOOD = {
    INFO + "libarcadedb-LICENSE": b"Apache licence text\n",
    INFO + "libarcadedb-NOTICE": b"libarcadedb notice\n",
}


def test_both_files_present_and_identical(tmp_path):
    assert _case(tmp_path, GOOD) == 0


@pytest.mark.parametrize("missing", ["LICENSE", "NOTICE"])
def test_a_missing_file_fails(tmp_path, missing):
    members = {k: v for k, v in GOOD.items() if not k.endswith(missing)}
    assert _case(tmp_path, members) == 1


def test_a_changed_file_fails(tmp_path):
    members = dict(GOOD)
    members[INFO + "libarcadedb-NOTICE"] = b"another text\n"
    assert _case(tmp_path, members) == 1
