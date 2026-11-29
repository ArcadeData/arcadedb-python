"""The Windows AVX-512 default of the JVM wheel (ArcadeData/arcadedb-python#352).

The operating system, the architecture, the Windows build and the CPU check are faked, so every test runs on every platform.
No JVM is started.
"""

import ctypes
import logging
import platform
import sys
from types import SimpleNamespace

import pytest

from arcadedb import jvm
from arcadedb.exceptions import ArcadeDBError

FLAGS = ["-XX:UseAVX=2", "-XX:MaxVectorSize=16"]
ENV = "ARCADEDB_WINDOWS_AVX512_WORKAROUND"


@pytest.fixture
def fake_host(monkeypatch):
    """Clear the variables that count, then return a function that fakes a host (an affected one by default)."""
    for name in (
        ENV,
        "ARCADEDB_JVM_ARGS",
        "ARCADEDB_AOT",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
    ):
        monkeypatch.delenv(name, raising=False)

    def fake(system="win32", machine="AMD64", build=26100, avx512=True):
        kernel32 = SimpleNamespace(
            IsProcessorFeaturePresent=lambda feature: int(avx512 and feature == 41)
        )
        monkeypatch.setattr(sys, "platform", system)
        monkeypatch.setattr(platform, "machine", lambda: machine)
        monkeypatch.setattr(
            sys,
            "getwindowsversion",
            lambda: SimpleNamespace(build=build),
            raising=False,
        )
        monkeypatch.setattr(
            ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False
        )

    return fake


def _args(log_dir, jvm_args=None, announce=False):
    return jvm._build_jvm_args(
        heap_size=None,
        disable_xml_limits=False,
        jvm_args=jvm_args,
        log_dir=log_dir,
        announce=announce,
    )


def _vector_flags(args):
    return [a for a in args if "UseAVX" in a or "MaxVectorSize" in a]


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "arcadedb.jvm"]


@pytest.mark.parametrize("build", [26100, 26200])
@pytest.mark.parametrize("machine", ["AMD64", "x86_64"])
def test_affected_host_gets_both_flags(fake_host, tmp_path, build, machine):
    fake_host(build=build, machine=machine)
    assert _vector_flags(_args(tmp_path)) == FLAGS


@pytest.mark.parametrize(
    "host",
    [
        {"system": "linux", "machine": "x86_64"},
        {"system": "darwin", "machine": "x86_64"},
        {"machine": "ARM64"},
        {"build": 20348},  # Windows Server 2022
        {"build": 22631},  # Windows 11 23H2
        {"build": 28000},  # Windows 11 26H1
        {"avx512": False},
    ],
    ids=["linux", "macos", "arm64", "server2022", "win11-23h2", "26h1", "no-avx512"],
)
def test_other_hosts_get_neither_flag(fake_host, tmp_path, caplog, host):
    fake_host(**host)
    with caplog.at_level(logging.DEBUG, logger="arcadedb.jvm"):
        assert _vector_flags(_args(tmp_path, announce=True)) == []
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    "variable", [None, "ARCADEDB_JVM_ARGS", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS"]
)
@pytest.mark.parametrize("flag", ["-XX:UseAVX=3", "-XX:MaxVectorSize=64"])
def test_a_flag_of_the_user_turns_the_default_off(
    fake_host, monkeypatch, tmp_path, variable, flag
):
    fake_host()
    if variable is None:  # jvm_args
        args = _args(tmp_path, jvm_args=[flag])
    else:
        monkeypatch.setenv(variable, f"-Dfoo=bar {flag}")
        args = _args(tmp_path)
    # Only what the user put on the command line: JAVA_TOOL_OPTIONS and _JAVA_OPTIONS are read by the JVM itself.
    on_command_line = variable in (None, "ARCADEDB_JVM_ARGS")
    assert _vector_flags(args) == ([flag] if on_command_line else [])


@pytest.mark.parametrize("value", ["0", "false", "No", " off "])
def test_environment_variable_turns_the_default_off(
    fake_host, monkeypatch, tmp_path, value
):
    fake_host()
    monkeypatch.setenv(ENV, value)
    assert _vector_flags(_args(tmp_path)) == []


@pytest.mark.parametrize("value", ["", "1", "true"])
def test_other_values_keep_the_default(fake_host, monkeypatch, tmp_path, value):
    fake_host()
    monkeypatch.setenv(ENV, value)
    assert _vector_flags(_args(tmp_path)) == FLAGS


def test_a_check_that_fails_adds_nothing(fake_host, monkeypatch, tmp_path):
    fake_host()

    def broken(feature):
        raise OSError("no kernel32")

    monkeypatch.setattr(ctypes.windll.kernel32, "IsProcessorFeaturePresent", broken)
    assert _vector_flags(_args(tmp_path)) == []


def test_arguments_built_for_a_comparison_are_not_logged(fake_host, tmp_path, caplog):
    """A second start_jvm() call builds the arguments again to compare them: that is not a start."""
    fake_host()
    assert _vector_flags(_args(tmp_path)) == FLAGS
    assert _warnings(caplog) == []


def test_start_jvm_passes_the_flags_and_logs_one_line(
    fake_host, monkeypatch, tmp_path, caplog
):
    fake_host()
    (tmp_path / "engine.jar").write_bytes(b"")
    passed = []

    def stop_here(jvm_path, *args, **kwargs):
        passed.extend(args)
        raise RuntimeError("no JVM in this test")

    monkeypatch.setattr(jvm.jpype, "isJVMStarted", lambda: False)
    monkeypatch.setattr(jvm.jpype, "startJVM", stop_here)
    monkeypatch.setattr(jvm, "get_jar_path", lambda: str(tmp_path))
    monkeypatch.setattr(jvm, "get_bundled_jre_lib_path", lambda: "libjvm")
    monkeypatch.setattr(jvm, "_prepare_log_dir", lambda log_dir, jars: tmp_path)

    with pytest.raises(ArcadeDBError, match="no JVM in this test"):
        jvm.start_jvm()

    assert _vector_flags(passed) == FLAGS
    (line,) = _warnings(caplog)
    assert " ".join(FLAGS) in line
    assert f"{ENV}=0" in line
    assert "\n" not in line
