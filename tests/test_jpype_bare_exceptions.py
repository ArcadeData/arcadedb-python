"""The installed JPype survives an exception that CPython holds without an instance.

jpype1 1.8.0 on CPython 3.11 ends the process with a segmentation fault when such an exception
goes through JPype's own code: the ``KeyboardInterrupt`` of a Ctrl-C, or the ``StopIteration`` of
``next()``. CPython 3.12 and later always hold an instance. jpype1 1.8.1 fixes it, ``pyproject.toml``
leaves out 1.8.0 on CPython 3.11, and this test fails when the installed JPype has the fault.

Each case runs in a child process, because the fault ends the process it happens in. Nothing
depends on timing: ``signal.raise_signal`` and ``next()`` raise at a fixed point.
"""

import subprocess  # nosec B404 - test-controlled child process
import sys

import pytest

_CHILD = r"""
import signal
import sys

import jpype

from arcadedb.jvm import start_jvm

start_jvm(heap_size="256m")
# a parent that ignores SIGINT hands that to its child, and Python then installs no handler
signal.signal(signal.SIGINT, signal.default_int_handler)


def exhausted_iterator():
    next(iter([]))


def ctrl_c():
    signal.raise_signal(signal.SIGINT)


class Number:
    def __index__(self):
        signal.raise_signal(signal.SIGINT)
        return 1

    __int__ = __index__


case = sys.argv[1]
print("jpype", jpype.__version__, flush=True)
try:
    if case == "conversion":
        jpype.JInt(Number())
    else:
        function = {"stop_iteration": exhausted_iterator, "ctrl_c": ctrl_c}[case]
        supplier = jpype.JProxy("java.util.function.Supplier", dict={"get": function})
        jpype.JClass("java.util.Optional").empty().orElseGet(supplier)
except BaseException as exc:
    print("raised", type(exc).__name__, flush=True)
"""


@pytest.mark.parametrize(
    "case, expected",
    [
        # a Java method calls a Python function
        ("stop_iteration", "StopIteration"),
        ("ctrl_c", "KeyboardInterrupt"),
        # no Java-to-Python call: JPype converts a Python object for Java
        ("conversion", "KeyboardInterrupt"),
    ],
)
def test_jpype_raises_instead_of_ending_the_process(case, expected):
    result = (
        subprocess.run(  # nosec B603 - fixed argv, no shell, test-owned code string
            [sys.executable, "-c", _CHILD, case],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    )
    said = f"exit {result.returncode}\n{result.stdout}\n{result.stderr[-2000:]}"
    # the crash ends the child process, so its exit code is not 0
    assert result.returncode == 0, said
    assert result.stdout.split()[-2:] == ["raised", expected], said
