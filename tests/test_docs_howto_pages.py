"""The Python blocks of five Antora how-to pages run, and print what the pages say (ArcadeData/arcadedb-python#568).

Pages: ``"timeseries.adoc"``, ``"graph-analytics.adoc"``, ``"access-methods.adoc"``, ``"performance.adoc"`` and
``"troubleshooting.adoc"`` (the names are here so that ``test_every_page_with_python_blocks_has_a_test`` finds them). The blocks of one
page run in order, in one namespace, against one fresh temporary database that the namespace holds as ``db``. A block that is followed
by a ``[source,text]`` block must print exactly that text. The cases use no Java object, so they run on the JVM build and the native
build alike.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

PAGES = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "modules"
    / "ROOT"
    / "pages"
    / "how-to"
)

# a Python listing, then (optionally, directly after it) the text listing with its output
BLOCK_RE = re.compile(
    r"\[source,python[^\]\n]*\]\n----\n(?P<code>.*?)\n----\n"
    r"(?:\n\[source,text\]\n----\n(?P<out>.*?)\n----\n)?",
    re.DOTALL,
)

# page -> (number of Python blocks, number of them that show output)
CASES = {
    "timeseries.adoc": (3, 2),
    "graph-analytics.adoc": (4, 3),
    "access-methods.adoc": (2, 2),
    "performance.adoc": (2, 2),
    "troubleshooting.adoc": (1, 1),
}


def _blocks(name):
    text = (PAGES / name).read_text(encoding="utf-8")
    found = [(m.group("code"), m.group("out")) for m in BLOCK_RE.finditer(text)]
    assert text.count("[source,python") == len(found)
    return found


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_page_has_its_blocks_and_keeps_its_rules(name):
    blocks = _blocks(name)
    assert (len(blocks), sum(1 for _, out in blocks if out is not None)) == CASES[name]
    text = (PAGES / name).read_text(encoding="utf-8")
    assert "pip install" not in text
    assert "arcadedb-" "embedded" not in text
    assert "—" not in text


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_block_runs_in_order_and_prints_what_the_page_says(name, temp_db):
    namespace = {"db": temp_db, "__name__": name}
    for number, (code, expected) in enumerate(_blocks(name), start=1):
        captured = io.StringIO()
        compiled = compile(code, f"{name} python block {number}", "exec")
        with contextlib.redirect_stdout(captured):
            exec(compiled, namespace)  # nosec B102 - a page of this repository
        if expected is not None:
            assert (
                captured.getvalue().strip() == expected.strip()
            ), f"{name} block {number} printed other text than the page shows:\n{code}"
        else:
            assert (
                captured.getvalue() == ""
            ), f"{name} block {number} prints, the page shows no output"
