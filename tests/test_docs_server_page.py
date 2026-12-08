"""Every Python block of the Antora page ``docs/modules/ROOT/pages/how-to/server.adoc`` runs, and prints what the page says.

Same pattern as ``test_docs_graphs_page.py``: the blocks run in the order of the page, in one namespace. The page names port 2480
(the default) and a fixed ``root_path``; the namespace holds ``root_path`` as a temporary directory, and the test replaces the
port in the first block with a free one, and in the printed text. The test uses no Java object, so it runs on the JVM build and
the native build alike (ArcadeData/arcadedb-python#568).
"""

import contextlib
import io
import re
import socket
from pathlib import Path

PAGE = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "modules"
    / "ROOT"
    / "pages"
    / "how-to"
    / "server.adoc"
)

# a Python listing, then (optionally, directly after it) the text listing with its output
BLOCK_RE = re.compile(
    r"\[source,python[^\]\n]*\]\n----\n(?P<code>.*?)\n----\n"
    r"(?:\n\[source,text\]\n----\n(?P<out>.*?)\n----\n)?",
    re.DOTALL,
)


def _blocks():
    text = PAGE.read_text(encoding="utf-8")
    found = [(m.group("code"), m.group("out")) for m in BLOCK_RE.finditer(text)]
    assert text.count("[source,python") == len(found)
    return found


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_the_page_has_its_blocks():
    blocks = _blocks()
    assert len(blocks) == 3
    assert all(out is not None for _, out in blocks)


def test_the_page_keeps_its_rules():
    text = PAGE.read_text(encoding="utf-8")
    assert "pip install" not in text
    assert "arcadedb-" "embedded" not in text
    assert "—" not in text


def test_every_block_runs_in_order_and_prints_what_the_page_says(tmp_path):
    port = _free_port()
    namespace = {"root_path": str(tmp_path / "server"), "__name__": "server_page"}
    try:
        for number, (code, expected) in enumerate(_blocks(), start=1):
            code = code.replace("port = 2480  #", f"port = {port}  #")
            expected = expected.replace(":2480/", f":{port}/")
            captured = io.StringIO()
            compiled = compile(code, f"server.adoc python block {number}", "exec")
            with contextlib.redirect_stdout(captured):
                exec(compiled, namespace)  # nosec B102 - the page of this repository
            assert (
                captured.getvalue().strip() == expected.strip()
            ), f"block {number} printed other text than the page shows:\n{code}"
    finally:
        server = namespace.get("server")
        if server is not None and server.is_started():
            server.stop()
