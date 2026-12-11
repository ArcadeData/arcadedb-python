"""The Python blocks of the Antora pages that no page test of their own covers run, and print what the pages say (ArcadeData/arcadedb-python#568).

Pages: ``quickstart``, ``index``, ``installation``, ``how-to/databases-and-queries``, ``how-to/columnar-index``,
``how-to/concurrency`` and ``how-to/bulk-loads``. Each of the other pages with Python blocks has a ``test_docs_<name>_page.py``
of its own. ``test_every_page_with_python_blocks_has_a_test`` keeps it so: a page that gets its first Python block, or a new page,
fails there until a test names it (here or in a file of its own), so a page cannot go in with code that no test runs.

A case is a list of blocks of one page (counted from 0 among its Python listings) that run in order in one namespace. A page
that is a script runs as one: the case runs in an empty directory, and the printed text must equal the ``[source,text]`` blocks
that follow the listings. A page of fragments gets the database it assumes as ``db`` (the page says so) and the names a
fragment leaves open, from ``setup``. Blocks that no case runs are in ``NOT_RUN`` with the reason, and still must compile.

The cases use no Java object, so the file runs on the JVM build and the native build alike. The two blocks that only
``arcadedb-jvm`` has (``start_jvm``) run on it, and on the native build the test asserts what ``installation.adoc`` says there.
Nothing is skipped (``scripts/check_test_skips.py``). The workflow ``docs-check.yml`` runs this file against the wheels of both
packages on a pull request that changes ``docs/``, which no other test workflow does.
"""

import contextlib
import io
import re
import subprocess  # nosec B404 - runs this interpreter on a script made from a page of this repository
import sys
from pathlib import Path

import pytest

import arcadedb

PAGES = Path(__file__).resolve().parents[1] / "docs" / "modules" / "ROOT" / "pages"

# a Python listing (its header may carry attributes), then (optionally, directly after it) the text listing with its output
BLOCK_RE = re.compile(
    r"\[source,python(?P<attrs>[^\]\n]*)\]\n----\n(?P<code>.*?)\n----\n"
    r"(?:\n\[source,text\]\n----\n(?P<out>.*?)\n----\n)?",
    re.DOTALL,
)

# the AsciiDoc attributes of docs/antora.yml that a listing with `subs="attributes+"` uses
ATTRIBUTES = {"{import-stmt}": "import arcadedb", "{import-name}": "arcadedb"}

# the pages these cases cover, and how many Python listings each has: a new or removed listing fails until a case or NOT_RUN knows it
PAGE_BLOCKS = {
    "quickstart.adoc": 4,
    "index.adoc": 1,
    "installation.adoc": 4,
    "how-to/databases-and-queries.adoc": 6,
    "how-to/columnar-index.adoc": 4,
    "how-to/concurrency.adoc": 4,
    "how-to/bulk-loads.adoc": 3,
}

FACETS_SINCE = (26, 12, 1)  # the engine that has the COLUMNAR index


def _blocks(page):
    """The Python listings of a page as (code, expected output or None), the attributes of the page substituted."""
    text = (PAGES / page).read_text(encoding="utf-8")
    found = []
    for m in BLOCK_RE.finditer(text):
        code = m.group("code")
        for name, value in ATTRIBUTES.items():
            code = code.replace(name, value)
        assert "{import" not in code, code[:80]
        found.append((code, m.group("out")))
    # no listing may escape the extraction (a different spelling of the header would run nowhere)
    assert text.count("[source,python") == len(found), page
    return found


def _engine_version(db):
    """The engine's x.y.z through SQL `SELECT version()`; a SNAPSHOT or a build suffix is dropped."""
    raw = str(db.query("sql", "SELECT version() AS v").first().get("v"))
    parts = [
        int(p) if p.isdigit() else 0
        for p in raw.split()[0].split("-")[0].split(".")[:3]
    ]
    return tuple(parts + [0] * (3 - len(parts)))


def _run(code, name, namespace):
    """Run code with the stdout captured; returns the text."""
    compiled = compile(code, name, "exec")
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        exec(compiled, namespace)  # nosec B102 - the page of this repository
    return captured.getvalue()


# --- script pages: one case is one namespace in an empty directory ---------------------------------------------------------

# (page, blocks that run in order, lines the case prints that no [source,text] block shows, text the output must contain)
SCRIPT_CASES = [
    ("quickstart.adoc", [0, 1], "", ""),
    ("index.adoc", [0], "", ""),
    ("how-to/databases-and-queries.adoc", [1], "", ""),
    ("how-to/databases-and-queries.adoc", [2], "", ""),
    ("installation.adoc", [0], "", "Database working: True"),
    ("how-to/concurrency.adoc", [3], "", ""),
]


@pytest.mark.parametrize(
    "page,numbers,extra,contains",
    SCRIPT_CASES,
    ids=[f"{p}:{'+'.join(map(str, n))}" for p, n, _, _ in SCRIPT_CASES],
)
def test_a_script_page_runs_and_prints_what_it_says(
    page, numbers, extra, contains, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    blocks = _blocks(page)
    expected = [blocks[n][1] for n in numbers if blocks[n][1] is not None]
    printed = ""
    namespace = {"__name__": "__main__"}
    for n in numbers:
        printed += _run(blocks[n][0], f"{page} python block {n}", namespace)
    if expected:
        # the page shows a path of its own where a run prints the directory it ran in
        shown = "\n".join(e.strip() for e in expected)
        assert printed.replace(str(tmp_path), "/path/to/workdir").strip() == shown
    else:
        assert contains in printed
    assert contains in printed


def test_the_rid_and_alter_database_blocks_run_on_the_database_of_the_first_block(
    tmp_path, monkeypatch
):
    """databases-and-queries.adoc blocks 3, 4 and 5 are fragments: they assume the open `db` of the page, and block 3 two RIDs."""
    monkeypatch.chdir(tmp_path)
    blocks = _blocks("how-to/databases-and-queries.adoc")
    namespace = {"__name__": "__main__"}
    _run(blocks[0][0], "databases-and-queries block 0", namespace)
    with arcadedb.open_database("./mydb") as db:
        namespace["db"] = db
        # block 4: the RID of the first user prints as the page's comment says, and the record reads back
        printed = _run(blocks[4][0], "databases-and-queries block 4", namespace)
        assert printed.splitlines() == ["#1:0 1 0", "Alice"], printed
        # block 3: two RIDs in an IN list, with a named and with a positional parameter
        db.command("sql", "CREATE VERTEX TYPE V")
        with db.transaction():
            db.command("sql", "INSERT INTO V SET n = 1")
            db.command("sql", "INSERT INTO V SET n = 2")
        rids = [r.get("r") for r in db.query("sql", "SELECT @rid AS r FROM V")]
        namespace["rid_a"], namespace["rid_b"] = rids[0], rids[1]
        found = []
        code = blocks[3][0]
        for line in code.splitlines():
            found.append(len(eval(line, namespace).to_list()))  # nosec B307 - the page
        assert found == [2, 2]
        # block 5: a setting the engine accepts in ALTER DATABASE
        _run(blocks[5][0], "databases-and-queries block 5", namespace)


def test_the_quickstart_config_block_is_a_dict_the_server_accepts_as_it_is():
    code = _blocks("quickstart.adoc")[3][0]
    namespace = {}
    _run(code, "quickstart block 3", namespace)
    assert namespace["config"]["postgres_port"] == 5432
    assert namespace["config"]["host"] == "0.0.0.0"  # nosec B104 - the text of the page


# --- the two blocks that only arcadedb-jvm has ------------------------------------------------------------------------------


def _run_script(code, cwd):
    return subprocess.run(  # nosec B603 - this interpreter and a script made from a page of this repository
        [sys.executable, "-c", code],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_start_jvm_blocks_run_on_the_jvm_build_and_do_not_on_the_native_build(tmp_path):
    blocks = _blocks("installation.adoc")
    start_jvm_configured, aot = blocks[1][0], blocks[3][0]
    jvm = arcadedb.__backend__ == "jvm"
    # each starts its own JVM, so each is its own process
    for number, (code, expected) in ((1, blocks[1]), (3, blocks[3])):
        result = _run_script(code, tmp_path)
        if jvm:
            assert result.returncode == 0, f"block {number}: {result.stderr}"
            if expected is not None:
                assert result.stdout.strip() == expected.strip()
        else:
            # "The native package has no JVM, so `start_jvm` and the flags below do not exist there"
            assert result.returncode != 0, f"block {number} ran on the native build"
    assert "heap_size" in start_jvm_configured and "aot=False" in aot


def test_the_jvm_kwargs_block_prints_what_the_page_shows_on_both_builds(tmp_path):
    """The native package accepts `jvm_kwargs` and ignores them with a warning, so the same block runs on both."""
    code, expected = _blocks("installation.adoc")[2]
    result = _run_script(code, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected.strip()
    if arcadedb.__backend__ != "jvm":
        assert "heap_size" in result.stderr and "ignored" in result.stderr


# --- fragment pages: the page assumes an open `db` --------------------------------------------------------------------------


def test_the_columnar_index_blocks_run_on_an_engine_with_the_index_and_are_refused_on_an_older_one(
    temp_db,
):
    blocks = _blocks("how-to/columnar-index.adoc")
    newer = _engine_version(temp_db) >= FACETS_SINCE
    namespace = {"db": temp_db, "__name__": "columnar_index_page"}
    create, drop, settings, group_by = (blocks[i] for i in range(4))
    if not newer:
        # an older engine refuses the index with the error the page quotes
        with pytest.raises(Exception, match="Index type 'COLUMNAR' is not supported"):
            _run(create[0], "columnar-index block 0", namespace)
        return
    # the page shows the create, the settings and the GROUP BY check before the drop of the index that the check reads
    assert _run(create[0], "columnar-index block 0", namespace) == ""
    assert _run(settings[0], "columnar-index block 2", namespace) == ""
    printed = _run(group_by[0], "columnar-index block 3", namespace)
    assert printed.strip() == group_by[1].strip()
    names = {
        r.get("name") for r in temp_db.query("sql", "SELECT name FROM schema:indexes")
    }
    assert "Item[category]_columnar" in names
    assert _run(drop[0], "columnar-index block 1", namespace) == ""
    names = {
        r.get("name") for r in temp_db.query("sql", "SELECT name FROM schema:indexes")
    }
    assert "Item[category]_columnar" not in names


def _counter_db(db):
    db.command("sql", "CREATE DOCUMENT TYPE Counter")
    db.command("sql", "CREATE PROPERTY Counter.id INTEGER")
    db.command("sql", "CREATE PROPERTY Counter.n INTEGER")
    db.command("sql", "CREATE INDEX ON Counter (id) UNIQUE")
    db.command("sql", "CREATE DOCUMENT TYPE Named")
    db.command("sql", "CREATE PROPERTY Named.name STRING")
    with db.transaction():
        db.command("sql", "INSERT INTO Counter SET id = 3, n = 0")
        db.command("sql", "INSERT INTO Named SET name = 'old name'")
    return db.query("sql", "SELECT @rid AS r FROM Named").first().get("r")


def _counter(db):
    return db.query("sql", "SELECT n FROM Counter WHERE id = 3").first().get("n")


def test_the_retry_blocks_of_the_concurrency_page_change_the_data_as_the_page_says(
    temp_db,
):
    blocks = _blocks("how-to/concurrency.adoc")
    rid = _counter_db(temp_db)
    namespace = {"db": temp_db, "key": 3, "rid": rid, "__name__": "concurrency_page"}
    # block 0: the atomic update in a retried transaction
    assert _run(blocks[0][0], "concurrency block 0", namespace) == ""
    assert _counter(temp_db) == 1
    # block 1: a record read, changed and saved inside the retried function
    assert _run(blocks[1][0], "concurrency block 1", namespace) == ""
    assert temp_db.lookup_by_rid(rid).get("name") == "new name"
    # block 2: read, add one in Python, write back under REPEATABLE_READ with the page's own loop
    assert _run(blocks[2][0], "concurrency block 2", namespace) == ""
    assert _counter(temp_db) == 2
    assert not temp_db.is_transaction_active()


def test_the_bulk_load_blocks_run_with_the_names_they_leave_open(temp_db):
    blocks = _blocks("how-to/bulk-loads.adoc")
    temp_db.command("sql", "CREATE DOCUMENT TYPE Doc")
    temp_db.command("sql", "CREATE VERTEX TYPE V")
    temp_db.command("sql", "CREATE PROPERTY V.id INTEGER")
    temp_db.command("sql", "CREATE EDGE TYPE E")
    temp_db.command("sql", "CREATE EDGE TYPE Knows")
    with temp_db.transaction():
        for i in range(4):
            temp_db.command("sql", "INSERT INTO V SET id = ?", i)
    rows = [{"a": i} for i in range(3)]
    namespace = {
        "db": temp_db,
        "rows": rows,
        "sources": [0, 1],
        "targets": [2, 3],
        "properties": [{"w": 1}, {"w": 2}],
        "__name__": "bulk_loads_page",
    }
    # block 0: commit_every in insert_many and graph_batch (the `...` bodies are the page's placeholders for a load)
    assert _run(blocks[0][0], "bulk-loads block 0", namespace) == ""
    assert temp_db.count_type("Doc") == 2 * len(rows)
    # block 1: a batch with its two sizes set; alice and bob are vertices
    with temp_db.transaction():
        namespace["alice"] = temp_db.new_vertex("V").set("id", 10).save()
        namespace["bob"] = temp_db.new_vertex("V").set("id", 11).save()
    assert _run(blocks[1][0], "bulk-loads block 1", namespace) == ""
    assert temp_db.count_type("Knows") == 1
    # block 2: the edges between the vertices that the id maps name
    assert _run(blocks[2][0], "bulk-loads block 2", namespace) == ""
    assert temp_db.count_type("E") == 2


# --- coverage: no page with Python blocks goes without a test ---------------------------------------------------------------

# pages whose Python blocks no test runs, each with the reason; the blocks must compile
NOT_RUN = {
    "quickstart.adoc": {
        2: "binds the default HTTP port 2480, and a test never binds a hand-picked port; tests/test_server_*.py run create_server on a free one",
    },
}


def test_the_pages_of_these_cases_have_the_listings_the_cases_name():
    for page, count in PAGE_BLOCKS.items():
        assert len(_blocks(page)) == count, page
    for page, skipped in NOT_RUN.items():
        for number in skipped:
            compile(_blocks(page)[number][0], f"{page} block {number}", "exec")


def test_every_page_with_python_blocks_has_a_test():
    tests = Path(__file__).resolve().parent
    sources = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(tests.glob("test_docs_*.py"))
        if p.name != Path(__file__).name
    )
    uncovered = []
    for page in sorted(PAGES.rglob("*.adoc")):
        relative = page.relative_to(PAGES).as_posix()
        if "[source,python" not in page.read_text(encoding="utf-8"):
            continue
        if relative.startswith("reference/"):
            continue  # generated from the docstrings (scripts/gen_api_reference.py): its listings are signatures, not examples to run
        # a test file names the page as the last part of its path, or the page is one of PAGE_BLOCKS of this file
        if relative in PAGE_BLOCKS:
            continue
        if f'"{page.name}"' not in sources:
            uncovered.append(relative)
    assert uncovered == [], (
        f"no test runs the Python blocks of {uncovered}: add a test_docs_<page>_page.py "
        "or cases in tests/test_docs_basics_pages.py"
    )
