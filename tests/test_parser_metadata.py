"""The engine reads a statement's parse tree by reflection: to count its placeholders, and to decide whether it only reads.

A native image can read the fields of the classes listed in reachability-metadata.json only, so a parser class that is not listed
hides what is under it. The behaviour tests run on both builds. The test of the list runs on the JVM build, which has the engine
jar to compare the list with.
"""

import json
import zipfile
from pathlib import Path

import pytest

import arcadedb

METADATA = (
    Path(__file__).resolve().parent.parent
    / "native/src/main/resources/META-INF/native-image/org.humemai/arcadedb-native-lib/reachability-metadata.json"
)


@pytest.fixture
def db(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE A")
    temp_db.command("sql", "CREATE DOCUMENT TYPE B")
    with temp_db.transaction():
        temp_db.command("sql", "INSERT INTO A SET id = 1")
        temp_db.command("sql", "INSERT INTO B SET k = 1")
    return temp_db


def test_a_placeholder_in_a_sub_select_of_set_is_counted(db):
    with db.transaction():
        db.command(
            "sql", "INSERT INTO B SET k = ?, v = (SELECT id FROM A WHERE id = ?)", 2, 1
        )
    assert (
        db.query("sql", "SELECT v.size() AS n FROM B WHERE k = 2").first().get("n") == 1
    )


def test_a_missing_value_of_a_sub_select_is_refused(db):
    with pytest.raises(arcadedb.ArcadeDBError, match="2 positional parameters"):
        with db.transaction():
            db.command(
                "sql",
                "INSERT INTO B SET k = ?, v = (SELECT id FROM A WHERE id = ?)",
                2,
            )
    assert db.query("sql", "SELECT count(*) AS n FROM B").first().get("n") == 1


def test_a_placeholder_in_a_cast_is_counted(db):
    row = db.query("sql", "SELECT CAST(? AS INTEGER) AS v FROM B", "7").first()
    assert row.get("v") == 7


def test_query_refuses_a_write_nested_in_a_projection(db):
    with pytest.raises(arcadedb.ArcadeDBError, match="not idempotent"):
        with db.transaction():
            db.query("sql", "SELECT (INSERT INTO A SET id = 2) AS p FROM B").to_list()
    assert db.query("sql", "SELECT count(*) AS n FROM A").first().get("n") == 1


if arcadedb.__backend__ == "jvm":

    def test_the_native_image_lists_every_parse_tree_class(db):
        """Every class the engine's tree walk reads (SqlAstInspector) has its fields registered, whatever package it is in."""
        import jpype

        listed = {
            entry["type"]
            for entry in json.loads(METADATA.read_text())["reflection"]
            if isinstance(entry["type"], str) and entry.get("allDeclaredFields")
        }
        node = jpype.JClass("com.arcadedb.query.sql.parser.SimpleNode").class_
        loader = node.getClassLoader()
        forname = jpype.JClass("java.lang.Class").forName
        uri = node.getProtectionDomain().getCodeSource().getLocation().toURI()
        jar = str(jpype.JClass("java.io.File")(uri).getPath())
        with zipfile.ZipFile(jar) as z:
            names = [
                n[:-6].replace("/", ".")
                for n in z.namelist()
                if n.startswith("com/arcadedb/query/sql/") and n.endswith(".class")
            ]
        classes = [forname(n, False, loader) for n in names]
        nodes = {
            str(c.getName())
            for c in classes
            if node.isAssignableFrom(c) and not c.isAnonymousClass()
        }
        assert len(nodes) > 100
        assert sorted(nodes - listed) == []
