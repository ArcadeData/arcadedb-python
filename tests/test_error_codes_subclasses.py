"""Every engine subclass of a class in the table of error codes has a decision (ArcadeData/arcadedb-python#507).

``arcadedb.exceptions._RULES`` compares Java class names exactly, so a subclass of a listed class comes out as ``unknown``
unless a row names it. This test reads the class files of the jars in the wheel, finds every engine class below a listed one,
and asks for one of two decisions: a row of the table names the class, or ``STAYS_UNKNOWN`` below says why not. A new engine
that adds such a class fails here until somebody decides.

An anonymous class (``Outer$2``) is left out: its number moves with the engine source, so a table cannot name it.

The jars are in the JVM wheel only, and both builds share the table, so this file does not run on the native build. The live
failures below need engine 26.12.1; the ones that both engines give are in ``test_error_codes_parity.py``.
"""

import re
import struct
import zipfile
from pathlib import Path

import pytest

import arcadedb
from arcadedb import ArcadeDBError, exceptions
from arcadedb.jvm import get_jar_path, start_jvm
from tests import conftest

E = "com.arcadedb.exception."

_CLUSTER = "raised between the servers of a cluster or by the Java remote client, which neither package wraps"
_TRANSACTION = "TransactionException has a code for two of its messages only, and neither is what this one says"
_DATABASE_OPERATION = "DatabaseOperationException has a code for one of its messages only, and this is not that failure"
_ILLEGAL_ARGUMENT = (
    "IllegalArgumentException has a code for a failed type conversion only"
)
_WIRE = "raised inside a wire protocol or HTTP handler of the server, whose client gets it over the network"

# engine class -> why it keeps the code "unknown"
STAYS_UNKNOWN = {
    "com.arcadedb.engine.LocalBucket$CommittedReadInMotionException": "private to the engine, which catches it itself",
    E + "BrokenChunkChainException": _DATABASE_OPERATION + " (a corrupt record)",
    E + "DatabaseNotAvailableException": _DATABASE_OPERATION,
    E + "DatabaseLinkException": _DATABASE_OPERATION + " (a link cannot be followed)",
    E
    + "ExternalBucketNotFoundException": _DATABASE_OPERATION
    + " (the bucket for an external property is missing, not the database)",
    "com.arcadedb.database.LinkedCommit$HiddenRecordException": _DATABASE_OPERATION
    + " (a listener hides a record in the linked database)",
    E
    + "LinkedRecordsNotSupportedException": _ILLEGAL_ARGUMENT
    + " (the client cannot read linked record IDs)",
    E
    + "GraphBatchInProgressException": _DATABASE_OPERATION
    + " (a second graph batch)",
    E
    + "TransactionCommittedRemotelyException": _TRANSACTION
    + " (it is committed: no retry)",
    E
    + "LinkedCommitIncompleteException": _TRANSACTION
    + " (already committed locally, retrying would duplicate linked edges)",
    E
    + "TransactionOutcomeUnknownException": _TRANSACTION
    + " (check what landed: no retry)",
    "com.arcadedb.network.binary.ReplicatedEntryTooLargeException": _TRANSACTION,
    E
    + "LeaderNotAvailableException": _CLUSTER
    + " (a follower found no leader: the wheel is single-node)",
    "com.arcadedb.server.http.HttpSessionException": _WIRE,
    "com.arcadedb.server.http.HttpSessionEndedException": _WIRE,
    "com.arcadedb.remote.RemoteIntermediaryRefusalException": _CLUSTER
    + " (resending may apply a write twice)",
    "com.arcadedb.remote.RemoteHttpComponent$RefusedBeforeRunningException": _CLUSTER
    + " (a private signal that the node did not run the request)",
    "com.arcadedb.postgres.PostgresCopyStatement$CopyException": _WIRE,
    E
    + "ProcedureCallFailedException": _ILLEGAL_ARGUMENT
    + " (the caller's own guard fired)",
    "com.arcadedb.mcp.MCPToolArgumentException": _WIRE,
    "com.arcadedb.database.UserCodeNesting$UserCodeNestingException": "a refusal of nested user code, not a mistake in the statement text, so syntax_error would send the caller to the wrong place",
    "com.arcadedb.server.BackupRefusedException": _ILLEGAL_ARGUMENT,
    "com.arcadedb.server.ServerSettingRefusedException": _ILLEGAL_ARGUMENT,
    "com.arcadedb.function.sql.geo.GeometryTooComplexException": _ILLEGAL_ARGUMENT
    + " (the geometry exceeds the limit on segment intersections)",
    "com.arcadedb.database.LocalOnlyScope$RefusedException": _WIRE
    + " (the HTTP GET handler enters the scope, so db.command advice does not apply)",
    "com.arcadedb.server.http.RequestRefusedBeforeExecutionException": _WIRE,
    "com.arcadedb.server.http.handler.batch.MalformedBatchRecordException": _WIRE,
    # new in the engine of 2026-12-11 (ArcadeData/arcadedb 5aa48a4034 and db058acfa9): each keeps the superclass it had, which the
    # table answers as it did before the subclass existed; the engine made the classes to classify them as client errors on its side
    "com.arcadedb.index.InvalidIndexDefinitionException": _ILLEGAL_ARGUMENT
    + " (an analyzer class that does not exist)",
    "com.arcadedb.index.NullIndexKeyException": _ILLEGAL_ARGUMENT
    + " (a null key component under the ERROR null strategy)",
    E
    + "ExplicitLockViolationException": _TRANSACTION
    + " (a write outside the resources an explicit LOCK named)",
}


def _names(data):
    """``(class name, superclass name or None)`` of a class file (JVMS 4.1 and 4.4)."""
    count = struct.unpack_from(">H", data, 8)[0]
    pool, index, at = {}, 1, 10
    while index < count:
        tag = data[at]
        at += 1
        if tag == 1:  # Utf8
            size = struct.unpack_from(">H", data, at)[0]
            pool[index] = data[at + 2 : at + 2 + size]
            at += 2 + size
        elif tag in (7, 8, 16, 19, 20):  # Class and the other one-index entries
            pool[index] = struct.unpack_from(">H", data, at)[0]
            at += 2
        elif tag == 15:  # MethodHandle
            at += 3
        elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
            at += 4
        elif tag in (5, 6):  # Long and Double take two slots
            at += 8
            index += 1
        else:
            raise ValueError(f"unknown constant pool tag {tag}")
        index += 1
    this, parent = struct.unpack_from(">HH", data, at + 2)

    def name(entry):
        return pool[pool[entry]].decode().replace("/", ".") if entry else None

    return name(this), name(parent)


@pytest.fixture(scope="module")
def parents():
    """``{engine class: its superclass}`` of every ``com.arcadedb`` class in the jars of the wheel."""
    found = {}
    for jar in sorted(Path(get_jar_path()).glob("*.jar")):
        with zipfile.ZipFile(jar) as archive:
            for entry in archive.namelist():
                if entry.startswith("com/arcadedb/") and entry.endswith(".class"):
                    name, parent = _names(archive.read(entry))
                    found[name] = parent
    return found


def _listed():
    return {name for rule in exceptions._RULES for name in rule.java}


def _ancestors(name, parents):
    """The superclasses of an engine class, nearest first: from the jars while they are engine classes, then from the JVM."""
    parent = parents[name]
    while parent in parents:
        yield parent
        parent = parents[parent]
    if parent and parent.startswith("java."):
        import jpype

        start_jvm()
        java_class = jpype.JClass(parent).class_
        while java_class is not None:
            yield str(java_class.getName())
            java_class = java_class.getSuperclass()


def _subclasses_of_listed(parents):
    listed = _listed()
    return sorted(
        name
        for name in parents
        if not re.search(r"\$\d+$", name)
        and any(ancestor in listed for ancestor in _ancestors(name, parents))
    )


def test_the_reader_of_the_jars_finds_the_subclasses(parents):
    """The check below would pass on an empty list, so the list is checked first."""
    found = _subclasses_of_listed(parents)
    for name in (
        E + "CommandSemanticException",  # a direct subclass of a listed class
        E + "WALVersionGapException",
        E + "ValueOutOfRangeException",  # below a listed JDK class
    ):
        assert name in found
    assert (
        parents[E + "WALVersionGapException"] == E + "ConcurrentModificationException"
    )


def test_every_subclass_of_a_listed_class_has_a_decision(parents):
    undecided = {
        name: parents[name]
        for name in _subclasses_of_listed(parents)
        if name not in _listed() and name not in STAYS_UNKNOWN
    }
    assert not undecided, (
        "name each class in a row of arcadedb.exceptions._RULES (and in how-to/errors.adoc), or give it a reason in "
        f"STAYS_UNKNOWN (class: superclass): {undecided}"
    )


def test_no_class_is_both_in_the_table_and_left_unknown():
    assert not _listed() & set(STAYS_UNKNOWN)


# ------------------------------------------------------------------------------------- live failures that need 26.12.1


def pattern_outside_a_boolean(db):
    db.query("opencypher", "MATCH (p:V) RETURN size((p)-->()) AS n").to_list()


def equivalent_index_under_another_name(db):
    db.command("sql", "CREATE INDEX first ON T (id) UNIQUE")
    db.command("sql", "CREATE INDEX second ON T (id) UNIQUE")


def drop_a_missing_constraint(db):
    db.command("opencypher", "DROP CONSTRAINT nope")


def drop_a_missing_cypher_index(db):
    db.command("opencypher", "DROP INDEX nope")


@pytest.mark.parametrize(
    "scenario, class_name, code, cause",
    [
        (
            pattern_outside_a_boolean,
            "QuerySyntaxError",
            "syntax_error",
            "com.arcadedb.exception.CommandParsingException",  # engine 26.12.1 raises the parent class for this statement
        ),
        (
            equivalent_index_under_another_name,
            "SchemaError",
            "already_exists",
            E + "EquivalentIndexException",
        ),
        (
            drop_a_missing_constraint,
            "SchemaError",
            "schema",
            E + "ConstraintDropFailedException",
        ),
        (
            drop_a_missing_cypher_index,
            "SchemaError",
            "schema",
            E + "IndexDropFailedException",
        ),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_a_new_failure_of_26_12_1_has_its_code(
    tmp_path, scenario, class_name, code, cause
):
    with arcadedb.create_database(str(tmp_path / "db")) as db:
        db.command("sql", "CREATE VERTEX TYPE V")
        db.command("sql", "CREATE DOCUMENT TYPE T")
        db.command("sql", "CREATE PROPERTY T.id INTEGER")
        with pytest.raises(ArcadeDBError) as caught:
            scenario(db)
    error = caught.value
    assert (type(error).__name__, error.code, error.cause) == (class_name, code, cause)
    assert error.hint and str(error).startswith(f"[{code}] {error.hint} ")


def test_the_hint_for_an_equivalent_index_does_not_say_to_choose_another_name(tmp_path):
    """A name is not what conflicts there: the same properties are indexed already, and engine 26.12.1 refuses ``IF NOT EXISTS`` under a new name too."""
    with arcadedb.create_database(str(tmp_path / "db")) as db:
        db.command("sql", "CREATE DOCUMENT TYPE T")
        db.command("sql", "CREATE PROPERTY T.id INTEGER")
        db.command("sql", "CREATE INDEX first ON T (id) UNIQUE")
        with pytest.raises(arcadedb.SchemaError) as caught:
            db.command("sql", "CREATE INDEX second ON T (id) UNIQUE")
        assert "choose another name" not in caught.value.hint
        assert "IF NOT EXISTS" not in caught.value.hint


# ------------------------------------------------------------- live failures of the engine after 26.12.1 (27.1.1-SNAPSHOT)


def analyzer_that_does_not_exist(db):
    db.command("sql", "CREATE PROPERTY T.s STRING")
    db.command("sql", 'CREATE INDEX ON T (s) FULL_TEXT METADATA {"analyzer": "Nope"}')


def null_key_under_the_error_strategy(db):
    db.command("sql", "CREATE PROPERTY T.a INTEGER")
    with db.transaction():
        db.command("sql", "INSERT INTO T SET a = 1")
        db.command("sql", "INSERT INTO T SET b = 2")
    db.command("sql", "CREATE INDEX ON T (a) NOTUNIQUE NULL_STRATEGY ERROR")


def write_to_a_type_the_lock_did_not_name(db):
    db.command("sql", "CREATE DOCUMENT TYPE A BUCKETS 1")
    db.command(
        "sqlscript", "BEGIN; LOCK TYPE A; INSERT INTO T SET x = 1; COMMIT;"
    ).close()


@pytest.mark.parametrize(
    "scenario, now, before",
    [
        (
            analyzer_that_does_not_exist,
            ("SchemaError", "schema", "com.arcadedb.index.IndexBuildRefusedException"),
            ("ArcadeDBError", "unknown", "java.lang.ClassNotFoundException"),
        ),
        (
            null_key_under_the_error_strategy,
            ("SchemaError", "schema", "com.arcadedb.index.IndexBuildRefusedException"),
            ("ArcadeDBError", "unknown", "java.lang.IllegalArgumentException"),
        ),
        (
            write_to_a_type_the_lock_did_not_name,
            ("ArcadeDBError", "unknown", E + "ExplicitLockViolationException"),
            ("ArcadeDBError", "unknown", E + "TransactionException"),
        ),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_a_new_refusal_of_the_engine_after_26_12_1_has_its_code(
    tmp_path, scenario, now, before
):
    """The four classes of ArcadeData/arcadedb 5aa48a4034 and db058acfa9 (#669): an index build refused for its definition or a key is
    ``schema`` (the build class is in the table), and the lock violation stays ``unknown`` for the reason in ``STAYS_UNKNOWN``. The engine
    26.12.1 words these failures with the classes it had before; ``before`` is what it gives.
    """
    with arcadedb.create_database(str(tmp_path / "db")) as db:
        db.command("sql", "CREATE DOCUMENT TYPE T")
        with pytest.raises(ArcadeDBError) as caught:
            scenario(db)
    error = caught.value
    assert (type(error).__name__, error.code, error.cause) == (
        now if conftest.ENGINE_RELEASE > (26, 12, 1) else before
    )
