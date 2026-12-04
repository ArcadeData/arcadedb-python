"""graph_batch refuses an edge endpoint that is not an existing vertex (ArcadeData/arcadedb-python#506).

The engine's GraphBatch takes the RIDs of an edge on trust. A flush or close that gets a RID of no record, or of a document,
fails after the edge records are written, and no vertex then leads to any edge of the load. Both builds check the endpoints
before they buffer, so a refused call leaves nothing behind and the rest of the load stays whole.
"""

import pytest

import arcadedb
from arcadedb import ArcadeDBError


@pytest.fixture
def graph(tmp_path):
    with arcadedb.create_database(str(tmp_path / "db")) as db:
        db.command("sql", "CREATE VERTEX TYPE V")
        db.command("sql", "CREATE EDGE TYPE E")
        db.command("sql", "CREATE DOCUMENT TYPE D")
        with db.transaction():
            db.command("sql", "INSERT INTO D SET n = 1")
        yield db


def _count(db, query):
    return db.query("sql", query).first().get("c") or 0


def _bad_endpoint(db, kind, vertices):
    bucket = vertices[0].split(":")[0]
    if kind == "missing_position":
        return bucket + ":99999"
    if kind == "missing_bucket":
        return "#999:0"
    if kind == "document":
        return db.query("sql", "SELECT FROM D").first().get_rid()
    # an edge record: a RID that exists and is not a vertex
    return db.query("sql", "SELECT FROM E").first().get_rid()


def _per_edge(batch, sources, destinations):
    for source, destination in zip(sources, destinations):
        batch.new_edge(source, "E", destination)


def _bulk(batch, sources, destinations):
    batch.new_edges(sources, "E", destinations)


def _bulk_typed(batch, sources, destinations):
    batch.new_edges(sources, "E", destinations, [{"w": 1} for _ in sources])


def _bulk_text(batch, sources, destinations):
    batch.new_edges(sources, "E", destinations, [{"w": [str(1)]} for _ in sources])


@pytest.mark.parametrize("side", ["source", "destination"])
@pytest.mark.parametrize(
    "kind", ["missing_position", "missing_bucket", "document", "edge"]
)
@pytest.mark.parametrize("add", [_per_edge, _bulk, _bulk_typed, _bulk_text])
def test_a_bad_endpoint_is_refused_and_the_rest_of_the_load_stays(
    graph, add, kind, side
):
    db = graph
    with db.graph_batch() as batch:
        vertices = batch.create_vertices("V", [{"n": i} for i in range(80)])
        batch.new_edge(vertices[70], "E", vertices[71])
    bad = _bad_endpoint(db, kind, vertices)
    batch = db.graph_batch()
    add(batch, vertices[:40], vertices[1:41])
    # 40 edges in the refused call (above the floor of the typed route), the bad one last: none of them may be buffered
    sources, destinations = vertices[20:60], vertices[21:61]
    (sources if side == "source" else destinations)[-1] = bad
    if add is _per_edge:
        sources, destinations = sources[-1:], destinations[-1:]
    with pytest.raises(ArcadeDBError) as caught:
        add(batch, sources, destinations)
    assert bad in str(caught.value)
    if kind.startswith("missing"):
        assert caught.value.code == "record_not_found"
    assert batch.get_buffered_edge_count() == 40
    batch.close()
    edges = 41  # the one of the first batch and the 40 of the accepted call
    assert _count(db, "SELECT count(*) AS c FROM E") == edges
    assert _count(db, "SELECT sum(out('E').size()) AS c FROM V") == edges
    assert _count(db, "SELECT sum(in('E').size()) AS c FROM V") == edges


def test_vertices_of_an_open_transaction_and_vertex_objects_are_accepted(graph):
    db = graph
    batch = db.graph_batch()
    with db.transaction():
        first = db.command("sql", "CREATE VERTEX V SET n = 1").first().get_vertex()
        second = db.command("sql", "CREATE VERTEX V SET n = 2").first().get_vertex()
        batch.new_edge(first, "E", second)
        batch.new_edges([second.get_rid()], "E", [first.get_rid()])
    batch.close()
    assert _count(db, "SELECT sum(out('E').size()) AS c FROM V") == 2


def test_a_deleted_vertex_is_refused(graph):
    db = graph
    with db.graph_batch() as batch:
        vertices = batch.create_vertices("V", 3)
    with db.transaction():
        delete = f"DELETE FROM {vertices[2]}"  # nosec B608 - a RID this test made
        db.command("sql", delete)
    with db.graph_batch() as batch:
        with pytest.raises(arcadedb.RecordNotFoundError):
            batch.new_edge(vertices[0], "E", vertices[2])
