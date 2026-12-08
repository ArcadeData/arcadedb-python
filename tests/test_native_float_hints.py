"""The ``fh`` hints of a native reply: one entry per row, the paths of its float32 values (ArcadeData/arcadedb-python#600).

A JSON number does not tell a ``FLOAT`` from a double, so ``NativeCodec.appendBatch`` names a ``Float`` property and a ``float[]`` nested
in a map or a list. ``Result.to_json()`` then writes them as float32 text, as the JVM wheel does. This file feeds a reply of the library's
shape to the Python side: no query runs, so it checks the decode and the text, and the library side is checked by the queries of
``test_to_json_engine_form.py`` on the wheel that CI builds. conftest.py collects this file on the native backend only.
"""

from arcadedb._native import database as native_database


def _row(props, hints):
    reply = {"rows": [props], "meta": [0], "fh": [hints]}
    native_database._hint_rows(reply)
    return native_database.NativeResult(reply["rows"][0], 0, None, {})


WIDE = float(__import__("numpy").float32(0.1))


def test_a_float_property_is_float32_text():
    row = _row({"f": WIDE, "d": WIDE}, [["f"]])
    assert row.to_json() == '{"f":0.1,"d":0.10000000149011612}'
    assert row.to_dict() == {"f": WIDE, "d": WIDE}


def test_a_float_vector_in_a_list_and_in_a_map_is_float32_text():
    props = {"l": [[WIDE, 0.5]], "m": {"k": [WIDE], "x": WIDE}}
    row = _row(props, [["l", 0], ["m", "k"]])
    assert row.to_json() == '{"l":[[0.1,0.5]],"m":{"k":[0.1],"x":0.10000000149011612}}'


def test_a_float_in_a_list_is_float32_text():
    row = _row({"l": [WIDE, WIDE]}, [["l", 1]])
    assert row.to_json() == '{"l":[0.10000000149011612,0.1]}'


def test_a_row_without_a_hint_is_a_plain_dict():
    reply = {"rows": [{"f": WIDE}, {"f": WIDE}], "meta": [0, 0], "fh": [0, [["f"]]]}
    native_database._hint_rows(reply)
    assert type(reply["rows"][0]) is dict
    assert reply["rows"][1].f32 == {("f",)}


def test_a_non_finite_float_stays_null():
    row = _row({"f": float("inf"), "l": [float("nan")]}, [["f"], ["l", 0]])
    assert row.to_json() == '{"f":null,"l":[null]}'
