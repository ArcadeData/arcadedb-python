"""A value that is already a tag passes through the parameter encoder unchanged (#693).

The columnar and Arrow insert paths hand ``_prep`` values that ``_default`` already tagged (``{"\\u0001": ["T", ...]}``). Treating a
map with the tag key as a user map and wrapping it again made the engine receive a ``HashMap`` for a DATETIME column. conftest.py
collects this file on the native backend only (the codec lives in the native package).
"""

import datetime as dt

from arcadedb._native import codec


def test_an_already_tagged_value_is_not_wrapped_again():
    tagged = codec._Tag({codec.TAG: ["T", "2020-01-01T00:00:00.000000"]})
    assert codec._prep(tagged) == tagged
    assert codec._prep([tagged]) == [tagged]


def test_a_datetime_is_one_tag_after_the_encoder():
    value = codec._default(dt.datetime(2020, 1, 1))
    assert list(value) == [codec.TAG]


def test_a_user_map_with_the_tag_key_is_written_as_a_tagged_map():
    user = {codec.TAG: ["f", "NaN"]}
    assert codec._prep(user) == {codec.TAG: ["m", [[codec.TAG, ["f", "NaN"]]]]}
    assert codec._prep({"a": user}) == {"a": codec._prep(user)}
