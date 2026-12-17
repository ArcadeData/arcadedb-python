"""A float32 array of two or more dimensions is not sent as a flat float[] (#693).

The side buffer and the "F" tag carry a float[], so a 2-D array lost its shape on the way to the engine. Only a 1-D float32 array is a vector.
"""

import numpy as np

from arcadedb._native import codec


def test_a_2d_float32_array_keeps_its_shape():
    matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
    side = [[], 0]
    assert codec._default(matrix, side) == matrix.tolist()
    assert side == [[], 0]


def test_a_1d_float32_array_still_goes_to_the_side_buffer():
    vector = np.arange(3, dtype=np.float32)
    side = [[], 0]
    assert codec._default(vector, side) == {codec.TAG: ["B", 0, 3]}
    assert side[1] == 3
