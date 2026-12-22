import unittest

import numpy as np
import pandas as pd

from data.splits import temporal_split, user_position


class DatasetTests(unittest.TestCase):
    def test_temporal_split(self):
        catalog = pd.DataFrame(
            {"title": ["A", "B", "C", "D"], "genres": ["Drama"] * 4},
            index=pd.Index([10, 20, 30, 40], name="movie_id"),
        )
        data = temporal_split(
            np.array([2, 2, 2, 9, 9, 9]),
            np.array([10, 20, 30, 40, 30, 20]),
            np.array([1, 3, 2, 2, 1, 3]),
            catalog,
        )
        if (
            data.train.nnz != 2
            or not np.array_equal(data.validation, [2, 3])
            or not np.array_equal(data.test, [1, 1])
        ):
            self.fail("Temporal split")
        if user_position(data, 9) != 1 or not np.array_equal(
            user_position(data, [9, 2]), [1, 0]
        ):
            self.fail("External user IDs")
        if not np.array_equal(data.train.indices, [0, 2]):
            self.fail("Train-only history")
