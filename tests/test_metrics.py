import unittest

import numpy as np

from training.metrics import metrics, target_ranks


class RankingTests(unittest.TestCase):
    def test_known_ranks(self):
        recommendations = np.array([[2, 1, 0], [1, 2, 3], [4, 5, 6]])
        targets = np.array([2, 3, 0])
        ranks = target_ranks(recommendations, targets)
        score = metrics(recommendations, targets, 3)
        if not np.array_equal(ranks, [1, 3, np.inf]):
            self.fail("Target ranks")
        if not np.allclose([score.hr, score.ndcg, score.mean_ap], [2 / 3, 0.5, 4 / 9]):
            self.fail("Ranking metrics")
