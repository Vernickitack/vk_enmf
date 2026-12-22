import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from models.enmf import Config, ENMFUserBased
from training.metrics import block_topk, top_unseen


class InferenceTests(unittest.TestCase):
    def test_block_topk(self):
        torch.manual_seed(8)
        model = ENMFUserBased(3, 15, Config(4, 0, 0.5)).eval()
        history = csr_matrix((np.ones(3), ([0, 1, 2], [1, 2, 3])), shape=(3, 15))
        users = torch.arange(3)
        with torch.no_grad():
            full = top_unseen(model.scores(users), history, 6)
            values, items = block_topk(model, users, history, 6, 4)
        if not torch.equal(full.indices, items) or not torch.allclose(
            full.values, values
        ):
            self.fail("Blocked Top-K")
        if history[np.repeat(np.arange(3), 6), items.numpy().ravel()].sum():
            self.fail("Seen objects")
