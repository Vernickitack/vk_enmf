import unittest

import torch

from models.enmf import (
    Config,
    ENMFItemBased,
    ENMFUserBased,
    dense_loss,
    weighted_square_loss,
)


class LossTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        torch.manual_seed(42)
        anchors = torch.randn(4, 3, requires_grad=True)
        targets = torch.randn(5, 3, requires_grad=True)
        weights = torch.randn(3, requires_grad=True)
        rows = torch.tensor([0, 0, 1, 3])
        columns = torch.tensor([1, 3, 0, 2])
        for c0 in (0.25, 0.5, 1.0):
            dense = dense_loss(anchors, targets, weights, rows, columns, c0)
            efficient = weighted_square_loss(
                anchors, targets, weights, rows, columns, c0
            ) + len(rows)
            if not torch.allclose(dense, efficient, atol=1e-5):
                self.fail("Weighted loss")
            derivatives = torch.autograd.grad(dense, (anchors, targets, weights))
            other = torch.autograd.grad(efficient, (anchors, targets, weights))
            if not all(
                torch.allclose(a, b, atol=1e-5) for a, b in zip(derivatives, other)
            ):
                self.fail("Weighted loss gradient")

    def test_orientations(self):
        config = Config(4, 0, 0.5)
        user = ENMFUserBased(3, 4, config)
        item = ENMFItemBased(3, 4, config)
        item.load_state_dict(user.state_dict())
        rows = torch.tensor([0, 1, 2])
        columns = torch.tensor([1, 3, 0])
        if not torch.allclose(
            user(torch.arange(3), rows, columns), item(torch.arange(4), columns, rows)
        ):
            self.fail("Transposed objective")
