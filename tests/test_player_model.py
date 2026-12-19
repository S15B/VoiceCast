import unittest

import torch

from app.main import ridge_prediction


class PlayerModelTests(unittest.TestCase):
    def test_percentages_use_every_actor(self):
        model = dict(names=list("ABCDEF"), center=torch.zeros(6), weight=torch.eye(6),
                     scale=2.)
        result = ridge_prediction(torch.zeros(6), model)
        self.assertAlmostEqual(sum(x["probability"] for x in result[:5]), 5 / 6)
        result = ridge_prediction(torch.tensor([0., 0., 0., 0., 0., 1.]), model)
        self.assertEqual(result[0]["name"], "F")
        self.assertAlmostEqual(result[0]["probability"], 1 / (1 + 5 * torch.exp(torch.tensor(-2.)).item()))
        self.assertAlmostEqual(sum(x["probability"] for x in result), 1., places=6)

    def test_center_and_rank(self):
        model = dict(names=["А", "Б"], center=torch.tensor([2., 0.]), weight=torch.eye(2))
        result = ridge_prediction(torch.tensor([1., .5]), model)
        self.assertEqual(result, [{"name": "Б", "score": .5}, {"name": "А", "score": -1.}])
