"""Sparse matching represents an empty input with unmatched output arrays."""
import unittest

import torch

from flexglue import FlexGlue


class SparseEmptyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = FlexGlue(
            weights=None,
            describe=False,
            input_dim=4,
            descriptor_dim=8,
            search_dim=4,
            num_heads=2,
            n_layers=1,
            mp=None,
        ).eval()

    def test_empty_points_return_unmatched_outputs_with_zero_gradients(self):
        for batch in (1, 2):
            for counts in ((0, 3), (3, 0), (0, 0)):
                data = [
                    {
                        "features": torch.rand(batch, 4, 2, 3),
                        "image_size": torch.tensor([[24.0, 16.0]]).expand(batch, -1),
                        "keypoints": torch.rand(batch, count, 2) * 10 + 1,
                    }
                    for count in counts
                ]
                for gemm, exact in ((False, False), (True, False), (True, True)):
                    with self.subTest(
                        batch=batch, counts=counts, gemm=gemm, exact=exact
                    ):
                        self.model.zero_grad(set_to_none=True)
                        result = self.model.match(
                            *data, sparse=True, gemm_nn=gemm, exact_nn=exact
                        )
                        for i, count in enumerate(counts):
                            confidence = result[f"confidence{i}"]
                            scores = result[f"matching_scores{i}"]
                            matches = result[f"matches{i}"]
                            self.assertEqual(matches.shape, (batch, count))
                            self.assertEqual(scores.shape, (batch, count))
                            self.assertEqual(matches.dtype, torch.long)
                            self.assertEqual(scores.dtype, confidence.dtype)
                            self.assertEqual(
                                matches.device, data[i]["keypoints"].device
                            )
                            self.assertEqual(scores.device, confidence.device)
                            self.assertTrue((matches == -1).all())
                            self.assertTrue((scores == 0).all())
                        sum(
                            result[f"matching_scores{i}"].sum() for i in (0, 1)
                        ).backward()
                        self.assertIsNotNone(self.model.heads[1].matchability.bias.grad)
                        for parameter in self.model.parameters():
                            if parameter.grad is not None:
                                self.assertTrue((parameter.grad == 0).all())

    def test_empty_result_promotes_both_score_dtypes(self):
        first = torch.empty(1, 0, dtype=torch.float64, requires_grad=True)
        second = torch.full((1, 3), torch.nan, dtype=torch.float32, requires_grad=True)
        result = self.model.sparse_matches(
            {"confidence0": first, "confidence1": second},
            {"keypoints": torch.empty(1, 0, 2)},
            {"keypoints": torch.zeros(1, 3, 2)},
            self.model.conf,
        )
        left, right = result["matching_scores0"], result["matching_scores1"]
        self.assertEqual(left.dtype, torch.float64)
        self.assertEqual(right.dtype, torch.float64)
        self.assertTrue((right == 0).all())
        gradients = torch.autograd.grad(left.sum() + right.sum(), (first, second))
        for gradient in gradients:
            self.assertTrue((gradient == 0).all())


if __name__ == "__main__":
    unittest.main()
