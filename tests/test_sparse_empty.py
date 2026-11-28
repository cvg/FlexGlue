"""Sparse matching represents an empty input with unmatched output arrays."""
import unittest

import torch

from flexglue import FlexGlue


class SparseEmptyTest(unittest.TestCase):
    def test_empty_points_return_unmatched_outputs(self):
        torch.manual_seed(7)
        model = FlexGlue(
            weights=None,
            describe=False,
            input_dim=4,
            descriptor_dim=8,
            search_dim=4,
            num_heads=2,
            n_layers=0,
            mp=None,
        ).eval()
        for n0, n1 in ((0, 3), (3, 0), (0, 0)):
            for gemm in (False, True):
                with self.subTest(n0=n0, n1=n1, gemm=gemm), torch.no_grad():
                    data = [
                        {
                            "features": torch.rand(1, 4, 2, 3),
                            "image_size": torch.tensor([[24.0, 16.0]]),
                            "keypoints": torch.rand(1, n, 2) * 10 + 1,
                        }
                        for n in (n0, n1)
                    ]
                    result = model.match(*data, sparse=True, gemm_nn=gemm)
                    for i, n in enumerate((n0, n1)):
                        self.assertEqual(result[f"matches{i}"].shape, (1, n))
                        self.assertEqual(result[f"matching_scores{i}"].shape, (1, n))
                        self.assertEqual(result[f"matches{i}"].dtype, torch.long)
                        self.assertEqual(
                            result[f"matches{i}"].device, data[i]["keypoints"].device
                        )
                        self.assertEqual(
                            result[f"matching_scores{i}"].dtype,
                            result[f"confidence{i}"].dtype,
                        )
                        self.assertEqual(
                            result[f"matching_scores{i}"].device,
                            result[f"confidence{i}"].device,
                        )
                        self.assertTrue(torch.all(result[f"matches{i}"] == -1))
                        self.assertTrue(torch.all(result[f"matching_scores{i}"] == 0))


if __name__ == "__main__":
    unittest.main()
