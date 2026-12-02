import tempfile
import unittest
from pathlib import Path

import torch

from flexglue import FlexGlue


class WeightFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "weights.pth")
        self.conf = dict(
            describe=False,
            input_dim=4,
            descriptor_dim=8,
            search_dim=4,
            num_heads=2,
            n_layers=2,
        )
        torch.manual_seed(0)
        self.original = FlexGlue(weights=None, **self.conf)
        self.state = {"matcher." + k: v for k, v in self.original.state_dict().items()}

    def build(self, state=None, **conf):
        torch.save(self.state if state is None else state, self.path)
        return FlexGlue(weights=self.path, **{**self.conf, **conf})
