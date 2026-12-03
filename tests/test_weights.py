import unittest
from unittest.mock import patch

import torch
from torch import nn
from weight_fixture import WeightFixture

from flexglue import FlexGlue
from flexglue.utils import ops


class WeightLoadingTest(WeightFixture):
    def test_default_copy_and_preloaded_mapping(self):
        raw = {"matcher.x": torch.tensor([1.0]), "extractor.y": torch.tensor([2.0])}
        torch.save(raw, self.path)
        with patch.object(torch, "load", wraps=torch.load) as load:
            self.assertTrue(
                torch.equal(
                    ops.load_state_dict(self.path, "matcher.")["x"], raw["matcher.x"]
                )
            )
            load.assert_called_once_with(
                self.path, map_location="cpu", weights_only=True
            )
        with patch.object(torch, "load", side_effect=AssertionError("unexpected read")):
            self.assertIs(
                ops.load_state_dict(self.path, "extractor.", state_dict=raw)["y"],
                raw["extractor.y"],
            )
        self.assertEqual(set(raw), {"matcher.x", "extractor.y"})

    def test_missing_prefix_in_preloaded_mapping(self):
        with self.assertRaisesRegex(KeyError, "No weights with prefix"):
            ops.load_state_dict(self.path, "matcher.", state_dict={})

    def test_legacy_format_uses_copy_loader(self):
        torch.save(self.state, self.path, _use_new_zipfile_serialization=False)
        with patch.object(torch, "load", wraps=torch.load) as load:
            actual = FlexGlue(weights=self.path, **self.conf)
        load.assert_called_once_with(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})

    def test_standalone_matcher_reads_once(self):
        with patch.object(torch, "load", wraps=torch.load) as load:
            actual = self.build()
            self.assertEqual(load.call_count, 1)
            self.assertNotIn("mmap", load.call_args.kwargs)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, self.original.state_dict()[name]))

    def test_legacy_load_weights_overrides_receive_one_argument_before_reads(self):
        class Descriptor(nn.Module):
            def __init__(self, *, weights, state_dict, **kwargs):
                super().__init__()
                self.source = state_dict
                self.raw = ops.load_state_dict(
                    weights, "extractor.", state_dict=state_dict
                )

        base_loader = FlexGlue.load_weights
        for describe in (False, True):
            for style in ("subclass", "class"):
                with self.subTest(describe=describe, style=style):
                    state = {**self.state, "extractor.x": torch.tensor([3.0])}
                    torch.save(state, self.path)
                    calls = []
                    with patch.object(
                        ops, "_read_state_dict", wraps=ops._read_state_dict
                    ) as read:

                        def override(instance, weights):
                            calls.append((instance, weights, read.call_count))
                            return base_loader(instance, weights)

                        class Custom(FlexGlue):
                            load_weights = override

                        patcher = (
                            patch.object(FlexGlue, "load_weights", override)
                            if style == "class"
                            else patch.object(FlexGlue, "load_weights", base_loader)
                        )
                        with patcher, patch(
                            "flexglue.flexglue.DINOv3Descriptor", Descriptor
                        ):
                            cls = FlexGlue if style == "class" else Custom
                            model = cls(
                                weights=self.path,
                                **{
                                    **self.conf,
                                    "describe": describe,
                                },
                            )
                    self.assertEqual(calls, [(model, self.path, 0)])
                    self.assertEqual(read.call_count, 2 if describe else 1)
                    self.assertEqual(model.loaded_heads, {0, 1, 2})
                    for name, value in self.original.state_dict().items():
                        self.assertTrue(torch.equal(model.state_dict()[name], value))
                    if describe:
                        self.assertIsNone(model.descriptor.source)
                        self.assertTrue(
                            torch.equal(model.descriptor.raw["x"], state["extractor.x"])
                        )

    def test_original_loader_bound_to_another_instance_is_not_bypassed(self):
        other = FlexGlue(weights=None, **self.conf)
        torch.save(self.state, self.path)

        class Rebound(FlexGlue):
            def __getattribute__(self, name):
                if name == "load_weights":
                    return other.load_weights
                return super().__getattribute__(name)

        with patch.object(ops, "_read_state_dict", wraps=ops._read_state_dict) as read:
            Rebound(weights=self.path, **self.conf)
        self.assertEqual(read.call_count, 1)
        for name, value in self.original.state_dict().items():
            self.assertTrue(torch.equal(other.state_dict()[name], value))

    def test_default_constructor_copies_independent_of_checkpoint_rewrite(self):
        actual = self.build()
        before = {k: v.detach().clone() for k, v in actual.state_dict().items()}
        torch.save({k: torch.zeros_like(v) for k, v in self.state.items()}, self.path)
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_combined_constructor_reads_once(self):
        class Descriptor(nn.Module):
            def __init__(self, *, weights, state_dict, **kwargs):
                super().__init__()
                self.raw = ops.load_state_dict(
                    weights, "extractor.", state_dict=state_dict
                )

        state = {**self.state, "extractor.x": torch.tensor([3.0])}
        with patch("flexglue.flexglue.DINOv3Descriptor", Descriptor):
            with patch.object(torch, "load", wraps=torch.load) as load:
                actual = self.build(state, describe=True)
                self.assertEqual(load.call_count, 1)
        self.assertTrue(torch.equal(actual.descriptor.raw["x"], state["extractor.x"]))
        self.assertIsInstance(actual.conf.weights, str)
        self.assertNotIn("state_dict", vars(actual.conf))


if __name__ == "__main__":
    unittest.main()
