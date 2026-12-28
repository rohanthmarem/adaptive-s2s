import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from inkling_duplex import apple_reply_adapter as adapter


@contextmanager
def cpu_math():
    import mlx.core as mx

    with mx.stream(mx.cpu):
        yield mx


def fixture(mx):
    import torch
    from mlx import nn

    weights = {}
    groups = {
        "linear_attention": [
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "mlp.down_proj",
        ],
        "full_attention": [
            "self_attn.q_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.down_proj",
        ],
    }
    names = []
    layers = []
    for i, (kind, paths) in enumerate(groups.items()):
        layer = nn.Module()
        layer.is_linear = kind == "linear_attention"
        for path in paths:
            parent, key = path.split(".")
            if not hasattr(layer, parent):
                setattr(layer, parent, nn.Module())
            linear = nn.Linear(4, 3, bias=False)
            linear.weight = mx.arange(12, dtype=mx.float16).reshape(3, 4) / 8
            setattr(getattr(layer, parent), key, linear)
            prefix = f"branches.{len(names)}."
            weights[prefix + "a"] = torch.arange(8, dtype=torch.float32).view(2, 4) / 16
            weights[prefix + "b"] = torch.arange(6, dtype=torch.float32).view(3, 2) / 8
            names.append(f"{i}.{path}")
        layer.eval()
        layer.freeze()
        layers.append(layer)
    rules = {"targets": groups, "rank": 2, "alpha": 4}
    return (
        SimpleNamespace(layers=layers),
        {"names": names, "rank": 2, "alpha": 4, "weights": weights},
        rules,
    )


class NativeProjection(unittest.TestCase):
    def test_matches_reference_and_restores_after_exception(self):
        import numpy as np

        with cpu_math() as mx:
            for folded in (False, True):
                base, saved, rules = fixture(mx)
                owner = base.layers[1].self_attn
                original = owner.q_proj
                x = mx.array([[1, 2, 3, 4]], dtype=mx.float16)
                expected = (
                    original(x)
                    + (
                        (x @ mx.array(saved["weights"]["branches.4.a"].numpy()).T)
                        @ mx.array(saved["weights"]["branches.4.b"].numpy()).T
                    )
                    * 2
                )
                with (
                    self.assertRaises(RuntimeError),
                    adapter.connected(base, saved, rules, folded=folded) as count,
                ):
                    self.assertEqual(count, 8)
                    self.assertIsNot(original, owner.q_proj)
                    actual = owner.q_proj(x)
                    self.assertEqual(actual.dtype, original(x).dtype)
                    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
                    raise RuntimeError("cancel")
                self.assertIs(owner.q_proj, original)

    def test_atomic_validation(self):
        with cpu_math() as mx:
            for change in ("shape", "nan", "missing", "reordered", "alpha", "duplicate", "alias"):
                base, saved, rules = fixture(mx)
                owner = base.layers[0].linear_attn
                first = owner.in_proj_qkv
                last = saved["weights"]["branches.7.b"]
                if change == "shape":
                    saved["weights"]["branches.7.b"] = last[1:]
                elif change == "nan":
                    last[1, 1] = float("nan")
                elif change == "missing":
                    del saved["weights"]["branches.7.a"]
                elif change == "reordered":
                    saved["names"].reverse()
                elif change == "alpha":
                    saved["alpha"] = 3
                elif change == "duplicate":
                    saved["names"][-1] = saved["names"][0]
                else:
                    base.layers[1].mlp.down_proj = first
                with self.assertRaises(ValueError), adapter.connected(base, saved, rules):
                    self.fail("should not install invalid weights")
                self.assertIs(first, owner.in_proj_qkv)

    def test_nested_use_cannot_overwrite_adapted_projection(self):
        with cpu_math() as mx:
            base, saved, rules = fixture(mx)
            with adapter.connected(base, saved, rules):
                current = base.layers[0].mlp.down_proj
                with self.assertRaises(ValueError), adapter.connected(base, saved, rules):
                    self.fail("should not stack adapters on a shared checkpoint")
                self.assertIs(current, base.layers[0].mlp.down_proj)
