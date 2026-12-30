from copy import deepcopy
from unittest import TestCase

from scripts.decode_d58.draft import greedy
from scripts.decode_d58.integrity import shapes, check_weights, fork, active, compare, checked, dimensions
from scripts.decode_d58.primitive import verify_report, SIZES


class Tensor:
    def __init__(self, shape, values=(), dtype="fp16"):
        self.shape = shape
        self.dtype = dtype
        self.values = list(values)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows = key[2].stop
            return Tensor((1, 2, rows, 256), self.values[:rows], self.dtype)
        return Tensor(self.shape, self.values[key], self.dtype)


class KV:
    def __init__(self, offset):
        self.keys = Tensor((1, 2, 256, 256), list(range(256)))
        self.values = Tensor((1, 2, 256, 256), list(range(256)))
        self.offset = offset


class Linear:
    def __init__(self):
        self.cache = [Tensor((1, 3, 6144), (11, 12)), Tensor((1, 16, 128, 128), (13,), "fp32")]
        self.lengths = None
        self.left_padding = None


def state(offset=255):
    return [KV(offset) if i % 4 == 3 else Linear() for i in range(24)]


def exact(a, b):
    return a.values == b.values


class CacheChecks(TestCase):
    def test_active_state_includes_all_conv_delta_and_kv_tensors(self):
        first = state()
        second = [fork(item) for item in first]
        self.assertEqual(len(active(first, 255)), 48)
        compare(first, second, 255, exact)
        for i, entry in enumerate(second):
            self.assertIsNot(entry, first[i])
            if isinstance(entry, KV):
                self.assertIsNot(entry.keys, first[i].keys)
                self.assertIsNot(entry.values, first[i].values)
                entry.keys.values[255] = -1
                entry.values.values[255] = -2
                self.assertEqual(first[i].keys.values[255], 255)
            else:
                self.assertIsNot(entry.cache, first[i].cache)
                entry.cache[1] = Tensor(entry.cache[1].shape, (13,), "fp32")
        compare(first, second, 255, exact)

    def test_one_bit_or_offset_change_vetoes(self):
        first = state()
        for mutate in (
            lambda c: c[0].cache[0].values.append(1),
            lambda c: c[22].cache[1].values.append(1),
            lambda c: c[23].values.values.__setitem__(254, 0),
            lambda c: c[3].keys.values.__setitem__(0, 77),
            lambda c: setattr(c[19], "offset", 256),
            lambda c: setattr(c[9], "lengths", [2]),
            lambda c: setattr(c[14], "left_padding", [1]),
            lambda c: setattr(c[0].cache[1], "dtype", "fp16"),
            lambda c: setattr(c[15].values, "shape", (1, 2, 1, 256)),
            lambda c: c.pop(),
            lambda c: c.reverse(),
        ):
            second = deepcopy(first)
            mutate(second)
            with self.assertRaises(ValueError):
                compare(first, second, 255, exact)

    def test_shape_only_rejection_before_loading_or_emitting(self):
        first = state()
        for bad in (True, 0, -1, 255.0, 257):
            with self.assertRaises(ValueError):
                active(first, bad)

    def test_target_cannot_use_the_draft_slice(self):
        logits = Tensor((1, 248320), (0, 1))
        hidden = Tensor((1, 1, 1024), (1, 2))
        checked(logits, hidden, 1, "fp16")
        for pair in ((Tensor((1, 32768)), hidden), (Tensor((2, 248320)), hidden),
                     (Tensor((1, 248320), dtype="fp32"), hidden), (logits, Tensor((1, 2, 1024)))):
            with self.assertRaises(ValueError):
                checked(*pair, 1, "fp16")

    def test_nonfinite_loser_also_rejects_the_draft(self):
        from math import isfinite
        from types import SimpleNamespace

        fake = SimpleNamespace(float16="fp16", isfinite=lambda v: map(isfinite, v.values),
                               all=lambda v: SimpleNamespace(item=lambda: all(v)),
                               argmax=lambda v, axis: SimpleNamespace(item=lambda: 0),
                               eval=lambda *args: None)
        logits = Tensor((1, 32768), (3.0, 1.0))
        self.assertEqual(greedy(fake, logits, 32768), 0)
        logits.values[1] = -float("inf")
        with self.assertRaises(FloatingPointError):
            greedy(fake, logits, 32768)
        with self.assertRaises(ValueError):
            greedy(fake, logits, 248320)

    def test_mtp_uses_one_complete_native_layer_and_no_extra_matrix(self):
        table = {k: Tensor(shape) for k, shape in shapes().items()}
        self.assertEqual(len(table), 15)
        self.assertEqual(table["mtp.fc.weight"].shape, (1024, 2048))
        self.assertEqual(table["mtp.layers.0.self_attn.q_proj.weight"].shape, (4096, 1024))
        result = check_weights(table, "fp16")
        self.assertGreater(result, 39 * 2**20)
        self.assertLess(result, 40 * 2**20)
        for mutate in (
            lambda t: t.pop("mtp.fc.weight"),
            lambda t: t.update({"lm_head.weight": Tensor((248320, 1024))}),
            lambda t: setattr(t["mtp.norm.weight"], "dtype", "fp32"),
            lambda t: setattr(t["mtp.fc.weight"], "shape", (2048, 1024)),
        ):
            changed = deepcopy(table)
            mutate(changed)
            with self.assertRaises(ValueError):
                check_weights(changed, "fp16")

    def test_dispatch_allows_only_aligned_single_projection_rows(self):
        self.assertEqual(dimensions(1024, 248320), 8)
        self.assertEqual(dimensions(1024, 3584), 4)
        for dims in ((1024, 16), (1023, 3584), (1024, 4097), (64, 512), (0, 1024), (1024, 0)):
            with self.assertRaises(ValueError):
                dimensions(*dims)


class PrimitiveReceipts(TestCase):
    def sample(self):
        return dict(device="Apple M5", metal=True, models=0, kv_offsets=[255, 256, 257],
                    rolled_back=True, compile_and_first_ns=1000,
                    cases=[dict(k=k, rows=n, family=family, exact=[True, True], native_ns=23, pair_ns=18)
                           for k, n in SIZES for family in ("dense", "edge")])

    def test_primitive_requires_both_native_rows_each_condition_and_real_rollback(self):
        verify_report(self.sample())
        for mutate in (
            lambda t: t["cases"].pop(),
            lambda t: t["cases"][-1].update(family="dense"),
            lambda t: t["cases"][0].update(exact=[True, False]),
            lambda t: t["cases"][1].update(exact=[1, 1]),
            lambda t: t["cases"][2].update(pair_ns=0),
            lambda t: t.update(metal=False),
            lambda t: t.update(device="Apple M3"),
            lambda t: t.update(models=1),
            lambda t: t.update(rolled_back=False),
            lambda t: t.update(kv_offsets=[255, 256, 256]),
        ):
            item = self.sample()
            mutate(item)
            with self.assertRaises(ValueError):
                verify_report(item)
