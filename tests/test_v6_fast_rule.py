import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from inkling_duplex import rule_reader as rule
from scripts import v6_fast_rule as fast


def prompts(lengths=((23, 7), (3, 1), (4, 4), (7, 21)), width=192):
    ids = np.full((len(lengths), width), -1, np.int64)
    prior = np.zeros_like(ids, bool)
    current = np.zeros_like(ids, bool)
    for i, (old, new) in enumerate(lengths):
        length = old + new + 4
        ids[i, :length] = 2 * ((np.arange(length) + i * 3) % 31)
        prior[i, 1:old + 1] = True
        current[i, old + 3:length - 1] = True
    return {"ids": ids, "prior": prior, "current": current, "cue": np.arange(len(ids)) % 3}


def slice_rows(table, where):
    return {k: v[where] for k, v in table.items()}


def tensors(table):
    return tuple(torch.from_numpy(table[k].copy()) for k in ("ids", "prior", "current", "cue"))


def fixture():
    embedding = torch.randn(64, 1024, generator=torch.Generator().manual_seed(579)).mul_(0.03).half()
    model = rule.RuleReader(seed=296311).eval().requires_grad_(False)
    ids = fast.vocabulary(prompts())
    return embedding, model, ids, embedding[ids], model.export()


class FastRuleTests(unittest.TestCase):
    def setUp(self):
        self.embedding, self.model, self.ids, self.rows, self.state = fixture()
        self.table = prompts()
        self.digest = fast.compact_digest(self.ids, self.rows, self.state)
        self.policy = fast.FastRule(self.ids, self.rows, self.state, expected_sha256=self.digest)

    def assertExact(self, table):
        chunks = []
        for start in range(0, len(table["ids"]), 64):
            row = slice_rows(table, slice(start, start + 64))
            chunks.append(self.model(self.embedding, *tensors(row)))
        expected = torch.cat(chunks)
        eager = self.policy.eager(table)
        actual = self.policy(table)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(actual.requires_grad)
        self.assertTrue(torch.equal(eager, expected))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual > 0, expected > 0))
        return actual

    def assertRejected(self, table):
        for call in (self.policy.eager, self.policy):
            with self.assertRaises(ValueError):
                call(table)

    def test_noncontiguous_ids_map_exactly_and_eager_uses_unchanged_reader(self):
        self.assertTrue(torch.equal(self.ids, torch.arange(0, 62, 2)))
        self.assertTrue(self.policy.covers_exactly(self.table))
        self.assertFalse(self.policy.covers_exactly(prompts(((1, 1),))))
        before = {k: v.copy() for k, v in self.table.items()}
        self.assertExact(self.table)
        for i in range(len(self.table["ids"])):
            self.assertExact(slice_rows(self.table, slice(i, i + 1)))
        for key, value in self.table.items():
            np.testing.assert_array_equal(value, before[key])
        self.assertEqual(self.policy.verify(), self.digest)

    def test_frozen_fp16_gather_rms_positions_and_padding_are_exact(self):
        for old, new in ((1, 1), (3, 7), (31, 32), (64, 63), (127, 8), (1, 187)):
            with self.subTest(old=old, new=new):
                sample = prompts(((old, new), (2, 1)))
                ids, prior, current, cue = tensors(sample)
                starts, sizes = rule.validate(self.embedding, ids, prior, current, cue)
                expected, active = rule._turns(self.embedding, ids, starts, sizes)
                actual, mask = self.policy._gather(
                    self.policy._remap(sample), sample["prior"], sample["current"]
                )
                self.assertEqual(self.policy._rows.dtype, torch.float16)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(mask, active))
                length = expected.shape[1]
                self.assertTrue(torch.equal(self.policy._positions[:length], rule._positions(length, "cpu")))

    def test_full_width_adjacent_roles_no_padding_and_ambient_autocast(self):
        row = prompts(((187, 1),))
        row["prior"][:] = False
        row["current"][:] = False
        row["prior"][0, :191] = True
        row["current"][0, 191] = True
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertExact(row)
        self.assertExact(prompts(((1, 2), (2, 3)), width=9))

    def test_ragged_65_rows_follow_native_chunking_and_preserve_reverse_order(self):
        table = prompts(tuple((i % 9 + 1, i % 5 + 1) for i in range(65)))
        self.assertExact(table)
        self.assertExact(slice_rows(table, slice(None, None, -1)))
        for array in table.values():
            array.flags.writeable = False
        self.assertExact(table)

    def test_all_cues_and_both_turns_remain_live_after_binding(self):
        single = slice_rows(self.table, slice(0, 1))
        original = self.assertExact(single)
        for field in ("prior", "current"):
            row = {k: v.copy() for k, v in single.items()}
            row["ids"][row[field]] = row["ids"][row[field]][::-1]
            self.assertFalse(torch.equal(self.assertExact(row), original))
        for cue in (1, 2):
            self.assertFalse(torch.equal(self.assertExact(single | {"cue": np.array([cue])}), original))
        other = {k: v.copy() for k, v in single.items()}
        other["ids"][0, 0] = 12
        self.assertTrue(torch.equal(self.assertExact(other), original))

    def test_unknown_ids_in_all_regions_are_rejected_before_any_gather(self):
        table = prompts(((3, 4),) * 65)
        with patch.object(self.policy, "_gather", side_effect=AssertionError):
            for index in (0, 1, 4, 6, 10):
                with self.subTest(index=index):
                    bad = {k: v.copy() for k, v in table.items()}
                    bad["ids"][64, index] = 1
                    self.assertRejected(bad)

    def test_highest_vocabulary_id_and_padding_never_share_a_slot(self):
        row = prompts(((2, 5),), width=12)
        labels = np.where(row["ids"] < 0, -1, (row["ids"] // 2) % 2)
        ids = torch.tensor([0, 248319])
        rows = self.rows[:2]
        sparse = row | {"ids": np.where(labels < 0, -1, labels * 248319)}
        digest = fast.compact_digest(ids, rows, self.state)
        policy = fast.FastRule(ids, rows, self.state, expected_sha256=digest)
        expected = self.model(rows, *tensors(row | {"ids": labels}))
        self.assertTrue(torch.equal(policy(sparse), expected))
        self.assertTrue(torch.equal(policy.eager(sparse), expected))
        sparse["ids"][0, 1] = 248318
        with self.assertRaises(ValueError):
            policy(sparse)

    def test_invalid_masks_padding_fields_and_ranges_fail_in_both_arms(self):
        for name, where, value in (
            ("ids", (0, 0), -2), ("ids", (1, 1), -1), ("ids", (0, 0), 248320),
            ("prior", (0, 4), False), ("prior", 2, False), ("current", (0, 1), True),
            ("current", (0, 31), False), ("current", (0, 34), True),
            ("cue", 1, -1), ("cue", 2, 3),
        ):
            with self.subTest(name=name, where=where):
                bad = {k: v.copy() for k, v in self.table.items()}
                bad[name][where] = value
                self.assertRejected(bad)
        for bad in (
            self.table | {"target": np.zeros(4, bool)},
            self.table | {"ids": self.table["ids"].astype(np.int32)},
            self.table | {"cue": np.zeros((4, 1), np.int64)},
            self.table | {"prior": self.table["current"], "current": self.table["prior"]},
            prompts(width=193), slice_rows(self.table, slice(0, 0)), {},
        ):
            self.assertRejected(bad)

    def test_digest_binds_order_shape_values_and_reader_not_dictionary_order(self):
        reordered = dict(reversed(list(self.state.items())))
        self.assertEqual(fast.compact_digest(self.ids, self.rows, reordered), self.digest)
        changed = self.state | {"bias": self.state["bias"] + 1}
        for ids, rows, state in (
            (self.ids + 1, self.rows, self.state),
            (self.ids, self.rows.flip(0), self.state),
            (self.ids, self.rows, changed),
            (self.ids, self.rows, self.state | {"mix": self.state["bias"]}),
        ):
            with self.assertRaises(ValueError):
                fast.FastRule(ids, rows, state, expected_sha256=self.digest)
        for bad in (None, "", self.digest.upper(), "0" * 64):
            with self.assertRaises(ValueError):
                fast.FastRule(self.ids, self.rows, self.state, expected_sha256=bad)

    def test_bad_assets_fail_closed_before_a_new_identity_can_be_sealed(self):
        for bad in (
            self.ids.flip(0), self.ids * 0, self.ids[:0], self.ids - 1,
            self.ids + 248320, self.ids.int(), self.ids[:, None],
        ):
            with self.assertRaises(ValueError):
                fast.compact_digest(bad, self.rows, self.state)
        for bad in (
            self.rows[:0], self.rows[:, :4], self.rows.float(), self.rows * float("nan"),
            self.rows.clone().requires_grad_(True),
        ):
            with self.assertRaises(ValueError):
                fast.compact_digest(self.ids, bad, self.state)
        for bad in (self.state["bias"].half(), self.state["bias"] * float("inf")):
            with self.assertRaises(ValueError):
                fast.compact_digest(self.ids, self.rows, self.state | {"bias": bad})

    def test_input_mutations_and_device_rebinding_are_isolated(self):
        expected = self.policy(self.table)
        self.ids.zero_()
        self.rows.fill_(float("nan"))
        self.state["bias"].add_(20)
        self.assertTrue(torch.equal(self.policy(self.table), expected))
        clone = self.policy.to("cpu")
        self.assertEqual(clone.verify(), self.digest)
        self.assertNotEqual(clone._rows.data_ptr(), self.policy._rows.data_ptr())
        self.policy._reader.bias.add_(1)
        self.assertRejected(self.table)
        self.assertTrue(torch.equal(clone(self.table), expected))
        with self.assertRaises(ValueError):
            clone.to("meta")

    def test_reader_callbacks_training_and_modified_cache_rejected(self):
        with self.policy._reader.project.register_forward_hook(lambda *args: None):
            self.assertRejected(self.table)
        self.policy._reader.train()
        self.assertRejected(self.table)
        self.policy._reader.eval()
        self.policy._energy[0].add_(0.5)
        self.assertRejected(self.table)
        with self.assertRaises(ValueError):
            self.policy.verify()

    def test_verify_checks_cpu_alias_writes_that_bypass_tensor_versions(self):
        with self.assertRaises(ValueError):
            self.policy._lookup.setflags(write=True)
        self.policy._values.numpy()[0, 0] += 1
        with self.assertRaises(ValueError):
            self.policy.verify()


@unittest.skipUnless(os.environ.get("RUN_D33_CUDA") == "1", "Separate opt-in CUDA replay")
class CudaBindingTests(unittest.TestCase):
    def test_independent_cuda_binding_compares_only_to_cuda_eager(self):
        _, _, ids, rows, state = fixture()
        digest = fast.compact_digest(ids, rows, state)
        cpu = fast.FastRule(ids, rows, state, expected_sha256=digest)
        gpu = cpu.to("cuda")
        self.assertEqual(cpu.device.type, "cpu")
        self.assertEqual(gpu.device.type, "cuda")
        for table in (prompts(), prompts(((8, 7),))):
            self.assertTrue(torch.equal(gpu(table), gpu.eager(table)))
        self.assertEqual(gpu.verify(), cpu.verify())
