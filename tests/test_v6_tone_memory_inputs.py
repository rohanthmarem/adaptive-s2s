import json
import math
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import v6_tone_memory_data as data
from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest, save
from test_v6_scope_inputs import Template, Tokenizer
from test_v6_tone_memory_data import spoken


def bank(train=False, skip=()):
    split, fold, scripts = ("development", 1, data.TRAIN_SCRIPTS) if train else ("cremad", -1, data.HELD)
    actors = ("t1", "t2") if train else ("a1", "a2")
    rows = [
        spoken(a, fold, s, v, 2 + i)
        for i, (a, s, v) in enumerate(product(actors, scripts + data.PRIOR, data.VOICES))
        if (a, s, v) not in skip
    ]
    inv = data.inventory(rows, split)
    values = np.stack([np.full((5, 192), 1 + r.index, np.float32) for r in inv.probes + inv.prefixes])
    n = len(inv.probes)
    code = np.asarray([data.VOICES.index(r.voice) for r in inv.probes], np.int8)
    return inputs.Bank(inv, values[:n], values[n:], code)


class TestAnonymousText(unittest.TestCase):
    def test_exact_spans_and_only_approved_fields(self):
        for split, count in (("train", 320), ("p45", 42), ("novel", 168)):
            tokenizer = Tokenizer()
            table, proof = inputs.pack(split, tokenizer, Template())
            self.assertEqual(set(table), {"ids", "prior", "current"})
            self.assertEqual(table["ids"].shape, (count, 192))
            self.assertEqual(proof["rows"], count)
            self.assertEqual(proof["tokens"], (table["ids"] >= 0).sum())
            for i, prompt in enumerate(data.blind(split)):
                row = table["ids"][i]
                for role, turn in (("prior", 1), ("current", 3)):
                    selected = row[table[role][i]]
                    self.assertEqual(tokenizer.decode(selected.tolist(), False), prompt[turn][1])
                self.assertEqual(tokenizer.decode(row[row >= 0].tolist(), False), inputs.chat.render(prompt))

    def test_text_export_never_needs_an_audio_bank_or_labels(self):
        with (
            TemporaryDirectory() as d,
            patch.object(inputs, "WORK", Path(d)),
            patch.object(inputs, "signature", return_value={"study": "P49"}),
            patch.object(inputs, "_encoder", side_effect=lambda: (Tokenizer(), Template())),
            patch.object(inputs, "load_bank", side_effect=AssertionError),
            patch.object(data.Example, "permission", side_effect=AssertionError),
        ):
            proof = inputs.tables(True)
            self.assertEqual(inputs.tables(False), proof)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["novel.npz", "p45.npz", "train.npz"])
            with patch.object(inputs, "committed", return_value=proof):
                self.assertEqual(inputs.frozen(), proof)
                np.savez(Path(d) / "train.npz", target=np.zeros(2))
                with self.assertRaises(ValueError):
                    inputs.frozen()

    def test_reject_wrong_rendering_lossy_encoding_and_tampered_rows(self):
        with patch.object(Template, "render", return_value="wrong"):
            with self.assertRaises(ValueError):
                inputs.pack("p45", Tokenizer(), Template())
        with patch.object(Tokenizer, "decode", return_value="wrong"):
            with self.assertRaises(ValueError):
                inputs.pack("train", Tokenizer(), Template())
        table, _ = inputs.pack("p45", Tokenizer(), Template())
        for extra in ("target", "actor", "views", "cue", "text", "audio"):
            with self.assertRaises(ValueError):
                inputs.validate(table | {extra: np.zeros(42)}, 42)
        for key, position, value in (("ids", 4, -1), ("ids", 1, 248320), ("prior", 191, True)):
            changed = table[key].copy()
            changed[0, position] = value
            with self.assertRaises(ValueError):
                inputs.validate(table | {key: changed}, 42)
        with self.assertRaises(ValueError):
            inputs.validate(table | {"current": table["prior"]}, 42)


class TestLocalBinding(unittest.TestCase):
    def test_only_a_genuine_terminal_tick_is_valid(self):
        b = bank()
        x, valid = b.cutoff(b.ends - 1)
        self.assertFalse(valid.any() or x.any())
        for t in (b.ends, b.ends + 1279):
            x, valid = b.cutoff(t)
            self.assertTrue(valid.all())
            np.testing.assert_array_equal(x, b.views)
        for t in (b.ends + 1280, -b.ends, b.ends[:-1], b.ends.astype(np.float32)):
            with self.assertRaises(ValueError):
                b.cutoff(t)
        for bad in (b.views[:, None], b.views[:, :4], b.views.astype(np.float16), b.views * np.nan):
            with self.assertRaises(ValueError):
                replace(b, views=bad)
        off, valid = b.arm("off")
        self.assertFalse(off.any() or valid.any())
        np.testing.assert_array_equal(b.arm("absolute")[0], b.views)

    def test_no_twin_no_target_and_no_learned_held_statistics(self):
        b = bank()
        centered, valid = b.arm("relative")
        self.assertTrue(valid.all())
        foreign, _ = b.arm("foreign_relative")
        prefix, _ = b.arm("prior_only")
        for i, r in enumerate(b.inventory.probes):
            ids = [q.index + 1 for q in b.inventory.prefixes if q.actor == r.actor]
            self.assertEqual(len(ids), 4)
            self.assertNotIn(r.index + 1, ids)
            self.assertEqual(float(prefix[i, 0, 0]), np.mean(ids))
            self.assertEqual(float(centered[i, 0, 0]), r.index + 1 - np.mean(ids))
            self.assertFalse(np.array_equal(centered[i], foreign[i]))
        changed = replace(b, views=b.views * 3)
        np.testing.assert_array_equal(changed.arm("prior_only")[0], prefix)
        np.testing.assert_array_equal(changed.arm("relative")[0], b.views * 3 - prefix)
        leaked = replace(b.inventory, prefixes=(b.inventory.probes[0], *b.inventory.prefixes[1:]))
        with self.assertRaises(ValueError):
            replace(b, inventory=leaked)
        for name in ("constant", "neutral"):
            with self.assertRaises(ValueError):
                b.arm(name, training=b)
            training = bank(True)
            values, valid = b.arm(name, training=training)
            expected = [r.index + 1 for r in training.inventory.probes if name == "constant" or r.voice == "NEU"]
            self.assertTrue(valid.all())
            np.testing.assert_allclose(values, np.mean(expected))

    def test_matched_intervention_identities(self):
        b = bank()
        by_value = {r.index + 1: r for r in b.inventory.probes}
        for name, field in (("exchange", 2), ("other_actor", 0), ("other_words", 1)):
            x, valid = b.arm(name)
            self.assertTrue(valid.all())
            for i, r in enumerate(b.inventory.probes):
                donor = by_value[x[i, 0, 0]]
                self.assertEqual([j for j in range(3) if r.key[j] != donor.key[j]], [field])
        code = b.code.copy()
        code[0] = -1
        hard, valid = replace(b, code=code).arm("hard")
        self.assertFalse(valid[0] or hard[0].any())
        np.testing.assert_allclose((hard[1:] ** 2).mean((1, 2)), 1, atol=1e-6)
        np.testing.assert_array_equal(hard[1:, 0, 0] > 0, b.code[1:] == 1)
        with self.assertRaises(ValueError):
            b.arm("oracle")

    def test_training_randomization_only_changes_complete_licensed_pairs(self):
        b = bank(True)
        rows = data.panel("train")
        join = inputs.local_join(b, "train")
        self.assertEqual(join["slots"].shape, (2, 8, 20, 2, 2))
        self.assertEqual(len(join["text"]), 2560)
        self.assertEqual(int(join["target"].sum()), 1280)
        self.assertEqual(int(join["shuffled"].sum()), 1280)
        changes = {}
        for j, (text, audio) in enumerate(zip(join["text"], join["audio"], strict=True)):
            item, record = rows[text], b.inventory.probes[audio]
            self.assertEqual(item.script, record.script)
            self.assertEqual(join["target"][j], item.permission(record.voice))
            changed = join["target"][j] != join["shuffled"][j]
            if item.mode == "licensed":
                self.assertEqual(changed, changes.setdefault(record.key[:2], changed))
            else:
                self.assertFalse(changed)
        self.assertEqual(sum(changes.values()), 4)
        with self.assertRaises(ValueError):
            inputs.local_join(b, "p45")
        with self.assertRaises(ValueError):
            inputs.local_join(bank(), "train")

    def test_held_join_blind_with_complete_grid_and_words_intervention(self):
        b = bank()
        for split, blocks in (("p45", 1), ("novel", 4)):
            with patch.object(data.Example, "permission", side_effect=AssertionError):
                join = inputs.local_join(b, split)
            self.assertEqual(set(join), {"text", "audio", "words_swapped", "slots"})
            grid = join["slots"]
            self.assertEqual(grid.shape, (2, blocks, 21, 2, 2))
            self.assertEqual(grid.size, len(join["text"]))
            self.assertEqual(grid.min(), 0)
            np.testing.assert_array_equal(join["text"][grid], join["words_swapped"][grid[:, :, :, ::-1]])
            examples = data.panel(split)
            for (actor, block, history, side, voice), n in np.ndenumerate(grid):
                row = examples[join["text"][n]]
                r = b.inventory.probes[join["audio"][n]]
                self.assertEqual((row.block, row.history, row.side), (block, history, side))
                self.assertEqual(r.key, (b.inventory.actors[actor], data.HELD[side], data.VOICES[voice]))

    def test_sparse_missing_pair_keeps_denominator_and_mask(self):
        b = bank(skip={("a1", "IOM", "NEU"), ("a2", "ITS", "SAD")})
        summary = b.coverage()
        self.assertEqual((summary["probes"], summary["expected_probes"]), (6, 8))
        self.assertEqual((summary["missing_probe_clips"], summary["unpaired_probe_clips"]), (1, 1))
        self.assertEqual(summary["complete_prefix_actors"], 1)
        join = inputs.local_join(b, "p45")
        self.assertEqual(np.sum(join["slots"] == -1), 42)
        self.assertTrue((join["slots"][0, :, :, 0, :] == -1).all())
        self.assertTrue(b.arm("absolute")[1].all())
        rel, valid = b.arm("relative")
        self.assertEqual(valid.sum(), 2)
        self.assertFalse(rel[~valid].any())
        self.assertFalse(b.arm("foreign_relative")[1].any())
        self.assertEqual(b.arm("other_actor")[1].sum(), 4)
        self.assertEqual(b.arm("other_words")[1].sum(), 4)


class TestPooledRecovery(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pool = self.root / "wf/pool"
        self.enterContext(patch.object(inputs, "ROOT", self.root))
        self.enterContext(patch.object(inputs, "POOL", self.pool))
        self.rows = [
            dict(spoken("actor", -1, "TAI", "NEU"), id=f"other_{i}") for i in range(63)
        ] + [
            spoken("actor", -1, s, v, i + 1)
            for i, (s, v) in enumerate(product(data.HELD + data.PRIOR, data.VOICES))
        ]
        self.inv = data.inventory(self.rows, "cremad")
        n = len(self.rows)
        self.anchors = self.root / "listener_reference/cremad/guided_medium232.npz"
        self.wide = self.root / "innovation/listener/cremad/wide_delta.npz"
        anchor = self.matrix(0, n, 640)
        extra = self.matrix(1, n, 640)
        joined = np.stack((anchor.reshape(n, 2, 320), extra.reshape(n, 2, 320)), axis=2)
        save(self.anchors, {}, {"values": anchor})
        save(self.wide, {}, {"values": joined.reshape(n, 1280)})
        original = {"domain": "cremad", "anchored": digest(self.anchors), "second": {"wide_delta": digest(self.wide)}}
        meta = {"split": "cremad", "branch": "wf", "reference": original}
        wf = {"inputs": meta, "rows": n, "parts": {}}
        self.source = {"rows": n, "original": {"inputs": original}, "parts": {"wf": wf}}
        for offset in (0, 64):
            rows = self.rows[offset:offset + 64]
            marker = meta | {
                "group": 0, "offset": offset,
                "rows": inputs._identity([r["id"] for r in rows]), "ticks": [r["n_ticks"] for r in rows],
            }
            path = self.pool / "cremad/wf" / f"{offset:05d}.npz"
            save(path, marker, {
                name: self.matrix(k, n, 2048)[offset:offset + 64]
                for k, name in enumerate(("wf4", "wf8", "wf16", "wf12"), start=2)
            })
            wf["parts"][path.name] = digest(path)
        self.bases = []
        for w in inputs.WIDTHS:
            axes = np.zeros((w, 192))
            axes[:192] = np.eye(192)
            self.bases.append({
                "mean": np.ones(w), "std": np.full(w, 2.0), "center": np.full(w, 0.5),
                "variance": np.full(192, 4.0), "axes": axes,
            })

    @staticmethod
    def matrix(k, n, width):
        x = np.arange(n, dtype=np.float32)[:, None] / 100
        return np.broadcast_to(x + k, (n, width)).copy()

    def test_constant_memory_block_recovery_matches_analytic_projection(self):
        x = inputs._recover(self.rows, self.inv, self.source, self.bases)
        self.assertEqual(x.shape, (8, 5, 192))
        for i, r in enumerate(self.inv.probes + self.inv.prefixes):
            for k in range(5):
                expected = ((r.index / 100 + k - 1) / 2 - 0.5) / 2
                np.testing.assert_allclose(x[i, k], expected, atol=1e-7)
        with inputs._anchor(self.anchors, digest(self.anchors), len(self.rows), 640) as read:
            with self.assertRaises(ValueError):
                read(0, 65)
            with self.assertRaises(ValueError):
                read(70, 2)

    def test_identity_clock_source_and_sidecar_are_authenticated(self):
        path = self.pool / "cremad/wf/00064.json"
        original = json.loads(path.read_bytes())
        for key, value in (("offset", 63), ("ticks", [1] * 7), ("rows", "stale"), ("group", 1)):
            path.write_text(json.dumps(original | {"inputs": original["inputs"] | {key: value}}))
            with self.assertRaises(ValueError):
                inputs._recover(self.rows, self.inv, self.source, self.bases)
        path.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            inputs._recover(self.rows[::-1], self.inv, self.source, self.bases)
        self.wide.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            inputs._recover(self.rows, self.inv, self.source, self.bases)

    def test_companion_positions_and_basis_validation(self):
        with np.load(self.wide, allow_pickle=False) as z:
            y = z["values"]
        save(self.wide, {}, {"values": y[:, ::-1].copy()})
        self.source["original"]["inputs"]["second"]["wide_delta"] = digest(self.wide)
        with self.assertRaises(ValueError):
            inputs._recover(self.rows, self.inv, self.source, self.bases)
        path = self.root / "basis.npz"
        save(path, {}, self.bases[0])
        fitted = inputs._basis(path, digest(path), 640)
        x = inputs._project(fitted, np.full((1, 640), 100, np.float32))
        np.testing.assert_array_equal(x, np.full((1, 192), 2.75, np.float32))
        save(path, {}, fitted | {"variance": np.zeros(192)})
        with self.assertRaises(ValueError):
            inputs._basis(path, digest(path), 640)


class TestHardControl(unittest.TestCase):
    def test_held_empty_history_parity_respects_recording_order_and_all_seeds(self):
        b = bank()
        with TemporaryDirectory() as d, patch.object(inputs, "POOL", Path(d)):
            cases = []
            scores = np.zeros((3, 4, 4, 16, 8), np.float32)
            outputs = []
            for seed, temperature in enumerate((0.5, 1.0, 2.0)):
                path = Path(d) / f"heads/gated.0.{seed}.npz"
                save(path, {}, {"inverse_temperature": np.array(temperature)})
                cases.append({"file": digest(path), "seed": seed, "inverse_temperature": temperature})
                logits = np.zeros((len(b.views), 8), np.float32)
                for i, r in enumerate(b.inventory.probes):
                    logits[i, 4 + int(b.code[i])] = 1 + r.index + seed
                    scores[seed, 2, :, r.index] = logits[i] * temperature
                outputs.append(logits)
            fit = {"models": {"gated": {"cases": [cases]}}}

            def recover():
                path = Path(d) / "prediction/gated.cremad.npz"
                save(path, {}, {"logits": scores})
                packet = {"sha": digest(path), "shape": list(scores.shape)}
                with patch.object(inputs, "_empty_logits", side_effect=outputs):
                    return inputs._hard(b.views, b.inventory, fit, {"arrays": {"gated": {"cremad": packet}}})

            np.testing.assert_array_equal(recover(), b.code)
            index = b.inventory.probes[0].index
            scores[1, 2, 3, index, 7] += 1
            with self.assertRaises(ValueError):
                recover()
            scores[1, 2, :, index, 7] = 1
            with self.assertRaises(ValueError):
                recover()

    def test_empty_history_uses_current_in_both_halves_before_fusion(self):
        weights = {}

        def layer(name, dims):
            weights[name + ".weight"] = np.zeros(dims, np.float32)
            weights[name + ".bias"] = np.zeros(dims[0], np.float32)
            return weights[name + ".weight"]

        for k in range(5):
            w = layer(f"paths.{k}.0", (2, 384))
            w[:, 0] = [1, -1]
            w[:, 192] = [1, -1]
            layer(f"paths.{k}.1", (2,))[:] = 1
            layer(f"heads.{k}", (8, 2))[4] = [1, -1]
        layer("fusion.0.0", (2, 10))[:, :2] = [[1, -1], [-1, 1]]
        layer("fusion.0.1", (2,))[:] = 1
        layer("fusion.1", (8, 2))[5] = [1, -1]
        x = np.zeros((2, 5, 192), np.float32)
        x[0, :, 0], x[1, :, 0] = 0.001, -0.001
        scores = inputs._empty_logits(weights, x)
        u = 0.002 / math.sqrt(0.002 ** 2 + 1e-5)
        v = u / math.sqrt(u ** 2 + 1e-5)
        np.testing.assert_allclose(scores[:, 4], [u, -u], atol=2e-7)
        np.testing.assert_allclose(scores[:, 5], [v, -v], atol=2e-7)

    def test_hard_decision_uses_seed_average_and_retains_abstentions(self):
        z = np.zeros((3, 5, 8), np.float32)
        z[:, :, 5] = [-1, -1e-7, 0, 1e-7, 1]
        z[:, 0, 5] = [1, 1, -10]
        np.testing.assert_array_equal(inputs._codes(z), [0, -1, -1, -1, 1])
        z[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            inputs._codes(z)
