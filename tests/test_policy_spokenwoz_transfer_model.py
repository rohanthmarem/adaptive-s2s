import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import policy_spokenwoz as p87

with patch.dict(os.environ, p87.ENV):
    import numpy as np
    import torch

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link as guard
from scripts import policy_spokenwoz_link_audit as legacy
from scripts import policy_spokenwoz_link_model as p91
from scripts import policy_spokenwoz_link_steps as steps
from scripts import policy_spokenwoz_transfer as run
from scripts import policy_spokenwoz_transfer_capture as capture
from scripts import policy_spokenwoz_transfer_data as study
from scripts import policy_spokenwoz_transfer_model as model

if __package__:
    from .test_policy_spokenwoz_transfer import DEV, FIT, FIXED, dialogue
else:
    from test_policy_spokenwoz_transfer import DEV, FIT, FIXED, dialogue


def inputs():
    a, b = ("Location?", "Go west"), ("Dinner?", "Thai")
    memory = ((None, "Help me"), a, b)
    cells = (
        legacy.Cell(memory[:1], "Which direction?"), legacy.Cell(memory[:2], "Which direction?"),
        legacy.Cell(memory[:2], "What kind of food?"), legacy.Cell(memory, "Which direction?"),
        legacy.Cell(memory, "What kind of food?"),
    )
    rng = np.random.default_rng(93)
    vectors = {s: rng.normal(size=(len(data.words(s)), 384)).astype("<f2")
               for s in sorted(set().union(*(c.texts() for c in cells)))}
    return cells, vectors


class RoutingTests(unittest.TestCase):
    def test_calibration_optimizes_balanced_source_accuracy_with_ties_abstaining(self):
        scores = [(0.9, 0.3), (0.4,), (0.7, 0.8), (0.6,), (0.9, 0.9)]
        truth = [1, 0, 2, 0, 0]
        self.assertEqual(model.calibrate(scores, truth), 0.6)
        self.assertEqual([model.choose(v, 0.6) for v in scores], truth)
        self.assertEqual(model.choose((), 0.6), 0)
        self.assertEqual(model.choose((0.6,), 0.6), 0)
        self.assertEqual(model.calibrate([(0.5,), (0.5,)], [1, 0]), 0.5)
        with self.assertRaises(ValueError):
            model.calibrate([(0.5,)], [1])
        with self.assertRaises(ValueError):
            model.choose((float("nan"),), 0.5)

    def test_calibration_unique_cutoffs_match_exhaustive_search(self):
        rng = np.random.default_rng(932)
        for _ in range(10):
            matrix = rng.integers(-5, 6, (80, 2)).tolist()
            labels = rng.integers(0, 3, 80).tolist()
            pos = sum(t > 0 for t in labels)
            def objective(cut):
                results = [model.choose(r, cut) for r in matrix]
                return sum((pos if not t else len(labels) - pos) * (v == t)
                           for t, v in zip(labels, results, strict=True)), cut
            optimal = max(objective(c) for c in range(-6, 6))
            self.assertEqual(objective(model.calibrate(matrix, labels))[0], optimal[0])

    def test_no_source_order_and_keyless_route_cannot_see_key_or_unkeyed_context(self):
        cells, vectors = inputs()
        net, _ = model.initialize()
        first = cells[3]
        blank, a, b = first.memory
        swapped = legacy.Cell((blank, b, a), first.query)
        hidden = legacy.Cell(((None, "Unknown"), ("Never seen", a[1]), ("Private", b[1])), first.query)
        space = model.Space(vectors, {})
        with torch.no_grad():
            rows = net(*model.batch([first, swapped], space))
            torch.testing.assert_close(rows[0], rows[1].flip(0))
            outputs = net(*model.batch([first, hidden], space, "no_keys"))
            torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
            wrong = model.batch([first], space, "wrong_links")
            right = model.batch([first], space)
            torch.testing.assert_close(wrong[1], right[1].flip(1))
            torch.testing.assert_close(wrong[2], right[2])

    def test_lexical_and_embedding_controls_and_unasked_negative(self):
        cells, vectors = inputs()
        counts = model.frequencies(["Location?", "Dinner?", "Location?"])
        self.assertEqual(counts["n"], 2)
        space = model.Space(vectors, counts)
        exact = legacy.Cell(cells[-1].memory, "Dinner?")
        results = model.similarities(exact, space)
        for name in ("cosine", "idf_cosine", "idf_jaccard"):
            self.assertAlmostEqual(results[name][1], 1.0, places=5)
            self.assertLess(results[name][0], 1.0)
        self.assertEqual(model.exact(exact), 2)
        self.assertEqual(model.exact(cells[-1]), 0)
        self.assertTrue(all(not values for values in model.similarities(cells[0], space).values()))

    def test_frozen_extraction_gets_one_key_and_one_reply_and_no_donor_or_context(self):
        cells, vectors = inputs()
        pairs = capture.pairs(cells)
        self.assertEqual(set(pairs), {("Location?", "Go west"), ("Dinner?", "Thai")})
        net, _ = p91.initialize()
        with patch.object(p91, "batch", wraps=p91.batch) as seen:
            native, _ = capture.single_source(net, pairs, vectors)
        self.assertEqual(set(native), set(pairs))
        for invocation in seen.call_args_list:
            batch, _, keys = invocation.args
            for cell, key in zip(batch, keys, strict=True):
                self.assertEqual(len(cell.memory), 1)
                self.assertEqual(key, (cell.query,))
                self.assertEqual(cell.memory[0][0], None)
                self.assertIn((cell.query, cell.memory[0][1]), pairs)
        other = legacy.Cell(((None, "Foreign"), ("Dinner?", "Thai")), "Another question?")
        changed, _ = capture.single_source(net, capture.pairs([other]), vectors)
        self.assertEqual(changed["Dinner?", "Thai"], native["Dinner?", "Thai"])

    def test_exact_optimizer_resume_and_derangement(self):
        cells, vectors = inputs()
        space = model.Space(vectors, {})
        net, opt = model.initialize()
        model.update(net, opt, cells[1:], [1, 0, 1, 2], space, "linked")
        blob = p91.checkpoint(net, opt, 1)
        restore, optimizer = model.restore(blob, 1)
        for candidate, state in ((net, opt), (restore, optimizer)):
            model.update(candidate, state, cells[1:], [1, 0, 1, 2], space, "linked")
        self.assertEqual(p91.checkpoint(net, opt, 2), p91.checkpoint(restore, optimizer, 2))
        with self.assertRaises(ValueError):
            model.restore(blob[:-1], 1)
        permutation = model.derangement(37)
        self.assertCountEqual(permutation, range(37))
        self.assertFalse(any(i == k for i, k in enumerate(permutation)))
        self.assertEqual(permutation, model.derangement(37))

    def test_prefix_cut_and_wrong_source_binding_are_rejected(self):
        cells, _ = inputs()
        c = cells[-1]
        sources = dict.fromkeys(study.SELECTORS, 1)
        direct = dict.fromkeys(study.DIRECT, ())
        decision = capture.record(c, sources, ((1,), (0,)), direct, "a" * 64)
        route, paths, units = capture.readout(c, decision)
        self.assertEqual(route["linked"], 1)
        self.assertEqual(paths["linked"], (3,))
        self.assertEqual(units, ((1,), (0,)))
        with self.assertRaises(ValueError):
            capture.readout(cells[1], decision)
        changed = decision | {"paths": {**decision["paths"], "linked": [4]}}
        with self.assertRaises(ValueError):
            capture.readout(c, changed)
        changed = decision | {"routes": {**decision["routes"], "linked": 2}}
        with self.assertRaises(ValueError):
            capture.readout(c, changed)


class TinyEncoder:
    def __init__(self, env):
        self.env = env

    def vector(self, text):
        rng = np.random.default_rng(int(data.digest(text.encode())[:8], 16))
        return "ok", rng.normal(size=(len(data.words(text)), 384)).astype("<f2")

    def admit(self, cell):
        return "ok"


def frozen_flat(prompt):
    paths = dict.fromkeys(data.HEADS, [])
    paths["forced_choice"] = [0]
    return {"status": "ok", "paths": paths, "trace": "a" * 64, "blind": "b" * 64, "overlap": [False] * 3}


class TransferChainTests(unittest.TestCase):
    def test_resume_every_stage_grade_only_after_verified_dual_forecast_and_exact_replay(self):
        sizes = {"fit": 2, "calibration": 1, "dev": 1, "fixed": 1}
        lineage = study.SPEC["lineage"]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(lineage["sizes"], sizes, clear=True),
            patch.dict(lineage["recipient_sets"], dict.fromkeys(study.EVAL, 1), clear=True),
            patch.object(study, "WORK", Path(temp).resolve() / "current"),
            patch.object(legacy, "WORK", Path(temp).resolve() / "prior"),
            patch.object(steps, "WORK", Path(temp).resolve() / "prior"),
            patch.object(steps, "Backend", TinyEncoder),
            patch.object(steps, "environment", return_value=None),
            patch.object(legacy, "development", return_value={"val"}),
            patch.object(p87.reader, "Pinned", return_value=frozen_flat),
            patch.object(steps, "restore_models", return_value={k: p91.initialize()[0] for k in p91.ARMS}),
        ):
            names = study.partition(["alpha", "beta", "gamma", "delta", "epsilon"])
            alternate = ("Could you specify a district?", "How should I narrow the menu?")
            templates = iter((FIT, alternate))
            train = []
            for name, role in names.items():
                query = next(templates) if role == "fit" else {"dev": DEV, "fixed": FIXED, "calibration": ("Area?", "Food?")}[role]
                train.append((name, dialogue(query, "West")))
            held = [("test", dialogue(first="South"))]
            dev = [("val", dialogue(first="East"))]
            report, packet, _ = legacy.enumerate_cells(row for _, row in train)
            frame = {"train": report, "held": legacy.enumerate_cells([held[0][1]])[0], "packets": {}}
            raw = b"".join(c.encoded() for c in packet)
            p87.publish(legacy.packet_path("train"), raw)
            frame["packets"]["train"] = {"rows": len(packet), "sha256": data.digest(raw), "bytes": len(raw)}
            plan = steps.Layout(packet)
            prefix = "e" * 64
            series = steps.Series(steps.WORK / "chunks" / "embed-train", prefix, lambda: None)
            for i in range(plan.count):
                series.append(*plan.compute(i, TinyEncoder({}), lambda: None))
            previous = {
                "audit": {"result": frame},
                "embed-train": {"binding": prefix, "result": {"embeddings": series.digest, "chunks": len(series)}},
            }
            env = {"python": sys.version, "numpy": np.__version__}
            records = {}

            def invoke(stage, limit=None):
                budget = guard.Budget(300, sample=lambda: (1, 0, 0))
                prior = guard.Context("fit", "x", previous, env, budget, None)
                ctx = run.Context(stage, study.key(stage), records, env, budget, limit, prior, {})
                result = run.process(ctx)
                if not result.get("paused"):
                    records[stage] = {"binding": ctx.binding, "result": result}
                return result

            with (
                patch.object(legacy, "train_stream", side_effect=lambda check: iter(train + dev)),
                patch.object(legacy, "held_stream", side_effect=lambda check: iter(held)) as fixed,
            ):
                invoke("bank")
                self.assertTrue(invoke("fit", 1)["paused"])
                invoke("fit")
                fixed.assert_not_called()
                lock = invoke("freeze")
                self.assertEqual(lock["rows"], 14)
                self.assertTrue(invoke("embed", 1)["paused"])
                invoke("embed")
                invoke("predict")
                self.assertTrue(invoke("verify", 1)["paused"])
                with self.assertRaises((KeyError, ValueError)):
                    invoke("score")
                self.assertEqual(fixed.call_count, 1)
                proof = invoke("verify")
                self.assertTrue(proof["verified"])
                self.assertEqual(fixed.call_count, 1)
                report = invoke("score")
                self.assertEqual(set(report), {"dev", "fixed"})
                self.assertEqual(report["dev"]["quartet"]["all_state"]["n"], 1)
                self.assertEqual(report["fixed"]["quartet"]["all_state"]["n"], 1)
                self.assertEqual(data.canonical(report), data.canonical(invoke("replay")))
