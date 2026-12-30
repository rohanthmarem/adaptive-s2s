import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkling_duplex import reasoning_audition as runtime
from inkling_duplex.reasoning_gain import prepare
from scripts import reasoning_audition_apple as native
from scripts import reasoning_audition_data as data
from scripts import reasoning_audition_design as design
from scripts import reasoning_audition_fit as fit
from scripts import reasoning_audition_predict as predict
from scripts.reasoning_gain_store import digest, encode, sha


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.language = design.registration()["language"]
        self.frame = 'Read "{line}" for the {goal} sound over {foil}. A retake earns {value}, replacing {other}.'

    def test_registration_train_grid(self):
        prompts, goals, table = design.training(self.language)
        self.assertEqual(len(set(prompts)), 64)
        self.assertEqual(table.shape, (4, 16))
        np.testing.assert_array_equal(np.sort(table.ravel()), np.arange(64))
        for line, indices in enumerate(table):
            self.assertTrue(all(design.WORDS[design.TRAIN_LINES[line]] in prompts[i] for i in indices))
            self.assertEqual(goals[indices].tolist(), [[g, c] for g in range(4) for c in range(2)] * 2)
        self.assertTrue(set(design.TRAIN_LINES).isdisjoint(design.HELD_LINES))
        self.assertNotIn("IEO", design.TRAIN_LINES + design.HELD_LINES)

    def test_owner_frame_is_distinct_complete_and_bound(self):
        valid = encode({"frame": self.frame})
        self.assertEqual(design.owner_frame(valid, sha(valid), self.language), self.frame)
        with self.assertRaises(ValueError):
            design.owner_frame(valid, "0" * 64, self.language)
        for frame in (
            *self.language["frames"], self.frame + "{goal}", self.frame.replace("{other}", "{value}"),
            self.frame.replace("{line}", "{line.__class__}"), self.frame.replace("{goal}", "{goal!r}"),
            self.frame.replace("{goal}", "{goal:10}"), self.frame + " <|im_start|>", self.frame + "\nX",
        ):
            raw = encode({"frame": frame})
            with self.assertRaises(ValueError):
                design.owner_frame(raw, sha(raw), self.language)
        duplicate = b'{"frame":"one","frame":' + encode(self.frame) + b"}"
        with self.assertRaises(ValueError):
            design.owner_frame(duplicate, sha(duplicate), self.language)

    def test_unprivileged_queries_keep_every_pair_and_both_orders(self):
        pairs = np.array([[0, 1], [2, -1], [7, 8], [9, 10]], np.int32)
        lines = np.arange(4)
        queries, key = design.held_design(self.language, self.frame, pairs, lines)
        self.assertEqual(set(queries), {"texts", "rows"})
        self.assertEqual(queries["rows"].shape, (64, 3))
        self.assertEqual(len(set(queries["texts"])), 32)
        self.assertEqual((queries["rows"] == -1).sum(), 16)
        key["inverse"][[0, 1]] = key["inverse"][[1, 0]]
        with self.assertRaises(ValueError):
            design.verify_design(queries, key, pairs, lines)

    def test_quotas_and_missing_no_refill(self):
        train = list(design.crema_grid(range(59), design.TRAIN_LINES))
        self.assertEqual(len(train), 3540)
        crema = list(design.crema_grid(range(18), design.HELD_LINES[:2]))
        rav = list(design.rav_grid(data.RAV))
        self.assertEqual(len(crema), 540)
        self.assertEqual(len(rav), 150)
        self.assertEqual(len(set(n for row in rav for n in row[2:])), 300)
        for actor, line, first, second in rav:
            self.assertEqual(first.replace("-01-" + actor[-2:] + ".wav", "-02-" + actor[-2:] + ".wav"), second)
            self.assertIn(line, ("R0", "R1"))
        names = sorted(set(n for row in crema + rav for n in row[2:]))
        available = {k: i for i, k in enumerate(names) if k != crema[0][2]}
        held = design.inventory(crema + rav, available, False)
        self.assertEqual(held["pairs"].shape, (690, 2))
        self.assertEqual((held["pairs"].min(1) < 0).sum(), 5)
        self.assertEqual(held["pairs"].shape[0] * 16, 11040)

    def test_assignment_eliminates_fixed_points_inside_actor_line(self):
        rows = list(design.crema_grid(("s1", "s2"), design.TRAIN_LINES))
        ids = sorted({n for row in rows for n in row[2:]})
        mapping = {n: i for i, n in enumerate(ids[1:])}
        train = design.inventory(rows, mapping, True)
        self.assertEqual(len(train["pairs"]), len(rows) - 5)
        for i, j in enumerate(train["shuffle"]):
            self.assertNotEqual(i, j)
            self.assertEqual(train["names"][i].split("_")[:2], train["names"][j].split("_")[:2])

    def test_masked_vote_projection(self):
        def record(actor, code, fold):
            key = f"{actor}_{code}_NEU_XX"
            return {
                "id": "cremad_" + key, "speaker": "cremad_" + actor, "fold": fold, "corpus": "cremad",
                "text": design.WORDS.get(code, "Ignored") + ".", "n_ticks": 20, "sentence_code": code,
                "path": "data/delivery/audio/" + key + ".wav", "soft_target": "forbidden",
                "label": "not_for_the_observer",
            }
        primary = record("1001", "TAI", 1)
        primary["soft_target"] = [0.25, 0.25, 0, 0, 0, 0.5, 0, 0]
        full = [primary, record("1002", "IOM", -1), record("1003", "IEO", 2), record("1004", "IWL", 4)]
        with patch.object(data, "train_audience", wraps=data.train_audience) as calls:
            records, owners, votes = data.projection(json.dumps(full).encode())
        self.assertEqual(len(records), len(owners))
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(set(votes), {primary["id"]})
        self.assertTrue(all(set(row) == set(data.FIELDS) for row in records))
        with self.assertRaises(ValueError):
            data.train_audience(records[1], encode(full[1]))
        for extra in (full[0], record("1001", "ITH", -1), full[0] | {"n_ticks": 0}):
            with self.assertRaises(ValueError):
                data.projection(encode(full + [extra]))


class TokenTests(unittest.TestCase):
    def test_actions_reject_content_tokens_and_ties(self):
        ids = (1, 2, 3)
        result = runtime.commands(np.array([1, 2, 3, 0, 248044, 248319, -1]), ids)
        self.assertEqual(result.tolist(), [0, 1, 2, -1, -1, -1, -1])
        for bad in ((1, 1, 3), (1, 2, 248044), (1, 2, False)):
            with self.assertRaises(ValueError):
                runtime.action_ids(bad)
        for bad in ([], [1] * 225, [248044], [248071], [248076], [248070], [runtime.VOCAB], [True]):
            with self.assertRaises(ValueError):
                runtime.prompt(bad)

    def test_render_verifies_suffix_and_all_ids(self):
        class Vocab:
            unstable = False

            @staticmethod
            def apply_chat_template(messages, **kwargs):
                return "::".join(message["content"] for message in messages) + "\n"

            def encode(self, text, **kwargs):
                return list(map(ord, text + ("x" if self.unstable and text.endswith("\nB") else "")))

        def fake(tokenizer, *, system_prompt, history, user_text, num_audio_tokens):
            self.assertFalse(history or num_audio_tokens)
            return tokenizer.encode(system_prompt + "::" + user_text + "\n")

        vocab = Vocab()
        module = SimpleNamespace(render_audio_prompt=fake)
        with patch.dict(sys.modules, {"inkling_duplex.qwen_audio_runtime": module}):
            ids, _ = native.render(vocab, "sys" * 10, ["one", "two"])
            self.assertEqual(ids, [65, 66, 67])
            vocab.unstable = True
            with self.assertRaises(ValueError):
                native.render(vocab, "sys" * 10, ["one"])

    def test_competition_train_tie_break(self):
        peaks = np.zeros(runtime.VOCAB, np.float32)
        peaks[100] = 1
        peaks[1] = 10
        selection = native.competition(peaks, (1, 3, 5))
        self.assertEqual(selection.tolist()[:9], [1, 3, 5, 100, 0, 2, 4, 6, 7])
        self.assertEqual(len(set(selection)), 67)
        self.assertTrue(np.isfinite(peaks).all())

    def test_unmasked_native_projection_and_tail(self):
        class Backend:
            def __getattr__(self, name):
                return getattr(np, name)

            def eval(self, *args):
                return None

        class Native(native.Native):
            def __init__(self):
                self.mx = Backend()
                self.seen = []

            def _raw(self, states):
                self.seen.append(states.copy())
                result = np.zeros((len(states), runtime.VOCAB), np.float16)
                result[:, 248315] = 20
                result[0, 1] = 20
                result[1, 2] = 21
                return result

        session = Native()
        states = np.zeros((17, runtime.WIDTH), np.float16)
        states[:, 0] = np.arange(17)
        raw, unique = session.greedy(states)
        self.assertEqual(len(raw), 17)
        self.assertFalse(unique[0] or unique[16])
        self.assertEqual(raw[1:3].tolist(), [2, 248315])
        self.assertTrue(np.all(session.seen[-1][:, 0] == 16))
        self.assertEqual([len(batch) for batch in session.seen], [16, 16])


class FitTests(unittest.TestCase):
    def test_compressed_gradient_matches_dense_direction(self):
        rng = np.random.default_rng(19)
        W = {"V": rng.normal(size=(5, 3)), "W": rng.normal(size=(4, 3)), "U": rng.normal(size=(3, 5))}
        context = rng.normal(size=(7, 5))
        acoustic = rng.normal(size=(7, 4))
        h = rng.normal(size=(7, 5))
        classifier = rng.normal(size=(9, 5))
        targets = np.eye(3)[np.arange(7) % 3]
        value, grads = fit.loss_gradient(W, context, acoustic, h @ classifier.T, classifier, targets)

        def dense(weights):
            logits = (h + ((context @ weights["V"]) * (acoustic @ weights["W"])) @ weights["U"]) @ classifier.T
            return (np.logaddexp.reduce(logits, axis=1) - (targets * logits[:, :3]).sum(1)).mean()

        self.assertAlmostEqual(value, dense(W), places=10)
        for k, weights in W.items():
            direction = rng.normal(size=weights.shape)
            forward = dense(W | {k: weights + 1e-6 * direction})
            backward = dense(W | {k: weights - 1e-6 * direction})
            self.assertAlmostEqual((forward - backward) / 2e-6, (direction * grads[k]).sum(), places=6)

    def test_fixed_cycles_and_both_orders(self):
        schedule = fit.schedule(11)
        self.assertEqual(schedule.shape, (512, 128))
        self.assertEqual(np.sort(schedule.ravel()[:11]).tolist(), list(range(11)))
        np.testing.assert_array_equal(schedule, fit.schedule(11))
        training = {"pairs": np.array([[4, 0], [2, 3]]), "line": np.array([1, 0])}
        text = {"table": np.array([[1, 3], [0, 2]])}
        choices, prompts = fit.ordered_batch(np.array([0, 2, 1, 3]), training, text)
        self.assertEqual(choices[::2].tolist(), [[4, 0], [2, 3], [4, 0], [2, 3]])
        np.testing.assert_array_equal(choices[::2], choices[1::2, ::-1])
        self.assertEqual(prompts.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_matched_weights_seed_zero_padding_and_update(self):
        init, second = fit.initialize(), fit.initialize()
        self.assertEqual(sum(v.size for v in init.values()), 33552)
        self.assertEqual(digest(init), digest(second))
        self.assertTrue(all(not np.shares_memory(v, second[k]) for k, v in init.items()))
        text = np.ones((2, 1024), np.float32)
        h = np.ones_like(text).astype(np.float16)
        x = np.eye(4)
        packed = runtime.block(x, runtime.moments(x))
        self.assertTrue(np.all(packed[:, 4:] == 0))
        acoustic = runtime.pairs(packed[:2], packed[2:])
        np.testing.assert_array_equal(runtime.intervene(h, text, acoustic, init), h)
        blank = lambda: {k: np.zeros_like(v) for k, v in init.items()}
        fit.update(init, blank(), blank(), {k: np.ones_like(v) for k, v in init.items()}, 1)
        self.assertNotEqual(digest(init), digest(second))
        self.assertEqual(digest(second), digest(fit.initialize()))

    def test_payoff_targets_are_not_hard_labels(self):
        votes = np.array([[0, 0.1, 0.05, 0], [0, 0.5, 0.05, 0]])
        order = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
        targets = fit.targets(votes, order, np.array([[1, 0], [1, 0], [1, 1], [1, 1]]))
        self.assertEqual(targets.argmax(1).tolist(), [1, 0, 2, 2])
        self.assertTrue((targets > 0).all())
        np.testing.assert_allclose(targets.sum(1), 1, atol=2e-7)
        with self.assertRaises(ValueError):
            fit.targets(votes, np.array([[-1, 0]]), np.array([[1, 0]]))

    def test_tiny_train_round_trip_all_arms(self):
        rng = np.random.default_rng(417)
        rows = list(design.crema_grid(("a", "b"), design.TRAIN_LINES))
        labels = sorted({name for row in rows for name in row[2:]})
        cohort = design.inventory(rows, {k: i for i, k in enumerate(labels)}, True)
        n = len(labels)
        x = rng.standard_normal((n, 960)).astype(np.float32)
        y = rng.standard_normal((n, 8)).astype(np.float32)
        clock = rng.integers(1, 65, size=n)
        state, _, _ = fit.factors(x, y, clock)
        codes = rng.standard_normal((4, 16))
        gain = state | {"gain": np.eye(16), "projector": np.eye(16), "radius": 0.5, "codes": codes}
        data_ = {
            "x": x, "y": y, "ticks": clock, "gain": gain, "prosody": rng.standard_normal((n, 20)),
            "votes": rng.dirichlet(np.ones(6), n)[:, :4],
            **{k: cohort[k] for k in ("pairs", "line", "shuffle")},
        }
        prompts, instructions, table = design.training(design.registration()["language"])
        text = {
            "h": rng.standard_normal((64, 1024)).astype(np.float16), "tokens": [1, 2, 3],
            "readout": (rng.standard_normal((67, 1024)) / 32).astype(np.float32),
            "table": table, "instructions": instructions, "gains": codes, "request_hashes": list(map(digest, prompts)),
        }
        with patch.multiple(fit, STEPS=2, BATCH=4):
            bridge, report = fit.fit(data_, text, lambda: None)
            without, summary = fit.fit(data_ | {"gain": None}, text, lambda: None)
        self.assertEqual(set(bridge["weights"]), set(fit.ARMS))
        self.assertEqual(set(without["weights"]), set(fit.ARMS) - {"gain"})
        self.assertFalse(summary["gain_available"])
        self.assertEqual(len({info["order"] for info in report["arms"].values()}), 1)
        self.assertEqual(len({info["initial"] for info in report["arms"].values()}), 1)
        self.assertEqual(report["decisions_per_arm"], 16)
        self.assertNotEqual(digest(bridge["weights"]["full"]), digest(bridge["weights"]["shuffled"]))
        self.assertNotIn("readout", bridge)
        self.assertNotIn("instructions", bridge)
        self.assertNotIn("votes", bridge)

    def test_ridge_consumes_state_only(self):
        rows = np.arange(8)
        decisions = np.column_stack((rows // 2, rows % 2))
        text = np.eye(8, 1024) * 32
        learned = fit.instruction_fit(text, decisions)
        np.testing.assert_array_equal(fit.instruction_predict(text[::-1], learned), decisions[::-1])
        self.assertEqual(fit.instruction_predict(np.zeros_like(text[:1]), learned).tolist(), [[0, 0]])

    def test_batch_features_match_single_and_gain(self):
        rng = np.random.default_rng(37)
        x = rng.standard_normal((40, 960)).astype(np.float32)
        y = rng.standard_normal((40, 8)).astype(np.float32)
        ticks = rng.integers(1, 65, len(x))
        state, _, _ = fit.factors(x, y, ticks)
        gain = state | {"gain": np.eye(16), "projector": np.eye(16), "radius": 0.4}
        views = runtime.raw_views(x, y, ticks, state, gain, np.zeros((40, 20)))
        self.assertEqual(views["full"].shape, (40, 24))
        self.assertTrue(np.array_equal(views["text"], np.zeros((40, 24))))
        np.testing.assert_allclose(views["full"][:, :8].sum(1), 0, atol=1e-6)
        for i in (0, 5, 39):
            token = prepare(x[i], y[i], ticks[i], gain)
            np.testing.assert_allclose(token.delta.ravel(), views["gain"][i, 4:], atol=1e-7)
        bridge = {
            "tokens": [8, 9, 10], "factors": state, "moments": {"full": runtime.moments(views["full"])},
            "text": runtime.moments(np.zeros((2, 1024))), "weights": {"full": fit.initialize()},
        }
        takes = [runtime.Take(x[i], y[i], ticks[i]) for i in (0, 1)]
        self.assertFalse(takes[0].vector960.flags.writeable)
        for value, action in ((8, "earlier"), (9, "current"), (10, "retake"), (4, None), (-1, None)):
            session = SimpleNamespace(encode=lambda ids: np.zeros(1024), argmax=lambda states: np.array([value]))
            self.assertEqual(runtime.choose(session, [1, 2], *takes, bridge), (value, action))
        for invalid in (0, 65, False, 1.1):
            with self.assertRaises(ValueError):
                runtime.Take(x[0], y[0], invalid)

    def test_permutation_controls_exchange_only_intended_coordinates(self):
        data = np.arange(48, dtype=np.float32).reshape(2, 24)
        switched = predict.exchange(data, np.array([0]), np.array([1]), True)[0, 1:]
        np.testing.assert_array_equal(switched[:8], data[0, :8])
        np.testing.assert_array_equal(switched[8:24], data[1, 8:])
        np.testing.assert_array_equal(switched[24:32], data[1, :8])
        np.testing.assert_array_equal(switched[32:], data[0, 8:])
        self.assertEqual(data[0, 8], 8)
