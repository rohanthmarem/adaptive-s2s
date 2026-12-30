import unittest
from collections import Counter
from itertools import product

import numpy as np

from inkling_duplex import policy_audition_reader as reader
from inkling_duplex.reasoning_audition import Take
from scripts import policy_audition_reader_apple as apple
from scripts import policy_audition_reader_design as design
from scripts import policy_audition_reader_fit as fit
from scripts import policy_audition_reader_predict as predict
from scripts import reasoning_audition_design as original
from scripts.reasoning_gain_store import encode, sha


def bridge():
    factors = {"regression": np.zeros((18, 960)), "axes": np.eye(960, 16)}
    for name, width in (("voice", 960), ("control", 16), ("adjust", 17), ("pc", 16)):
        factors[name + "_mean"] = np.zeros(width)
        factors[name + "_sd"] = np.ones(width)
    return {
        "chat": {"before": [248045, 9], "after": [248046, 10]}, "tokens": [7, 8, 9],
        "factors": factors, "audio_stats": {"mean": np.zeros(24), "scale": np.ones(24)},
        "listener": np.zeros((25, 5)), "mean": np.zeros(1024),
        "reader": {"pointer": np.zeros((3072, 2)), "filler": np.zeros((2048, 6)), "joint": np.zeros((15, 8))},
        "fixed": {"weights": np.zeros((4, 1024))}, "learned": {"weights": np.zeros((35, 1024))},
    }


class Design(unittest.TestCase):
    def test_all_training_mentions_are_located_and_balanced(self):
        language = original.registration()["language"]
        texts, spans, targets = design.training(language)
        self.assertEqual(len(set(texts)), 1536)
        observed = Counter()
        for text, intervals, codes in zip(texts, spans, targets, strict=True):
            g, f, c, o = codes.tolist()
            fragments = [text[i:j] for i, j in intervals]
            self.assertEqual(fragments, [language["goals"][g], language["goals"][f], str(20 + 40 * c), str(20 + 40 * o)])
            self.assertEqual(o, 1 - c)
            self.assertNotEqual(g, f)
            self.assertFalse(any(original.WORDS[k] in text for k in original.HELD_LINES))
            goal, foil, price, decoy = intervals[:, 0].tolist()
            observed[goal < foil, price < decoy, goal < price, g, f, c] += 1
        self.assertEqual(observed, Counter({
            (*order, g, f, c): 8 for order in product((True, False), repeat=3)
            for g, f, c in product(range(4), range(4), range(2)) if g != f
        }))

    def test_owner_schema_never_accepts_train_reuse_or_injected_slots(self):
        language = original.registration()["language"]
        frames = ["Test only. " + f for f in design.TRAIN[::2]]
        raw = encode({"frames": frames[::-1]})
        self.assertEqual(design.owner(raw, sha(raw), language), tuple(frames))
        with self.assertRaises(ValueError):
            design.owner(raw, "0" * 64, language)
        for frame in (
            frames[1], design.TRAIN[0], frames[0] + "{goal}", frames[0].replace("{goal}", "{goal:2}"),
            frames[0].replace("{other}", "{value}"), frames[0] + " <|im_end|>", frames[0] + "é",
            frames[0].replace("{goal}", "un{goal}"), frames[0].replace("{foil}", "{foil!r}"),
            "{line} {goal} {value} {foil} {other}",
        ):
            raw = encode({"frames": [frame, *frames[1:]]})
            with self.assertRaises(ValueError):
                design.owner(raw, sha(raw), language)
        duplicate = b'{"frames":null,"frames":' + encode(frames) + b"}"
        with self.assertRaises(ValueError):
            design.owner(duplicate, sha(duplicate), language)

    def test_token_offsets_intersect_split_mentions_only_on_training(self):
        offsets = [(0, 4), (4, 6), (6, 9), (9, 15), (15, 17), (17, 18), (18, 20)]
        spans = [(5, 9), (10, 15), (16, 18), (18, 20)]
        self.assertEqual(apple.mention_tokens(offsets, spans), [1, 3, 4, 6])
        with self.assertRaises(ValueError):
            apple.mention_tokens(offsets, spans[:3] + [spans[0]])
        with self.assertRaises(ValueError):
            apple.mention_tokens(offsets, spans[:3] + [(18, 21)])


class Learning(unittest.TestCase):
    def test_variable_length_requests_do_not_share_future_vectors(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(14, 2, 1024)).astype(np.float16)
        counts = np.array([2, 9, 3])
        features, embeddings, start, rows = reader.token_features(x, counts)
        self.assertEqual(start.tolist(), [0, 2, 11])
        self.assertEqual(rows.tolist(), [0, 0] + [1] * 9 + [2] * 3)
        np.testing.assert_array_equal(features[0, 1024:2048], features[1, :1024])
        np.testing.assert_array_equal(features[2, 2048:], features[9, :1024])
        np.testing.assert_array_equal(embeddings[10, 1024:], embeddings[10, :1024])
        order = fit.batch_tokens(start, counts, np.array([2, 0]))
        self.assertEqual(order.tolist(), [11, 12, 13, 0, 1])
        weights = {k: rng.normal(0, 0.01, v.shape) for k, v in bridge()["reader"].items()}
        together = reader.read_request(x, counts, weights)
        for index, (first, length) in enumerate(zip(start, counts, strict=True)):
            post = reader.read_request(x[first:first + length], np.array([length]), weights)
            for name in post:
                np.testing.assert_allclose(together[name][index], post[name][0], rtol=1e-10, atol=1e-12)
        with self.assertRaises(ValueError):
            reader.token_features(x[:-1], counts)

    def test_pointer_and_filler_gradients_include_decoys_and_other_tokens(self):
        rng = np.random.default_rng(42)
        offsets = np.array([0, 5])
        rows = np.array([0] * 5 + [1] * 4)
        mentions = np.array([[4, 1, 3, 0], [0, 2, 1, 3]])
        logits = rng.normal(size=(9, 2))
        _, grad = fit.pointer_gradient(logits, offsets, rows, mentions)

        def objective(value):
            total = 0
            for a, b, slots in zip((0, 5), (5, 9), mentions, strict=True):
                for col, (pos, wrong) in enumerate(slots.reshape(2, 2)):
                    v = value[a:b, col]
                    total += np.log(np.exp(v).sum()) - v[pos] + np.log1p(np.exp(v[wrong] - v[pos]))
            return total / 2

        for idx in np.ndindex(logits.shape):
            delta = np.zeros_like(logits)
            delta[idx] = 1e-5
            derivative = (objective(logits + delta) - objective(logits - delta)) / 2e-5
            self.assertAlmostEqual(grad[idx], derivative, places=7)
        targets = np.array([[1, 3, 0, 1], [0, 2, 1, 0]])
        actual = fit.filler_gradient(np.zeros((8, 6)), targets)
        self.assertEqual(actual.argmin(1).tolist(), [1, 3, 0, 2, 4, 5, 5, 4])
        self.assertTrue((actual[:4, 4:] == 0).all() and (actual[4:, :4] == 0).all())

    def test_marginal_decomposition_and_joint_residual_are_distinct(self):
        params = bridge()["reader"]
        params["joint"][0, 7] = 12
        x = np.ones((7, 2, 1024), np.float16)
        output = reader.read_request(x, np.array([2, 5]), params)
        np.testing.assert_allclose(output["decomposed"], 1 / 8)
        self.assertTrue((output["joint"][:, 7] > 0.99).all())

    def test_token_roles_change_choices_with_fixed_filler_inventory(self):
        params = bridge()["reader"]
        params["pointer"][0, 0] = params["pointer"][1, 1] = 1
        params["filler"][:6] = np.eye(6)
        tokens = np.zeros((4, 2, 1024), np.float16)
        tokens[np.arange(4), 0, [0, 2, 1, 2]] = 1
        tokens[np.arange(4), 1, [2, 0, 5, 4]] = 1
        first = reader.read_request(tokens, np.array([4]), params)
        self.assertEqual(int(first["joint"].argmax()), 5)
        tokens[:, 0] = tokens[[1, 0, 3, 2], 0]
        changed = reader.read_request(tokens, np.array([4]), params)
        self.assertEqual(int(changed["joint"].argmax()), 0)

    def test_native_frozen_path_ignores_every_instruction_probe(self):
        old = {
            "text": {"mean": np.zeros(1024), "scale": np.ones(1024)},
            "weights": {"full": {
                "V": np.zeros((1024, 16)), "W": np.zeros((49, 16)), "U": np.zeros((16, 1024)),
            }},
        }
        h = np.arange(2048, dtype=np.float16).reshape(2, 1024)
        rows = np.array([[0, 1, 1], [1, 0, 0]])
        audio = {"block": np.zeros((2, 24), np.float32)}
        states = list(predict.states("frozen_full", rows, h, None, audio, {}, old))
        np.testing.assert_array_equal(states[0], h[::-1])

    def test_listener_retains_other_mass_and_uses_shared_train_residual(self):
        params = bridge()
        y = np.zeros((2, 8))
        y[0, 6] = 10
        y[1, 3] = 10
        x = np.zeros((2, 960))
        ticks = np.array([1, 64])
        raw, post, _ = reader.listen(x, y, ticks, params)
        self.assertGreater(post[0, 4], 0.99)
        self.assertGreater(post[1, 1], 0.99)
        np.testing.assert_allclose(raw, post)
        params["listener"][0, 3] = 15
        _, swapped, _ = reader.listen(x[::-1], y[::-1], ticks[::-1], params)
        self.assertTrue((swapped[:, 3] > 0.99).all())
        np.testing.assert_allclose(fit.with_other(np.array([[0.1, 0.25, 0.0, 0.2]])), [[0.1, 0.25, 0.0, 0.2, 0.45]])

    def test_balance_and_fixed_vs_learned_task_maps(self):
        y = np.array([[0.1, 0.05, 0.15, 0.6], [0.3, 0.4, 0.0, 0.0]])
        q, a, b, target = fit.action_rows(np.array([[0, 1]]), y, fit.with_other(y))
        fixed = reader.task_features(q, a, b)
        learned = reader.task_features(q, a, b, learned=True)
        np.testing.assert_allclose(fixed[:, 1:], target)
        self.assertEqual(learned.shape, (16, 35))
        for i in range(16):
            earlier = i // 8
            goal, cost = divmod(i % 8, 2)
            np.testing.assert_allclose(target[i], [y[earlier, goal], y[1 - earlier, goal], (1 + 2 * cost) / 5])
            np.testing.assert_allclose(learned[i, -2:], np.eye(2)[cost])
            np.testing.assert_allclose(learned[i, 1:17].reshape(4, 4), np.outer(np.eye(4)[goal], y[earlier]))
        with self.assertRaises(ValueError):
            fit.action_rows(np.array([[0, 1], [1, 0]]), y, fit.with_other(y))

    def test_native_projection_preserves_all_competitors_and_learns_contrasts(self):
        rng = np.random.default_rng(13)
        values = rng.random((64, 3))
        x = np.column_stack((np.ones(64), values))
        matrix = np.eye(67, 1024)
        mean = np.linspace(1, 2, 1024)
        head, info = fit.distill(x, values, mean, matrix)
        states = reader.action_state(x, {"mean": mean, "fixed": head})
        actual = states.astype(float) @ matrix.T
        np.testing.assert_allclose(actual[:, 3:], np.broadcast_to(mean[3:67], (64, 64)), atol=0.001)
        expected = x @ head["analytic"] + info["support_target"]
        np.testing.assert_allclose(actual[:, :3], expected, atol=0.009)
        self.assertGreater(int((actual.argmax(1) == values.argmax(1)).sum()), 57)


class Dispatch(unittest.TestCase):
    def test_dispatch_uses_unrestricted_token_and_no_answer_key(self):
        class Stub:
            token = 248046

            def observe(self, ids, span):
                self.request = ids[span]
                return np.zeros(1024, np.float16), np.ones((span.stop - span.start, 2, 1024), np.float16)

            def argmax(self, states):
                self.state = states
                return np.array([self.token], np.int32)

        params = bridge()
        params["learned"]["weights"][0, 0] = 1
        session = Stub()
        item = Take(np.zeros(960), np.zeros(8), 1)
        ids = [248045, 9, 2, 3, 8, 248046, 10]
        for token, action in ((-1, None), (248046, None), (999, None), (7, "earlier"), (8, "current"), (9, "retake")):
            session.token = token
            output = reader.choose(session, ids, item, item, params)
            self.assertEqual(output, (token, action))
            self.assertEqual(session.request, (2, 3, 8))
            self.assertEqual(session.state.shape, (1, 1024))
            self.assertEqual(session.state[0, 0], 0)
        reader.choose(session, ids, item, item, params, learned=True)
        self.assertEqual(session.state[0, 0], 1)
        for invalid in (ids[1:], ids[:-1], ids[:2] + ids[-2:], ids[:3] + [248045] + ids[3:]):
            with self.assertRaises(ValueError):
                reader.choose(session, invalid, item, item, params)
