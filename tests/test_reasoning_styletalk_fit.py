import csv
import io
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from scripts.reasoning_direct_store import read, sha
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_fit import (
    PLAN, Challenge, bind, challenges, choose, circular, cross_validate, fold_index, partitions,
    predict, predictions, summarize, train, validate_plan,
)
from scripts.reasoning_styletalk_model import (
    AXES, BLOCKS, PRIORITY, Choice, Listening, Predictor, TextBlock, Words, compare, features, fit_model,
    hard, oracle, reverse, smooth, winner,
)
from scripts.reasoning_styletalk_release import FIELDS, STYLES, Row
from scripts.reasoning_styletalk_stage import enforce, window


def row(group, instance=0, **changes):
    stem = f"{group}_{instance}"
    return replace(Row(group, "History " + group, "Words " + group, "Answer " + stem,
                       stem + "_q.wav", stem + "_r.wav"), **changes)


def source(rows, repeats=(), response_tag="reserved"):
    handle = io.StringIO()
    writer = csv.writer(handle)
    writer.writerow(FIELDS + STYLES)
    manifest = {}
    for item in rows:
        k = key_for(item.question_path)
        duplicate = item.group in repeats and "_0_q" in item.question_path
        manifest[k] = dict(sha256=sha(b"same") if duplicate else k, frames=1680, rate=16000, channels=1, width=2)
        writer.writerow([*vars(item).values(), "sad", "normal", "quiet", response_tag, "slow", "loud"])
    keys = [k for k, value in manifest.items() if value["sha256"] == k]
    return handle.getvalue().encode(), manifest, keys


def tags(index):
    return tuple(index % len(axis) for axis in AXES)


def point(indices):
    return tuple(np.eye(len(axis))[i] for axis, i in zip(AXES, indices, strict=True))


def sample(n=45):
    contexts = [Words(f"A: Class {i % 5}. B: Right!", f"I need {i % 3} minutes") for i in range(n)]
    replies = [f"Here's option {i % 5}." for i in range(n)]
    audio = {k: np.array([[i % 5, i % 3, 9] for i in range(n)], dtype=float) for k in BLOCKS}
    labels = np.array([tags(i) for i in range(n)])
    return contexts, replies, audio, labels, np.roll(np.arange(n), 1)


def hearing(i):
    prior = tuple(np.full(len(axis), 1 / len(axis)) for axis in AXES)
    return Listening(prior, {k: smooth(point(tags(i))) for k in (*BLOCKS, "circular_train_labels")})


def option(i):
    return Choice(smooth(point(tags(i))), float(i), -float(i))


class PartitionTests(unittest.TestCase):
    def test_component_and_duplicate_quarantine_before_training(self):
        rows = [row("x"), row("x", 1), row("y"), row("z", current="Words X!"),
                row("indirect", history="HISTORY Z"), row("keep"), row("keep", 1)]
        cohort = bind(*source(rows, ("x", "y")))
        self.assertEqual([r.group for r in cohort.items], ["keep", "keep"])
        self.assertEqual(cohort.counts["repeated_rows"], 2)
        self.assertEqual(cohort.counts["excluded_rows"], 5)
        self.assertEqual(cohort.counts["excluded_pairs"], 1)
        self.assertEqual(len(cohort.ledger), 7)

    def test_exact_all_six_withheld_and_no_substitution(self):
        rows = [row(str(i)) for i in range(7)] + [row("keep")]
        payload, meta, keys = source(rows, tuple(str(i) for i in range(6)))
        self.assertEqual(bind(payload, meta, keys).counts["repeated_rows"], 6)
        for wrong in [keys[:-1], keys * 2, keys + [key_for("0_0_q.wav")]]:
            with self.assertRaises(ValueError):
                bind(payload, meta, wrong)
        with self.assertRaises(ValueError):
            bind(payload, dict(list(meta.items())[1:]), keys)

    def test_transitive_link_and_fold_replay(self):
        rows = [row("x"), row("y", history="history X!"), row("z", reply="answer y_0"),
                row("zz", current="WORDS Z"), *[row("p" + str(i)) for i in range(50)]]
        cohort = bind(*source(rows))
        other = bind(*source(rows[::-1], response_tag="changed"))
        self.assertEqual(cohort, other)
        linked = [item for item in cohort.items if item.group in {"x", "y", "z", "zz"}]
        self.assertEqual({item.fold for item in linked}, {fold_index("x")})
        self.assertEqual(fold_index("x"), int(sha(b"styletalk_v1\0x"), 16) % 5)
        seen = []
        for train, valid in partitions(cohort.items):
            self.assertFalse({item.root for item in train} & {item.root for item in valid})
            seen.extend(item.key for item in valid)
        self.assertCountEqual(seen, [item.key for item in cohort.items])
        bad = [replace(item, fold=(item.fold + 1) % 5) if item == linked[0] else item for item in cohort.items]
        with self.assertRaises(ValueError):
            list(partitions(bad))

    def test_structural_collision_propagates(self):
        rows = [row("a"), row("b", answer_path="a_0_q.wav"), row("c", history="HISTORY A!"), row("safe")]
        self.assertEqual([item.group for item in bind(*source(rows)).items], ["safe"])

    def test_order_and_style_do_not_identify_answer(self):
        rows = [row("a"), row("a", 1), row("b")]
        items = bind(*source(rows)).items
        batch = challenges(items)
        self.assertEqual({f.name for f in fields(Challenge)}, {"key", "group", "words", "options"})
        self.assertEqual({f.name for f in fields(Words)}, {"history", "current"})
        self.assertEqual(len({p.options for p in batch if p.group == "a"}), 1)
        changed = [replace(x, reply=next(y.reply for y in items if y.group == "a" and y != x),
                           labels=tags(1)) if x.group == "a" else x for x in items]
        self.assertEqual(batch, challenges(changed[::-1]))

    def test_rotation_is_bijective_across_contexts_without_answers(self):
        rows = [row(str(i), j) for i in range(10) for j in range(1 + i % 3)]
        items = bind(*source(rows)).items
        donor = circular(items)
        self.assertCountEqual(donor, range(len(items)))
        self.assertTrue(all(x.group != items[j].group for x, j in zip(items, donor, strict=True)))
        np.testing.assert_array_equal(circular(challenges(items)), donor)
        with self.assertRaises(ValueError):
            circular(items[:1])


class ScoringTests(unittest.TestCase):
    def test_turn_boundaries_and_role_annotations(self):
        plain = Words("A: Really? B: Yes, really.", "Only now!")
        annotated = Words("A (fast, cheerful): Really? B [sad]: Yes, really.", "Only now!")
        tokens = features(plain)
        self.assertEqual(tokens, features(annotated))
        self.assertIn(("A", "really", "?"), tokens)
        self.assertIn(("C", "now", "!"), tokens)
        self.assertNotIn(("A", "?", "yes"), tokens)
        self.assertNotIn(("R", "now"), tokens)
        self.assertIn(("R", "now"), features("Now?"))

    def test_validation_only_vocabulary_and_constant_columns(self):
        docs = [features(text) for text in ["same red", "same red", "same blue", "same green"]]
        block = TextBlock.fit(docs)
        self.assertNotIn(("R", "blue"), block.vocab)
        np.testing.assert_array_equal(block.weights(features("new unseen")), block.weights(features("blue")))
        values = np.stack([block.weights(doc) for doc in docs])
        np.testing.assert_allclose(values.mean(0), 0, atol=1e-14)
        self.assertEqual(values[:, block.vocab[("R", "same")]].max(), 0)

    def test_header_metadata_stays_out_of_all_text_heads(self):
        words = Words("A (wrong, tag): What's next?", "B (sad, slow, quiet): The bus.")
        expected = Words("A: What's next?", "The bus.")
        self.assertEqual(features(words), features(expected))
        self.assertEqual(features("A [cheerful, fast, loud]: Catch it!"), features("Catch it!"))
        self.assertEqual(features("B: Catch it!"), features("Catch it!"))
        self.assertIn(("R", "quiet"), features("The bus is quiet."))

    def test_ties_do_not_count(self):
        for values in ([], [1.0], [0.0, 0.0], [0.0, 1e-10], [0.0, -1e-11, -0.1]):
            self.assertIsNone(winner(values))
        self.assertEqual(winner([0.0, 1.01e-10]), 1)
        with self.assertRaises(ValueError):
            winner([1, np.nan])
        _, picks, _ = compare(hearing(1), [option(1), option(1)])
        self.assertTrue(all(x is None for x in picks.values()))

    def test_hardening_and_reversal(self):
        h = hearing(1)
        self.assertEqual([np.argmax(x) for x in hard(h.prior)], [0, 0, 0])
        self.assertEqual([np.argmax(x) for x in reverse(point((1, 0, 2)))], [2, 2, 0])
        self.assertEqual([np.argmax(x) for x in reverse(point((3, 1, 1)))], [4, 1, 1])
        self.assertAlmostEqual(smooth(point((0, 0, 0)))[0][0], .992)

    def test_order_invariance_and_matched_controls(self):
        choices = [option(1), option(2), option(3)]
        scores, picks, orders = compare(hearing(1), choices)
        other, reversed_picks, _ = compare(hearing(1), choices[::-1])
        self.assertEqual(orders, 6)
        self.assertEqual(picks["small_soft"], 0)
        self.assertEqual(reversed_picks["small_soft"], 2)
        self.assertIsNone(picks["missing"])
        self.assertIsNone(picks["prior_only"])
        self.assertTrue(set(PRIORITY) <= picks.keys())
        self.assertIn("small_soft_emotion", picks)
        for name, values in scores.items():
            self.assertEqual(values, other[name][::-1])
        self.assertEqual(oracle(hearing(1).prior, choices, tags(2)), 1)

    def test_actual_formula_and_no_joint_assignment(self):
        h = hearing(1)
        choices = [option(1), option(2)]
        scores, picks, orders = compare(h, choices)
        self.assertEqual(orders, 2)
        expected = sum(np.log(np.sum(q * t / p)) for q, t, p in zip(
            h.audio["small"], choices[0].posterior, h.prior, strict=True))
        self.assertAlmostEqual(scores["small_soft"][0], expected)
        self.assertEqual(picks["small_soft"], compare(h, choices)[1]["small_soft"])
        self.assertEqual(picks["small_soft"], compare(h, choices + [option(4)])[1]["small_soft"])

    def test_primary_and_baseline_tie_break(self):
        totals = dict.fromkeys((*PRIORITY, "wide_soft", "small_soft", "static32_soft"), 1)
        totals["wide_soft"] = totals["static32_soft"] = 15
        self.assertEqual(choose(totals), "timing_soft")
        totals["explicit_contour_hard"] = totals["causal42_soft"] = 4
        self.assertEqual(choose(totals), "explicit_contour_hard")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = sample()
        cls.model = fit_model(*cls.args)

    def test_prediction_reload_and_tamper(self):
        words, replies, audio, *_ = self.args
        signals = {k: v[1] for k, v in audio.items()}
        before = self.model.listen(words[1], signals)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            pins = self.model.write(folder)
            loaded = Predictor.load(folder, pins)
            other = loaded.listen(words[1], signals)
            for key, values in before.audio.items():
                for left, right in zip(values, other.audio[key], strict=True):
                    np.testing.assert_array_equal(left, right)
            one = self.model.candidate(words[1], replies[1])
            two = loaded.candidate(words[1], replies[1])
            self.assertEqual((one.lexical, one.unigram), (two.lexical, two.unigram))
            for left, right in zip(one.posterior, two.posterior, strict=True):
                np.testing.assert_array_equal(left, right)
            with (folder / "weights.npz").open("ab") as stream:
                stream.write(b"x")
            with self.assertRaises(ValueError):
                Predictor.load(folder, pins)

    def test_missing_or_extra_data_fails_closed(self):
        words, replies, audio, labels, donors = self.args
        signals = {k: v[1] for k, v in audio.items()}
        for malformed in (signals | {"pair": 1}, signals | {"small": [0, np.inf, 1]}, {}):
            with self.assertRaises(ValueError):
                self.model.listen(words[1], malformed)
        with self.assertRaises(ValueError):
            fit_model(words, replies, audio, labels, donors * 0)

    def test_scoring_join_and_omitted_pairs(self):
        rows = [row(str(i), j) for i in range(4) for j in range(2)]
        items = bind(*source(rows)).items
        sounds = {item.key: {k: v[i] for k, v in self.args[2].items()} for i, item in enumerate(items)}
        results = predict(self.model, challenges(items), sounds)
        outcome = summarize(results, items, 5)
        self.assertEqual(outcome["pairs"], 5)
        self.assertEqual(outcome["scored_pairs"], 4)
        for name in ("fixed_input_soft", "fixed_input_hard", "lexical_only", "reply_only", "prior_only", "missing"):
            self.assertEqual(outcome["complete"][name], 0)
        self.assertEqual(outcome["orders"], 16)
        with self.assertRaises(ValueError):
            summarize(results[:-1], items, 5)
        with self.assertRaises(ValueError):
            summarize(results + results[:1], items, 5)
        first = results[0]
        incorrect = first | {
            "scores": first["scores"] | {"small_soft": [0., 0.]},
            "picks": first["picks"] | {"small_soft": first["candidates"][0]},
        }
        with self.assertRaisesRegex(ValueError, "winner_mismatch"):
            summarize([incorrect, *results[1:]], items, 5)
        with self.assertRaisesRegex(ValueError, "arm_set"):
            summarize([first | {"scores": {}}, *results[1:]], items, 5)
        self.assertIn("text_prior", outcome["style_correct"])
        self.assertIn("text_gold_diagnostic", outcome["style_correct"])

    def test_perturbing_sibling_and_options_preserves_single_recording_scores(self):
        items = bind(*source([row(str(i), j) for i in range(4) for j in range(2)])).items
        requests = challenges(items)
        sounds = {i.key: {k: a[n] for k, a in self.args[2].items()} for n, i in enumerate(items)}
        requests = [replace(x, options=("Here's option 1.", "Here's option 2.")) for x in requests]
        first = requests[0]
        sibling = next(x for x in requests if x.group == first.group and x != first)
        base = predict(self.model, requests, sounds)[0]
        sounds[sibling.key] = {k: np.zeros_like(v) for k, v in sounds[sibling.key].items()}
        flipped = [replace(x, options=x.options[::-1]) for x in requests[::-1]]
        changed = predict(self.model, flipped, sounds)[-1]
        for arm in ("small_soft", "wide_hard", "small_wide_mean_soft", *PRIORITY):
            self.assertEqual(base["scores"][arm], changed["scores"][arm][::-1])
            self.assertEqual(base["picks"][arm], changed["picks"][arm])
        heard = self.model.listen(first.words, sounds[first.key])
        choices = [self.model.candidate(first.words, option) for option in (*first.options, "Another reply!")]
        scores = compare(heard, choices)[0]
        self.assertEqual(base["scores"]["small_soft"], scores["small_soft"][:2])

    def test_training_transform_and_acoustic_head_known_signal(self):
        contexts, _, audio, labels, _ = self.args
        for i in (1, 3, 10):
            heard = self.model.listen(contexts[i], {k: v[i] for k, v in audio.items()})
            self.assertEqual([int(np.argmax(p)) for p in heard.audio["small"]], labels[i].tolist())
        self.assertEqual(self.model.arrays["small_scale"][-1], 0)
        np.testing.assert_array_equal(self.model.arrays["small_mean"], audio["small"].mean(0))

    def test_end_to_end_grouped_seals_and_no_validation_features_in_training(self):
        rows = [row(str(i), j) for i in range(60) for j in range(1 + i % 2)]
        cohort = bind(*source(rows))
        cohort.items = [replace(x, labels=tags(i)) for i, x in enumerate(cohort.items)]
        audio = sample(len(rows))[2]
        signals = {x.key: {k: v[i] for k, v in audio.items()} for i, x in enumerate(cohort.items)}
        training, _ = next(partitions(cohort.items))
        with self.assertRaises(ValueError):
            train(training, signals)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            folds = cross_validate(folder, cohort, signals)
            self.assertEqual(sum(f["validation_rows"] for f in folds), len(rows))
            result = summarize(predictions(folder, folds), cohort.items, 30)
            self.assertEqual(result["scored_pairs"], 30)
            self.assertEqual(result["orders"], 120)
            self.assertEqual(result["order_effects"], 0)
            self.assertEqual(result["prior_ties"], 60)
            (folder / folds[0]["file"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "prediction_digest"):
                list(predictions(folder, folds))

    def test_locked_runtime(self):
        config = read(PLAN)
        validate_plan(config)
        self.assertEqual(config["population"]["priority"], list(PRIORITY))
        self.assertEqual(config["model"]["classes"], [list(axis) for axis in AXES])
        limits = config["schema"]
        start, end = window(limits)
        self.assertEqual(limits["maximum_seconds"], 210)
        self.assertEqual(end - start, 235)
        enforce(limits, start, True, 9.8, 1, 0, 0, 850)
        for idx, value in ((0, end), (2, 9.799), (3, 2), (4, .001), (5, 1), (6, 851)):
            args = [start, True, 9.8, 1, 0, 0, 850]
            args[idx] = value
            with self.assertRaises(ValueError):
                enforce(limits, *args)
