import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import CLOCK
from reasoning_gap_external_metric import CAP, Reference, Span, observe
from reasoning_gap_external_score import Trace
from reasoning_gap_fusion import (
    FITS,
    NEW,
    PRIMARY,
    RULES,
    TUNED,
    WAITS,
    Metric,
    bounds,
    calibrated,
    choose,
    decide,
    event_loss,
    features,
    inner,
    partition,
    predict,
    rule,
    search_rule,
    select,
    targets,
    training_rows,
)
from reasoning_gap_fusion_data import (
    FOLDS,
    TRANSFER,
    Evidence,
    Example,
    Origin,
    balanced_folds,
    components,
    exclusion_flags,
    fire,
    origin,
    split,
    tokens,
    training_references,
)
from reasoning_gap_fusion_study import cluster_delta, evaluate, locked, subsets
from reasoning_gap_trigger import stream, track


def toy(key="x", probabilities=None):
    if probabilities is None:
        probabilities = [1] * 10 + [0] * 21 + [1] * 40 + [0] * 52
    events, limits, _ = track(probabilities)
    alerts = tuple(i * CLOCK for i in stream(probabilities, lambda _: 19))
    trace = Trace(
        {"fixed_608": alerts},
        {"fixed_608": [19] * len(events)},
        tuple(x.frame * CLOCK for x in events),
        (),
        [],
    )
    return Example(
        key,
        len(probabilities) * CLOCK,
        key,
        None,
        tuple(
            Evidence(0.25 if x.count < 32 else 0.95, x.count, x.stop - x.start, 27, 19)
            for x in events
        ),
        limits,
        trace,
        0,
    )


def reference(start=71):
    return Reference(
        "livekit",
        "general",
        123 * CLOCK,
        (Span(10 * CLOCK, 20 * CLOCK),),
        Span(start * CLOCK, 123 * CLOCK),
    )


def record(first, second, words="hello", cohort="general"):
    return Origin(cohort, first, second, tokens(words), frozenset())


class PrefixTests(unittest.TestCase):
    def test_action_grid_matches_online_cancellation(self):
        rng = random.Random(732)
        for _ in range(200):
            voice = [rng.choice((0.1, 0.45, 0.7)) for _ in range(rng.randint(4, 37))]
            frames = (voice + [0] * rng.randint(7, 45)) * 3 + [0] * 42
            row = toy(probabilities=frames)
            waits = [rng.choice(WAITS) for _ in row.features]
            actions = iter(waits)
            actual = tuple(
                i * CLOCK for i in stream(frames, lambda _, steps=actions: next(steps))
            )
            self.assertEqual(actual, row.schedule(waits))

    def test_active_on_deadline_cancels_without_changing_evidence(self):
        voiced = [1] * 8
        early = toy(probabilities=voiced + [0] * 18 + [1] + [0] * 9)
        late = toy(probabilities=voiced + [0] * 19 + [1] + [0] * 9)
        self.assertEqual(early.features, late.features)
        self.assertEqual(early.schedule([19]), ())
        self.assertEqual(late.schedule([19]), (27 * CLOCK,))

    def test_one_packet_inference_budget_cancels_on_resume(self):
        frames = [1] * 8 + [0] * 7 + [1] + [0] * 120
        row = toy(probabilities=frames)
        self.assertEqual(fire(frames, row, [7]), (15 * CLOCK,))
        with self.assertRaisesRegex(ValueError, "Deadline replay differs"):
            fire(frames, replace(row, limits=(14,)), [11])
        args = (PRIMARY, "x", {"x": row}, {"x": reference()}, {"x": {PRIMARY: [7]}})
        self.assertTrue(evaluate(*args).before)
        self.assertFalse(evaluate(*args, minimum=8).before)

    def test_unauthorized_evidence_is_absent_from_features(self):
        example = toy()
        paths = {name: None for name in (TUNED, *FITS)}
        paths[TUNED] = {"thresholds": RULES[-1]}
        changed = replace(
            example,
            duration=0,
            limits=(7, 7),
            key="hold",
            pcm="bad",
            prefix="bad",
            trace=None,
        )
        self.assertEqual(predict(changed, paths), predict(example, paths))
        self.assertEqual(set(predict(example, paths)), set(NEW))
        self.assertEqual(decide(None, example.features[0]), 19)

    def test_zero_trigger_rows_stay_in_denominator(self):
        sample = toy(probabilities=[0] * 123)
        self.assertEqual(sample.features, ())
        actual = observe(reference(), sample.schedule([]), sample.trace.shared, False)
        self.assertTrue(actual.absent)
        self.assertFalse(actual.clean)
        self.assertEqual(actual.cost, 1600)
        self.assertEqual(sample.schedule([]), ())

    def test_ablations_differ_only_with_allowed_inputs(self):
        x = toy().features[0]
        gamma = replace(x, gamma18=7, gamma19=94)
        pulse = replace(x, p=0.98)
        for name in ("burst_fit", "smart_fit", "smart_burst_fit"):
            self.assertEqual(features(name, x), features(name, gamma))
        for name in ("burst_fit", "gamma_burst_fit"):
            self.assertEqual(features(name, x), features(name, pulse))
        self.assertNotEqual(features(PRIMARY, x), features(PRIMARY, gamma))
        self.assertNotEqual(features(PRIMARY, x), features(PRIMARY, pulse))
        self.assertEqual(features(PRIMARY, x), features("free_fusion", x))

    def test_ablation_does_not_even_read_removed_channel(self):
        x = toy().features[0]
        for name, fields in {
            "smart_fit": ("p",),
            "burst_fit": ("count", "span"),
            "smart_burst_fit": ("count", "span", "p"),
            "gamma_burst_fit": ("count", "span", "gamma18", "gamma19"),
        }.items():
            limited = SimpleNamespace(**{key: getattr(x, key) for key in fields})
            self.assertEqual(features(name, limited), features(name, x))
            self.assertEqual(bounds(name, limited), bounds(name, x))

    def test_static_and_tuned_boundaries(self):
        x = Evidence(0.85, 31, 33, 35, 47)
        self.assertEqual(rule("smart_burst_rule", x), 11)
        self.assertEqual(rule("smart_burst_rule", replace(x, count=32)), 7)
        self.assertEqual(rule("gamma_cap", x), 31)
        self.assertEqual(rule("smart_cap", replace(x, p=0.4999)), 31)
        self.assertEqual(rule("fast_veto", x), 31)
        self.assertEqual(search_rule((0.85, 11, 19, 35), x), 19)
        self.assertEqual(bounds(PRIMARY, x), (15, 39))
        self.assertEqual(bounds(PRIMARY, replace(x, p=0.84)), (31, 39))
        self.assertEqual(bounds(PRIMARY, replace(x, count=32)), (7, 11))
        self.assertEqual(bounds(PRIMARY, replace(x, count=32, p=0.2)), (19, 39))

    def test_prices_and_ties(self):
        x = Evidence(0.5, 35, 36, 39, 19)
        outputs = [0.0] * (len(WAITS) * 2)
        self.assertEqual(choose(PRIMARY, x, outputs, 3), 7)
        outputs[0] = outputs[len(WAITS)] = 1
        outputs[5] = 0.4
        self.assertEqual(choose(PRIMARY, x, outputs, 0), 7)
        self.assertEqual(choose(PRIMARY, x, outputs, 1), WAITS[5])


class TrainingTests(unittest.TestCase):
    def test_constrained_choice_never_trades_anchor_latency_or_clean(self):
        anchor = Metric(5, 10, 15)
        self.assertIsNone(select([Metric(1, 11, 18), Metric(2, 3, 14)], anchor))
        self.assertEqual(
            select(
                [anchor, Metric(3, 8, 16), Metric(3, 8, 18), Metric(3, 8, 18)], anchor
            ),
            2,
        )

    def test_training_loss_matches_whole_row_clock(self):
        rng = random.Random(199)
        ref = reference()
        for _ in range(450):
            releases = sorted(
                rng.sample(range(CLOCK, ref.duration + 50 * CLOCK), rng.randint(0, 12))
            )
            item = observe(ref, releases, [], False)
            self.assertEqual(
                event_loss(ref, releases),
                Metric(int(item.before), round(1000 * item.cost), int(item.clean)),
            )

    def test_targets_cancel_beyond_deadline_and_eof(self):
        ref = reference()
        n = len(WAITS)
        first = targets(17 * CLOCK, 10, ref)
        self.assertEqual(first, [0] * n + [1] + [0] * (n - 1))
        last = targets(ref.end.start, 7, ref)
        self.assertEqual(last, [1] + [0] * (2 * n - 1))
        self.assertEqual(targets(ref.duration + 1, 100, ref), [0] * (2 * n))
        self.assertEqual(targets(ref.end.start + CAP, 94, ref), [0] * (2 * n))

    def test_postroll_is_not_a_training_example(self):
        row = replace(toy(), duration=30 * CLOCK)
        x, _ = training_rows({"a": row}, {"a": reference()}, ["a"])
        self.assertEqual(x, [row.features[0]])

    def test_outer_labels_and_transfer_rows_blocked(self):
        assignment = {
            "a": [0, "a", "general", []],
            "b": [TRANSFER, "b", "accented", []],
        }
        with self.assertRaisesRegex(ValueError, "outside training fold"):
            calibrated({}, {"a": reference(), "b": reference()}, assignment, ["a"])
        with self.assertRaisesRegex(ValueError, "outside training fold"):
            calibrated({}, {"b": reference()}, assignment, ["b"])

    def test_metadata_only_before_general(self):
        with (
            patch(
                "reasoning_gap_fusion_data.rows",
                return_value=[{"id": "accented-v4-validation-1", "cohort": "accented"}],
            ),
            self.assertRaisesRegex(ValueError, "Outside general enrollment"),
        ):
            training_references(
                [SimpleNamespace(key="a", source="livekit", index=0)],
                {"a": record("1", "4")},
            )

    def test_never_starts_held_join_if_output_changed(self):
        with (
            patch("reasoning_gap_fusion_study.committed", return_value={"cache": {}}),
            patch("reasoning_gap_fusion_study.manifest", return_value={"data": "x"}),
            patch("reasoning_gap_fusion_study.examples") as raw,
        ):
            with self.assertRaisesRegex(ValueError, "Changed locked"):
                locked()
            raw.assert_not_called()


class RecordingTests(unittest.TestCase):
    def test_origin_formats_and_context(self):
        base = {
            "id": "en__14_90__user_turn_003",
            "cohort": "general",
            "words": [{"word": "YES?"}],
            "messages": [{"role": "assistant", "content": "Go ahead."}],
        }
        value = origin(base)
        self.assertEqual(
            (value.first, value.second, value.words), ("14", "90", ("yes",))
        )
        self.assertEqual(value.context, {("go", "ahead")})
        self.assertEqual(
            origin(
                base | {"id": "short-v4-validation-2-p42", "cohort": "short_turns"}
            ).second,
            "42",
        )
        with self.assertRaises(ValueError):
            origin(base | {"id": "unexpected"})

    def test_connected_id_and_shared_prefix_closure(self):
        keys = ["a", "b", "c", "d", "e", "f"]
        table = dict(
            zip(
                keys,
                [
                    record(*v)
                    for v in (
                        ("1", "2"),
                        ("1", "3"),
                        ("4", "3"),
                        ("9", "8"),
                        ("10", "11"),
                        ("12", "13"),
                    )
                ],
                strict=True,
            )
        )
        data = {k: toy(k) for k in keys}
        data["c"] = replace(data["c"], prefix="same")
        data["d"] = replace(data["d"], prefix="same")
        data["e"] = replace(data["e"], pcm="d")
        groups = components(table, data)
        self.assertEqual(len(set(groups.values())), 2)
        self.assertEqual(groups["a"], groups["e"])
        self.assertNotEqual(groups["a"], groups["f"])

    def test_transfer_filter_does_not_remove_from_full_report(self):
        general = {
            str(k): record(str(k), str(100 + k), f"my five words in this example {k}")
            for k in range(6)
        }
        v4 = {
            "a": record("211", "110", "other", "short_turns"),
            "b": record("211", None, "a five words in this example", "accented"),
            "c": record("212", "100", "new", "short_turns"),
            "d": record("213", None, "newer", "accented"),
            "e": record("214", None, "", "accented"),
        }
        data = {k: toy(k) for k in general | v4}
        flags = exclusion_flags(general, v4, data, components(v4, data))
        self.assertEqual(
            flags,
            {
                "a": ["connected_variant"],
                "b": ["five_words"],
                "c": ["second_id"],
                "d": [],
                "e": ["empty_text"],
            },
        )
        assignment = split(general | v4, data)
        panels = subsets(data, assignment)
        self.assertEqual(panels["primary"], ["d"])
        self.assertEqual(panels["transfer"], list(v4))

    def test_inner_and_outer_groups_disjoint_and_all_predicted_once(self):
        groups = {str(i): str(i // 3) for i in range(45)}
        folds = balanced_folds(groups)
        assignment = {key: [folds[key], groups[key], "general", []] for key in groups}
        assignment["held"] = [TRANSFER, "held", "accented", []]
        outer = []
        for held in (*FOLDS, TRANSFER):
            train, test = partition(assignment, held)
            outer.extend(test)
            self.assertNotIn("held", train)
            predictions = []
            for fit, calibration in inner(assignment, train):
                predictions.extend(calibration)
                self.assertTrue(set(fit).isdisjoint(test))
                self.assertTrue(set(calibration).isdisjoint(test))
                self.assertTrue(
                    {groups[k] for k in fit}.isdisjoint(groups[k] for k in calibration)
                )
            self.assertEqual(sorted(predictions), sorted(train))
        self.assertEqual(sorted(outer), sorted(assignment))
        assignment["0"][0] = 1
        with self.assertRaises(ValueError):
            partition(assignment, 1)

    def test_cluster_interval_accounts_for_correlated_cuts(self):
        grouped = cluster_delta([("a", 1), ("a", 1), ("b", -1), ("b", -1)])
        independent = cluster_delta(list(enumerate((1, 1, -1, -1))))
        self.assertEqual(grouped["mean"], 0)
        self.assertEqual(grouped["groups"], 2)
        self.assertGreater(grouped["ci95"][1], independent["ci95"][1])
        self.assertIsNone(cluster_delta([("a", 0)])["ci95"])


if __name__ == "__main__":
    unittest.main()
