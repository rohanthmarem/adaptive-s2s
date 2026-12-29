import hashlib
import io
import json
import math
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_features as data
from scripts import policy_ami_yeah_model as model
from scripts import policy_ami_yeah_run as runner
from scripts import policy_ami_yeah_score as score
from scripts import policy_ami_yeah_seal as packet
from scripts.policy_ami_yeah import floor


def item(key, start, *, team="team", speaker="s", meeting="meet", role=None, issue=None,
         elapsed=240_000, overlap=False):
    word = floor.Word(key, speaker, "yeah", start, start + elapsed)
    point = study.observe(word, [], 100_000, "offset")
    return data.Item(key, meeting, team, speaker, False, start,
                     replace(point, issue=issue, overlap=overlap), role)


def table(items, clock="offset"):
    result = data.Table(len(items), clock)
    result.items = items
    result.valid = np.array([r.point.issue is None for r in items])
    result.donor = data.donors(items)
    return result


class PrefixSafety(unittest.TestCase):
    def test_landmark_has_no_offset_or_future_lexical_information(self):
        start = 40_000_000
        partner = floor.Word("p", "b", "before", start - 300_000, start)
        prior = floor.Word("s", "a", "yeah", start - 900_000, start - 600_000)
        unseen = floor.Word("q", "b", "secret", start - 20_000, start + 200_000)
        early = floor.Word("t", "a", "yeah", start, start + 160_000)
        later = replace(early, end=start + 1_200_000)
        following = floor.Word("x", "a", "new", start + 160_000, start + 270_000)

        def values(target, speech, extras):
            events = [prior, partner, speech, target, *extras]
            point = study.observe(target, events, 10_000, "landmark")
            return data.History(events).at(start, "a", point)

        short = values(early, unseen, [])
        long = values(later, replace(unseen, text="anything", end=start + 700_000), [following])
        self.assertEqual(short, long)
        self.assertNotEqual(short, values(early, replace(unseen, end=start + 70_000), []))
        self.assertEqual(len(short), data.CONTEXT)
        self.assertEqual(short[data.DURATION:data.DURATION + 4], [1, 0.3, 1, 0])
        self.assertEqual(short[-data.HASH_WIDTH:], data.history_hash(["yeah"], ["before"]))

    def test_speaker_history_excludes_stale_words_but_lexical_context_uses_last_eight(self):
        previous = [floor.Word(str(i), "a", f"w{i}", i * 120_000, i * 120_000 + 100_000) for i in range(11)]
        target = item("now", 40_000_000, speaker="a")
        values = data.History(previous).at(target.start, target.speaker, target.point)
        self.assertEqual(values[data.DURATION:data.DURATION + data.SPEAKER], [0, 0, 0, 1] * 2)
        self.assertEqual(values[-data.HASH_WIDTH:], data.history_hash([f"w{i}" for i in range(3, 11)], []))

    def test_prefix_only_reads_fully_contained_frames(self):
        row = item("row", 1_001_000)
        point = row.point
        frames = np.full((point.stop + 6, 42), np.nan, dtype="<f2")
        frames[point.first:point.stop] = 9
        fp = io.BytesIO(frames.tobytes())
        features = data.Table(1, "offset")
        features.add(row, data.History([]), fp, 0, "fit", {})
        self.assertEqual(fp.tell(), 2 * 42 * point.stop)
        np.testing.assert_array_equal(features.x[0, data.CONTEXT:data.CONTEXT + 42], np.full(42, 9))
        with self.assertRaises(ValueError):
            data.read_block(fp, 0, point.first, point.stop + 1, 42)

    def test_cached_alignment_requires_identical_ending_blocks_and_source(self):
        anchor = item("a", 1_000_000)
        end = anchor.point.stop
        clock = ("fit", anchor.meeting, end - 8, end, 13)
        self.assertEqual(data.aligned(anchor, "fit", clock), (3, 13, 15))
        for altered in (("evaluation", *clock[1:]), ("fit", "different", *clock[2:]),
                        ("fit", anchor.meeting, end - 12, end, 13),
                        ("fit", anchor.meeting, end - 7, end + 1, 13)):
            with self.assertRaises(ValueError):
                data.aligned(anchor, "fit", altered)

    def test_donor_requires_previous_valid_same_meeting_person_overlap_and_elapsed_bin(self):
        rows = [item(str(i), i * 1_000_000, **kwargs) for i, kwargs in enumerate((
            {}, {"meeting": "other"}, {"speaker": "b"}, {"elapsed": 280_000},
            {"overlap": True}, {"issue": "self_conflict"}, {"elapsed": 279_999}, {},
        ))]
        self.assertEqual(data.donors(rows).tolist(), [-1, -1, -1, -1, -1, -1, 0, 6])
        with self.assertRaises(ValueError):
            data.donors([rows[0], item("future", 200_000)])

    def test_masked_and_donor_inputs_touch_only_current_acoustic_columns(self):
        x = np.arange(4 * (data.POOL + 5), dtype=float).reshape(4, -1)
        old = x.copy()
        changed = model.intervene(x, np.array([-1, 0, -1, 1]))
        np.testing.assert_array_equal(changed[:, :5], x[:, :5])
        np.testing.assert_array_equal(changed[[1, 3], 5:], x[[0, 1], 5:])
        self.assertFalse(changed[[0, 2], 5:].any())
        self.assertFalse(model.intervene(x)[:, 5:].any())
        np.testing.assert_array_equal(x, old)
        with self.assertRaises(ValueError):
            model.intervene(x, np.array([1, 0, -1, 1]))

    def test_audio_channels_cover_all_four_moments_in_isolation(self):
        for name, channels in (("pitch", range(33, 38)), ("prosody", range(32, 42))):
            after = model.columns(name)[data.CONTEXT:]
            expected = [data.CONTEXT + k * 42 + c for k in range(4) for c in channels]
            self.assertEqual(after.tolist(), expected)
        self.assertEqual(len(model.columns("constant")), 0)
        self.assertFalse(set(model.columns("context")) & set(model.columns("acoustic_only")))
        self.assertFalse(set(model.columns("acoustic_only")) & set(model.columns(model.CACHED[1])))
        self.assertFalse(set(model.arms("landmark")) & set(model.CACHED))


class Estimation(unittest.TestCase):
    def test_team_equal_intercept_recovers_mean_prior_without_label_reweighting(self):
        teams = ["first"] * 9 + ["second"] * 3
        labels = np.array([0] * 9 + [0, 1, 1])
        mass = model.balance(teams)
        self.assertAlmostEqual(mass[:9].sum(), 0.5)
        x = np.ones((12, 1))
        w, _ = model.optimize(x, labels, mass, 2)
        self.assertAlmostEqual(model.softmax(x @ w)[0, 1], 1 / 3, places=6)

    def test_rotation_stays_inside_speaker_and_preserves_counts(self):
        rows = [item(key, i * 500_000, speaker=person) for i, (key, person) in enumerate(
            [("b", "a"), ("a", "b"), ("d", "a"), ("z", "z"), ("c", "a")]
        )]
        y = np.array([0, 1, 2, 0, 1])
        shifted = model.rotate(rows, np.arange(len(rows)), y)
        self.assertEqual(shifted.tolist(), [1, 1, 0, 0, 2])
        self.assertEqual(Counter(shifted), Counter(y))

    def test_calibration_changes_temperature_only_and_evaluation_is_rowwise(self):
        rows = [item(str(i), i * 500_000, role=study.ROLES[i % 2]) for i in range(12)]
        fitting = table(rows)
        calibration = table(rows)
        fitting.x[:, 0] = np.arange(12) % 2
        calibration.x[:, 0] = fitting.x[:, 0]
        first, _ = model.train(fitting, calibration, "duration", 2)
        calibration.x[:, 0] = 1 - calibration.x[:, 0]
        second, _ = model.train(fitting, calibration, "duration", 2)
        for name in ("mean", "scale", "weights"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertLess(first.temperature, second.temperature)
        original = first.design(calibration.x, [0])[0]
        calibration.x[1:] = 1e5
        np.testing.assert_array_equal(first.design(calibration.x, np.arange(12))[0], original)

    def test_zero_logits_temperature_tie_goes_to_lowest(self):
        head = model.Head(np.array([], int), np.array([]), np.array([]), np.zeros((1, 2)))
        info = head.calibrate(np.zeros((2, 2)), np.array([0, 1]), np.ones(2) / 2)
        self.assertEqual(info["temperature"], 0.60)
        self.assertAlmostEqual(info["uncalibrated_nll"], math.log(2))

    def test_known_rows_only_for_each_head_and_no_evaluation_fit(self):
        rows = [item(str(i), i * 400_000, role=role) for i, role in enumerate(
            [*study.ROLES, "missing", "ambiguous", "invalid_role"]
        )]
        values = table(rows)
        self.assertEqual(model.training_rows(values, "context", 2)[0].tolist(), [0, 1])
        self.assertEqual(model.training_rows(values, "context", 3)[0].tolist(), [0, 1, 2])
        with self.assertRaises(ValueError):
            model.training_rows(table([item("held", 0)]), "context", 2)
        with self.assertRaises(ValueError):
            model.predict(values, {})
        with self.assertRaises(ValueError):
            data.annotations(None, {"part": "evaluation"}, {}, scoring=False)
        with self.assertRaises(ValueError):
            data.annotations(None, {"part": "fit"}, {}, scoring=True)

    def test_failed_rows_preserved_while_fallback_losses_are_separate(self):
        y = np.array([0, 1, 1, 2, -1])
        z = np.zeros((5, 2))
        ok = np.array([True, False, True, True, True])
        metrics = score.classification(y, z, np.ones(5), ok, 8, reliability=True)
        self.assertEqual(metrics["confusion_last_column_failure"], [[1, 0, 0], [1, 0, 1]])
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertEqual(metrics["trigger_lower_bound"], 1 / 8)
        self.assertEqual(metrics["calibrated"]["n"], 2)
        self.assertEqual(metrics["calibrated_including_fallback"]["n"], 3)
        self.assertEqual(metrics["calibrated"]["brier"], 0.5)
        self.assertEqual(metrics["calibrated"]["bins_n_confidence_accuracy"][2], [2, 0.5, 0.5])

    def test_unobserved_class_and_empty_pairs_are_not_treated_as_zero(self):
        metrics = score.classification(np.array([0]), np.zeros((1, 2)), np.ones(1),
                                       np.ones(1, bool), 1, reliability=False)
        self.assertIsNone(metrics["balanced_accuracy"])
        self.assertIsNone(metrics["macro_f1"])
        matches = score.Matches([item("a", 0, role="other")], np.ones(1, bool))
        result, teams = matches.evaluate(np.zeros((1, 2)), np.ones(1, bool))
        self.assertIsNone(result["concordance"])
        self.assertIsNone(score.uncertainty(teams))

    def test_speaker_then_team_weighting_ties_and_failures(self):
        rows, margin, ok = [], [], []
        for i, (team, person, result, available) in enumerate((
            ("A", "p", 1, True), ("A", "p", 1, True), ("A", "q", 0, True),
            ("B", "r", 1, False), ("B", "r", -1, True),
        )):
            for k, role in enumerate(("assessment", "backchannel")):
                rows.append(item(f"{i}{k}", 2_000_000 * i + k * 500_000, speaker=person, team=team, role=role))
                margin.append([0, result if k == 0 else 0])
                ok.append(available or k == 1)
        matches = score.Matches(rows, np.ones(len(rows), bool))
        result, team = matches.evaluate(np.array(margin), np.array(ok))
        self.assertEqual(team.tolist(), [0.75, 0])
        self.assertEqual(result["concordance"], 0.375)
        self.assertEqual(result["failed_pairs"], 1)
        self.assertEqual(result["both_correct"], 0.25)
        self.assertEqual([result[k] for k in ("wins", "ties", "reversals")], [2, 1, 1])

    def test_exact_sign_flips_and_leave_one_team_out(self):
        self.assertEqual(score.uncertainty([1.0] * 7)["two_sided_sign_flip"], 2 / 128)
        zeros = score.uncertainty([0.0, 0.0])
        self.assertEqual(zeros["team_bootstrap_95"], [0, 0])
        self.assertEqual(zeros["two_sided_sign_flip"], 1)
        info = score.uncertainty([0.2, -0.1])
        np.testing.assert_allclose(info["leave_one_team_out"], [-0.1, 0.2])


def xml(parts):
    return '<root xmlns:nite="http://nite.sourceforge.net/">' + "".join(parts) + "</root>"


def token(key, start, end, text):
    return f'<w nite:id="{key}" starttime="{start:.3f}" endtime="{end:.3f}">{text}</w>'


def fixture(root):
    random = np.random.default_rng(729)
    facts, rows, windows, provenance = {}, [], [], {}
    ticks = 0
    with ZipFile(root / "artificial.zip", "x") as source:
        for part in floor.PARTS:
            n = 20 if part == "fit" else 14
            row = {"part": part, "split": "validation" if part == "evaluation" else "train",
                   "speakers": {"A": part + "-a", "B": part + "-b"}, "team": part,
                   "meeting": part, "ticks": (n + 2) * 15, "samples": (n + 2) * 16_000}
            rows.append(row)
            acting, prior, labels = [], [], []
            roles = []
            for i in range(n):
                key = f"{part}-{i}"
                start = i + 1
                length = 100_000 if i == n - 2 else 320_000
                acting.append(token(key, start, start + length / 1e6, "Yeah"))
                prior.append(token(f"{key}-before", start - 0.3, start + (i % 2) * 0.02, "something"))
                if i == n - 1:
                    acting.append(token(key + "-conflict", start + 0.03, start + 0.09, "also"))
                if i == n - 2:
                    roles.append("missing")
                    continue
                word = floor.Word(key, part + "-a", "yeah", start * floor.CLOCK, start * floor.CLOCK + length)
                windows.append(floor.line(floor.window(row, word)))
                ticks += (word.span[1] - word.span[0]) // 4
                code = (1, 9, 5)[i % 3]
                roles.append(study.ROLES[i % 3])
                labels.append(f'<d nite:id="{key}-da"><nite:pointer role="da-aspect" href="#id(ami_da_{code})"/>'
                              f'<nite:child href="#id({key})"/></d>')
            for side, words, acts in (("A", acting, labels), ("B", prior, [])):
                source.writestr(f"words/{part}.{side}.words.xml", xml(words))
                source.writestr(f"dialogueActs/{part}.{side}.dialog-act.xml", xml(acts))
            path = root / f"{part}.npy"
            np.save(path, random.normal(size=(4 * row["ticks"], 42)).astype("<f2"))
            provenance[part] = floor.digest(path)
            counts = {"guided_usable": n - 2}
            for clock in study.CLOCKS:
                admitted = [r for r in roles if r != "missing" or clock != "landmark"]
                counts[clock + "_anchors"] = len(admitted)
                counts[clock + "_usable"] = len(admitted) - 1
                if part == "fit":
                    counts.update({clock + "_fit_" + role: count for role, count in Counter(admitted).items()})
            facts[part] = {"counts": counts}
    index = root / "windows.jsonl"
    index.write_text("".join(windows))
    guide = root / "guide.npy"
    np.save(guide, random.normal(size=(ticks, 320)).astype("<f2"))
    export = root / "guide.json"
    export.write_text(floor.line({
        "windows_sha256": floor.digest(index), "features_sha256": floor.digest(guide),
        "width": 320, "rows": len(windows), "ticks": ticks,
        "frame_archive_sha256": hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest(),
    }))
    spec = {"sources": {"offset_export": floor.digest(export)},
            "analysis": {"initial_arms": model.ARMS, "ridge": model.RIDGE}}
    return spec, facts, rows


class Custody(unittest.TestCase):
    def test_only_the_pinned_sleeping_remote_parent_has_a_separate_budget(self):
        state = dict(initial=True, available=8, pressure=1, peak=50, cap=180, growth=0, outs=0, seconds=15)
        self.assertEqual(runner.guard.stop(**state), "headroom")
        self.assertIsNone(runner.guard.stop(**state, synthetic_allowance=True))
        for cap in (100, 120, 200, 380):
            self.assertEqual(runner.guard.stop(**(state | {"cap": cap}), synthetic_allowance=True), "headroom")
        for changes in ({"available": 7.99}, {"initial": False, "available": 6.99}):
            self.assertEqual(runner.guard.stop(**(state | changes), synthetic_allowance=True), "headroom")
        group = []
        rows = ["1 0 1 S 0.0 50 init"]
        for pid, parent, rss in ((812, 1, 390 * 1024), (813, 812, 90)):
            command = f"python scripts.remote_{pid}"
            group.append([pid, parent, 812, "python", hashlib.sha256(command.encode()).hexdigest()])
            rows.append(f"{pid} {parent} 812 S 0.0 {rss} {command}")
        policy = {"meetings_helpers": [], "remote_groups": [group],
                  "remote_parent": {"identity": group[0], "maximum_mib": 390}}
        listing = "\n".join(rows)
        with patch.object(runner.os, "getpid", return_value=501):
            self.assertEqual(runner.guard.audit_host(listing, policy)["remote_parent_kib"], 390 * 1024)
            self.assertEqual(runner.guard.audit_host(rows[0], policy)["remote_parent_kib"], 0)
            for change in (
                listing.replace("399360", "399361"), listing.replace(" 90 ", " 102400 "),
                listing.replace("0.0 399360", "0.1 399360"), listing.replace(" S ", " R "),
                listing.replace("remote_812", "different"), "\n".join(rows[:2]),
            ):
                with self.assertRaises(ValueError):
                    runner.guard.audit_host(change, policy)

    def test_proof_must_match_stage_frozen_sources_and_prior_resource_safety(self):
        current = {"freeze": "123", "sources": {"value": "pin"}}
        receipt = {**current, "pressure": 1, "peak_mib": 70, "growth_mib": 0, "swapouts": 0,
                   "ok": True, "stage": "checks", "result": {"passed": 40}}
        path = runner.DIRECTORY / "checks.json"
        with patch.object(runner, "committed", return_value={str(path): "digest"}):
            for change in ({"freeze": "other"}, {"sources": {}}, {"ok": False}, {"stage": "seal"},
                           {"growth_mib": 1}, {"swapouts": 1}, {"peak_mib": 180}, {"pressure": 2}):
                with patch.object(Path, "read_bytes", return_value=floor.line(receipt | change).encode()):
                    with self.assertRaises(ValueError):
                        runner.previous("commit", "checks", current)

    def test_seal_and_score_synthetic_archive_keep_references_closed_until_all_predictions_verified(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            inventory = fixture(root)
            stack.enter_context(patch.multiple(floor, ARCHIVE=root / "artificial.zip", INDEX=root / "windows.jsonl",
                                               frame_path=lambda name: root / f"{name}.npy"))
            stack.enter_context(patch.multiple(data, GUIDE=root / "guide.npy", EXPORT=root / "guide.json",
                                               inventory=lambda **kwargs: inventory))
            stack.enter_context(patch.multiple(packet, PARAMETERS=root / "params.npz", PREDICTIONS=root / "scores.npz"))
            reads = []
            old = ZipFile.read

            def record(source, name, *args, **kwargs):
                if str(name).startswith("dialogueActs/evaluation"):
                    reads.append(name)
                return old(source, name, *args, **kwargs)

            stack.enter_context(patch.object(ZipFile, "read", record))
            sealed = packet.seal()
            self.assertEqual(reads, [])
            self.assertEqual(sealed["labels_opened"], ["fit", "calibration"])
            self.assertEqual(sealed["pca_fit_ticks"], 54)
            self.assertEqual(sealed["evaluation"]["offset"]["matched"], 12)
            self.assertEqual(sealed["evaluation"]["landmark"]["n"], 13)
            with self.assertRaises(FileExistsError):
                packet.save_new(packet.PREDICTIONS, {})
            with self.assertRaises(ValueError):
                packet.score(sealed | {"parameters_sha256": "wrong"})
            with self.assertRaises(ValueError):
                packet.score(sealed | {"evaluation": {}})
            with np.load(packet.PREDICTIONS, allow_pickle=False) as stored:
                scores = dict(stored)
            frozen = packet.PREDICTIONS.read_bytes()
            original = scores["landmark_keys"]
            for changes in ({"landmark_keys": original[::-1]},
                            {"trim_donor": np.zeros(13, int)},
                            {"offset_context_2": np.full((14, 2), np.nan)},
                            {"extra": np.array([0])}):
                np.savez(packet.PREDICTIONS, **(scores | changes))
                with self.assertRaises(ValueError):
                    packet.score(sealed | {"predictions_sha256": floor.digest(packet.PREDICTIONS)})
            self.assertEqual(reads, [])
            packet.PREDICTIONS.write_bytes(frozen)
            result = packet.score(sealed)
            self.assertEqual(len(reads), 2)
            self.assertEqual(result["offset"]["support"]["valid"], 13)
            self.assertEqual(result["offset"]["all"]["labels"]["missing"], 1)
            self.assertEqual(result["landmark"]["censored"], 1)
            self.assertEqual(result["landmark"]["all"]["arms"]["combined"]["3"]["trigger_n"], 14)
            self.assertEqual(result["offset"]["all"]["arms"]["combined"]["2"]["failures_known"], 1)
            self.assertEqual(result["offset"]["strata"]["matched_cache"]["arms"][model.CACHED[0]]["2"]["n"], 12)
            for clock in study.CLOCKS:
                self.assertEqual(set(result[clock]["all"]["arms"]), set(model.arms(clock)))
            self.assertIn("primary", floor.line({"primary": result}))
