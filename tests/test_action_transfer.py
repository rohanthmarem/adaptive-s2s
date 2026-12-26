import io
import sys
import unittest
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from action_transfer_icsi import (
    Censor,
    Reference,
    Span,
    choose,
    covered_ms,
    read_meeting,
    speech_outcome,
    word_indices,
)


def archive(words, segments, acts):
    data = io.BytesIO()
    with ZipFile(data, "w") as f:
        for folder, suffix, body in [
            ("Words", "words", words),
            ("Segments", "segs", segments),
            ("DialogueActs", "dialogue-acts", acts),
        ]:
            f.writestr(
                f"ICSIplus/{folder}/Exa001.A.{suffix}.xml",
                f'<root xmlns:nite="http://nite.sourceforge.net/">{body}</root>',
            )
        f.writestr(
            "transcripts/Exa001.mrt",
            '<Meeting><Channel Name="chan1" AudioFile="chan1.sph"/><Participant Name="x" Channel="chan1"/><Transcript Skip="true"/></Meeting>',
        )
    return ZipFile(data)


def linked(kind, ref, attrs):
    return f'<{kind} participant="x" {attrs}><nite:child href="Exa001.A.words.xml#{ref}"/></{kind}>'


class References(unittest.TestCase):
    def test_ranges_require_exact_file_ids_and_forward_order(self):
        refs = {"x,001": 0, "y": 1, "z": 2}

        def parse(target):
            el = ET.fromstring(
                f'<node xmlns:nite="http://nite.sourceforge.net/"><nite:child href="{target}"/></node>'
            )
            return list(word_indices(el, "A.xml", refs))

        self.assertEqual(parse("A.xml#id(x,001)..id(z)"), [0, 1, 2])
        for bad in ["B.xml#id(x,001)", "A.xml#id(y)..id(x,001)", "A.xml#id(w)", "A.xml#id(z)garbage"]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_untimed_words_vocalizations_duplicate_acts_and_channel_mismatch(self):
        words = (
            '<w nite:id="a" starttime="0.3" endtime="0.5" c="W">Yeah</w>'
            '<w nite:id="b" starttime="0.6" c="W">oh</w>'
            '<vocalsound nite:id="c"/>'
            '<w nite:id="d" starttime="1.1" endtime="1.3" c="W">mm</w>'
            '<w nite:id="e" starttime="1.7" endtime="1.9" c="W">right</w>'
        )
        segment = linked("segment", "id(a)..id(e)", 'starttime="0" endtime="2"')
        acts = (
            linked("dialogueact", "id(a)..id(d)", 'channel="c1" type="b"')
            + linked("dialogueact", "id(d)", 'channel="c1" type="s"')
            + linked("dialogueact", "id(e)", 'channel="c2" type="b"')
        )
        stats = Counter()
        with archive(words, segment, acts) as arc:
            ref = read_meeting(arc, arc, "Exa001", stats)
        self.assertEqual([(x.word, x.act) for x in ref.cues], [("yeah", "b")])
        self.assertEqual(ref.channel, {"x": "chan1.sph"})
        self.assertEqual(stats["duplicate_act_links"], 1)
        self.assertEqual(stats["invalid_act_channels"], 1)
        self.assertTrue(any(x.uncertain for x in ref.between(700, 850)))
        self.assertEqual(choose(ref, ref.cues[0], 724, 2500).reason, Censor.UNCERTAIN)

    def test_future_audio_is_union_not_sum_and_does_not_relabel_prefix(self):
        cue = Span(300, 500, "x", "yeah", "b")
        waiting = Reference([cue, Span(724, 855, "x"), Span(800, 884, "x")], {})
        release = Reference([cue, Span(900, 1200, "y")], {})
        a = choose(waiting, cue, 724, 2000)
        b = choose(release, cue, 724, 2000)
        self.assertEqual((a.own_ms, b.own_ms), (160, 0))
        self.assertEqual((a.target, b.target), (1, 0))
        self.assertEqual((a.strict_shift, b.strict_shift), (1, 0))
        self.assertEqual((a.manual_contrast, b.manual_contrast), (None, 0))
        self.assertEqual(covered_ms([(710, 820), (780, 879), (850, 900)], 724, 884), 160)
        self.assertIsNone(speech_outcome(159))

    def test_overlap_timing_and_censoring(self):
        cue = Span(500, 750, "x", "oh", "s")
        for other, reason in [
            (Span(200, 279, "x"), Censor.PRIOR),
            (Span(520, 620, "y"), Censor.COMPETING),
            (Span(750, 810, "y"), Censor.OTHER_GAP),
            (Span(900, 1010, "x"), Censor.OWN_GAP),
            (Span(1100, 1400, "x", uncertain=True), Censor.UNCERTAIN),
        ]:
            self.assertEqual(choose(Reference([cue, other], {}), cue, 974, 2000).reason, reason)
        ref = Reference([cue, Span(520, 620, "y"), Span(885, 1020, "y")], {})
        self.assertEqual(choose(ref, cue, 974, 2000, isolated=True).target, 0)
        self.assertEqual(choose(ref, cue, 974, 1613).reason, Censor.TRUNCATED)

    def test_competing_future_never_counts_as_clean_shift(self):
        cue = Span(500, 750, "x", "oh", "s")
        for future in [
            [Span(1000, 1300, "x"), Span(1100, 1350, "z")],
            [Span(1000, 1300, "y"), Span(1300, 1500, "z")],
        ]:
            outcome = choose(Reference([cue, *future], {}), cue, 974, 2000)
            self.assertIsNone(outcome.strict_shift)
            self.assertIsNotNone(outcome.target)


class Streams(unittest.TestCase):
    def test_hysteresis_exactly_seven_quiet_frames_and_minimum_duration(self):
        from action_transfer_stream import events

        levels = bytes([100, 70, 70, 70] + [0] * 6 + [90] + [0] * 20 + [199] * 3 + [0] * 7)
        rows = list(events(levels, None))
        self.assertEqual([(r.cut, r.burst) for r in rows], [(352, 128)])
        levels = bytes([100, 70, 70, 70] + [0] * 6 + [100] + [0] * 7)
        self.assertEqual([(r.cut, r.burst) for r in events(levels, None)], [(576, 352)])
        self.assertFalse(list(events(bytes([199] * 6 + [0] * 6), None)))

    def test_causal_branches_see_only_prefix_and_independent_audio(self):
        from action_transfer_stream import Branches, capture, events

        seen = []
        tick = bytes([1]) * 1024

        def detect(frame):
            seen.append(frame[0])
            return float(frame[0] > 0)

        def transcription(pcm):
            self.assertEqual(len(seen), 11)
            self.assertEqual(pcm[-7 * 1024 :], bytes(7 * 1024))
            return "partial"

        def cue(pcm):
            self.assertEqual(len(pcm), 10 * 1024)
            self.assertEqual(pcm[-4096:], tick * 4)
            return -0.25

        heads = Branches(
            transcription,
            lambda t: 1 if t == "partial" else 0,
            lambda x: sum(x),
            lambda x: max(x),
            lambda t, x: 0.5,
            cue,
        )
        levels, pred = capture([tick] * 4 + [bytes(1024)] * 7 + [bytes([127]) * 1024], detect, heads)
        self.assertEqual(pred, [[352, 1, 4, 200, 0.5, -0.25]])
        self.assertEqual(len(list(events(levels, pred))), 1)
        for invalid in [[], pred + pred, [[351, *pred[0][1:]]], [[352, 0, 1, 2, float("nan"), 3]]]:
            with self.assertRaises(ValueError):
                list(events(levels, invalid))

    def test_invalid_detector_and_frame(self):
        from action_transfer_stream import capture

        for level in [float("nan"), 1.1, -0.1]:
            with self.assertRaises(ValueError):
                capture([bytes(1024)], lambda frame, value=level: value)
        with self.assertRaises(ValueError):
            capture([bytes(1000)], lambda frame: 0)

    def test_pcm_replay_binds_audio_and_rejects_missing_or_reordered_data(self):
        import hashlib
        import wave

        from action_transfer_stream import fixed_rms, read_seal, seal

        audio = io.BytesIO()
        with wave.open(audio, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(b"\x00\x10" * 2048 + bytes(7 * 1024 + 2))
        data = audio.getvalue()
        meta = {"Exa001": {"samples": 5633, "sha256": hashlib.sha256(data).hexdigest()}}
        output = io.BytesIO()

        def stream(_):
            return io.BytesIO(data)

        sha = seal(output, meta, stream, lambda: (fixed_rms, None), "fixed_rms")
        sessions = list(read_seal(output, meta, sha, "fixed_rms"))
        self.assertEqual(sessions[0][1][0].cut, 352)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            list(read_seal(output, meta, "a" * 64, "fixed_rms"))
        with self.assertRaises(ValueError):
            list(read_seal(output, meta, sha, "other"))
        with self.assertRaises(ValueError):
            seal(io.BytesIO(), meta, lambda _: io.BytesIO(data[:-1]), lambda: (fixed_rms, None), "fixed_rms")
        corrupt = output.getvalue() + output.getvalue().split(b"\n", 1)[-1]
        with self.assertRaises(ValueError):
            list(read_seal(io.BytesIO(corrupt), meta, hashlib.sha256(corrupt).hexdigest(), "fixed_rms"))


class Scoring(unittest.TestCase):
    @staticmethod
    def sample(actor, word, duration, target, gap=224, base=0.0, delta=0.0, meeting="Exa001"):
        from action_transfer import Observation
        from action_transfer_icsi import Outcome
        from action_transfer_stream import Event

        cue = Span(1000, 1000 + duration, actor, word, "s" if target else "b")
        result = Outcome(None, 250 * target, 0, target, target, target)
        return Observation(
            meeting, cue, result, Event(cue.end + gap, duration, 7, 300, (0.0, 0.0, 0.0, base, delta))
        )

    def test_same_person_recording_exact_word_without_reuse_or_distant_duration(self):
        from action_transfer import contrast_pairs

        rows = [self.sample("x", "yeah", d, t) for d, t in [(300, 1), (380, 0), (390, 0), (480, 1)]]
        rows.extend(
            [
                self.sample("y", "yeah", 480, 0),
                self.sample("x", "yes", 480, 0),
                self.sample("x", "yeah", 480, 0, meeting="Exa002"),
                self.sample("x", "yeah", 480, 0, gap=260),
            ]
        )
        self.assertEqual(contrast_pairs(rows, "target"), [(rows[0], rows[1])])

    def test_null_averages_identity_and_swap_without_flipping_all_pairs(self):
        from action_transfer import analyze

        rows = [self.sample("x", "yeah", 300, 1, delta=1), self.sample("x", "yeah", 300, 0, delta=-1)]
        result = analyze(rows, "target")
        arms = result["matched"]
        self.assertEqual(arms["natural"]["rank"], 1.0)
        self.assertEqual(arms["text_timing"]["rank"], 0.5)
        self.assertEqual(arms["shuffled"]["rank"], 0.5)
        self.assertEqual(arms["shuffled"]["both_correct"], 0.5)
        self.assertEqual(arms["always_wait"]["extra_hold_ms_per_release"], 640)
        self.assertEqual(arms["always_release"]["early_cut_rate"], 1.0)
        self.assertEqual(result["population"]["natural"]["auc"], 1.0)
        self.assertIsNone(result["natural_minus_shuffle"]["participant"]["jackknife_se"])

    def test_shuffling_leaves_context_and_timing_intact(self):
        from action_transfer import analyze

        rows = [
            self.sample("x", "yeah", 300 + i, t, base=4 * t - 2.0, delta=0.25 * t)
            for i, t in enumerate((0, 1))
        ]
        rows += [self.sample("y", "mm", 240 + i, t, delta=2 * t - 1) for i, t in enumerate((1, 0))]
        report = analyze(rows, "target")
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(report["matched"]["shuffled"]["rank"], 0.75)
        self.assertEqual(report["natural_minus_shuffle"]["participant"]["jackknife_se"], 0.25)
        self.assertEqual(analyze(rows[:1], "target")["pairs"], 0)
        self.assertIsNone(analyze(rows[:1], "target")["population"]["natural"]["auc"])

    def test_gate_keeps_target_neutral_coverage_and_actual_horizon(self):
        from action_transfer import collect
        from action_transfer_stream import Event

        cue = Span(500, 800, "x", "right", "s")
        ref = Reference([cue, Span(1070, 1420, "x")], {})
        for when, matched in [(960, True), (1088, False), (1111, False)]:
            counts = Counter()
            rows = collect("Exa001", ref, 2500, counts, [Event(when, 320, 5, 270)])
            self.assertEqual(bool(rows), matched)
            if matched:
                self.assertEqual(rows[0].result.target, 1)
                self.assertEqual(rows[0].gap, 160)
        counts = Counter()
        self.assertEqual(collect("Exa001", ref, 2500, counts, []), [])
        self.assertEqual(counts["no_gate_near_end"], 1)


class Online(unittest.TestCase):
    def test_reset_and_real_time_action_with_no_fixed_gate_override(self):
        from action_transfer_stream import HISTORY, Branches, StreamingEndpoint

        seen = []

        def text(pcm):
            seen.append(len(pcm))
            return ""

        speech = bytes([1]) * 1024
        quiet = bytes(1024)
        heads = Branches(
            text, lambda t: 0.0, lambda b: 0.0, lambda v: 0.0, lambda t, v: -1.0, lambda pcm: 2.0
        )
        online = StreamingEndpoint(lambda pcm: float(bool(pcm[0])), heads)
        for _ in range(HISTORY + 50):
            self.assertIsNone(online.push(speech))
        for _ in range(6):
            self.assertIsNone(online.push(quiet))
        event = online.push(quiet)
        self.assertTrue(event.wait)
        self.assertEqual(event.cut, (HISTORY + 57) * 32)
        self.assertEqual(seen, [HISTORY * 1024])
        self.assertIsNone(online.push(quiet))
        neutral = StreamingEndpoint(lambda pcm: float(bool(pcm[0])))
        for pcm in [speech] * 4 + [quiet] * 7:
            result = neutral.push(pcm)
        self.assertIsNone(result.wait)

    def test_holdout_roster_must_be_sealed_and_mixture_disjoint(self):
        import hashlib

        from action_transfer import PILOT, check_manifest, evaluate
        from action_transfer_icsi import SPEC

        names = SPEC["split"]["held_meetings"]
        manifest = {m: {"samples": 5000, "sha256": hashlib.sha256(m.encode()).hexdigest()} for m in names}
        self.assertEqual((len(PILOT), len(names)), (36, 39))
        self.assertFalse(set(names) & set(PILOT))
        check_manifest(manifest, True)
        with self.assertRaisesRegex(ValueError, "No inventory"):
            evaluate(manifest, held=True)
        with self.assertRaisesRegex(ValueError, "No inventory"):
            evaluate(manifest, io.BytesIO(), system="fixed_rms", held=True)
        with self.assertRaises(ValueError):
            check_manifest(manifest | PILOT, True)
        manifest[names[0]] = next(iter(PILOT.values()))
        with self.assertRaises(ValueError):
            check_manifest(manifest, True)


class FrozenJoin(unittest.TestCase):
    def test_stream_to_aggregate_without_reference_in_capture(self):
        import hashlib
        import json
        import wave
        from unittest.mock import patch

        import action_transfer as scorer
        from action_transfer_stream import Branches, seal

        words = (
            '<w nite:id="a" starttime="0.32" endtime="0.512" c="W">yeah</w>'
            '<w nite:id="b" starttime="0.864" endtime="1.152" c="W">privateword</w>'
            '<w nite:id="c" starttime="1.92" endtime="2.112" c="W">yeah</w>'
        )
        segment = linked("segment", "id(a)..id(c)", 'starttime="0.32" endtime="2.112"')
        acts = linked("dialogueact", "id(a)..id(b)", 'channel="c1" type="s"') + linked(
            "dialogueact", "id(c)", 'channel="c1" type="b"'
        )

        def fixture(_path, _hash):
            with archive(words, segment, acts) as file:
                return io.BytesIO(file.fp.getvalue())

        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            for step in range(100):
                value = 1 if 10 <= step < 16 or 27 <= step < 36 else -1 if 60 <= step < 66 else 0
                wav.writeframesraw(value.to_bytes(2, "little", signed=True) * 512)
        data = audio.getvalue()
        manifest = {"Exa001": {"samples": 51200, "sha256": hashlib.sha256(data).hexdigest()}}

        def branch():
            heads = Branches(
                lambda pcm: "opaque",
                lambda x: 0,
                lambda x: 0,
                lambda x: 0,
                lambda t, b: 0,
                lambda pcm: int.from_bytes(pcm[-2:], "little", signed=True),
            )
            return lambda frame: float(bool(frame[0])), heads

        output = io.BytesIO()
        system = "f" * 64
        with (
            patch.object(scorer, "PILOT", manifest),
            patch.object(scorer, "checked", side_effect=fixture) as load,
        ):
            sha = seal(output, manifest, lambda name: io.BytesIO(data), branch, system)
            self.assertNotIn(b"opaque", output.getvalue())
            with self.assertRaises(ValueError):
                scorer.evaluate(manifest, output, "0" * 64, system)
            load.assert_not_called()
            report = scorer.evaluate(manifest, output, sha, system)
        self.assertNotIn("privateword", json.dumps(report))
        self.assertEqual(report["coverage"]["stream"]["all_gate_events"], 3)
        matched = report["views"]["stream"]["manual_contrast"]
        self.assertEqual(matched["pairs"], 1)
        self.assertEqual(matched["matched"]["natural"]["both_correct"], 1.0)
        self.assertEqual(matched["matched"]["shuffled"]["both_correct"], 0.5)


class Sensitivity(unittest.TestCase):
    def test_background_uses_past_only_and_restores_turn_scale(self):
        from action_transfer_sensitivity import RollingRms
        from action_transfer_stream import HISTORY

        low, high = RollingRms(), RollingRms()
        for _ in range(HISTORY):
            low.level(-60)
            high.level(-50)
        self.assertAlmostEqual(low.level(-50), 0.5)
        self.assertAlmostEqual(high.level(-40), 0.5)
        self.assertLessEqual(len(low.ordered), HISTORY)
        self.assertEqual(low.level(-90), 0.0)
        self.assertEqual(high.level(-10), 1.0)

    def test_clean_token_excludes_previous_neighbors_and_unaligned_bursts(self):
        from action_transfer_sensitivity import uncontaminated

        item = Scoring.sample("actor", "yeah", 120, 0)
        self.assertTrue(uncontaminated(Reference([item.cue], {}), item))
        contaminated = Reference([item.cue, Span(830, 980, "y")], {})
        self.assertFalse(uncontaminated(contaminated, item))
        from dataclasses import replace

        long_burst = replace(item, event=replace(item.event, burst=800))
        self.assertFalse(uncontaminated(Reference([item.cue], {}), long_burst))


class Microphones(unittest.TestCase):
    def test_leakage_distinguishes_other_people_from_unknown_activity(self):
        from action_transfer_microphone import leakage
        from action_transfer_stream import Event

        counts = Counter()
        reference = Reference(
            [
                Span(0, 160, "y"),
                Span(400, 500, "y"),
                Span(810, 1050, "x"),
                Span(1210, 1440, "x"),
                Span(1260, 1390, "y"),
                Span(1630, 1900, "x", uncertain=True),
            ],
            {},
        )
        decisions = [Event(544 + 400 * i, 160, 0, 0) for i in range(6)]
        leakage(reference, "x", decisions, counts)
        self.assertEqual(
            dict(counts),
            {"other_only_ge160": 1, "other_only": 2, "own_only": 1, "both": 1, "uncertain": 1, "neither": 1},
        )

    def test_sphere_metadata_and_decoded_sample_count(self):
        from unittest.mock import patch

        from action_transfer_microphone import decode, inspect_header

        header = (
            b"NIST_1A\n   1024\nchannel_count -i 1\nsample_count -i 513\nsample_rate -i 16000\n"
            b"sample_n_bytes -i 2\nsample_coding -s26 pcm,embedded-shorten-v2.00\nend_head\n"
        )
        self.assertEqual(inspect_header(header), 513)
        with self.assertRaises(ValueError):
            inspect_header(header.replace(b"16000", b"8000"))
        with patch("action_transfer_microphone.subprocess.Popen") as call:
            proc = call.return_value.__enter__.return_value
            proc.wait.return_value = 0
            proc.stdout = io.BytesIO(bytes(1026))
            self.assertEqual(decode("dummy", 513, lambda pid: None), bytes([0]))
            proc.stdout = io.BytesIO(bytes(1024))
            with self.assertRaises(ValueError):
                decode("dummy", 513, lambda pid: None)
