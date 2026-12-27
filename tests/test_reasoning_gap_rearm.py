import io
import random
import struct
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from reasoning_gap_data import ACTIONS, CLOCK
from reasoning_gap_rearm import EXTRA, TICK, WATCH, Rearm, simulate
from reasoning_gap_rearm_data import generate, numbers
from reasoning_gap_rearm_reference import Reference, Word, words
from reasoning_gap_rearm_score import (
    Fate,
    assess,
    footprint,
    paired,
    tails,
    transitions,
)
from reasoning_gap_trigger import Candidate, stream, track


def decisions(p, value=31):
    events = track(p)[0]
    return {k: {e.stop: value for e in events} for k in (18, 19)}


def releases(data, mode):
    return data["gamma18_" + mode]["endpoints"]


class RearmingTests(unittest.TestCase):
    def test_subthreshold_voice_delays_only_an_unqualified_timer(self):
        start = [1] * 5 + [0] * 8 + [1]
        for offset, lag in ((0, 0), (32, 32), (90, EXTRA)):
            quiet = [0.0] * (WATCH + EXTRA)
            if offset:
                quiet[offset - 1] = 0.4
            p = start + quiet
            data = simulate(p, decisions(p))
            self.assertEqual(releases(data, "soft"), [[14, 14 + WATCH + lag]])
            self.assertEqual(releases(data, "live"), [[14, 14 + WATCH]])
        ordinary = [1] * 6 + [0] * 8 + [0.4] * 24
        result = simulate(ordinary, decisions(ordinary))
        self.assertEqual(releases(result, "soft"), [[6, 37]])

    def test_cancelled_turn_cannot_implicitly_authorize_a_deadline(self):
        p = [1] * 5 + [0] * 8 + [1] * 2 + [0] * (WATCH + EXTRA)
        data = simulate(p, decisions(p))
        self.assertEqual(releases(data, "live"), [[15, 15 + WATCH]])
        self.assertEqual(releases(data, "fresh"), [])
        self.assertEqual(releases(data, "bounded"), [[15, 15 + WATCH + EXTRA]])
        self.assertEqual(
            data["gamma18_fresh"]["unqualified_timeouts"], [[15, 15 + WATCH]]
        )

    def test_orphaned_fragments_do_not_add_up_to_a_response(self):
        p = [1] * 3 + [0] * 7 + [1] + [0] * 104
        data = simulate(p, decisions(p))
        self.assertEqual(releases(data, "live"), [[11, 106]])
        self.assertEqual(releases(data, "fresh"), [])
        self.assertEqual(releases(data, "bounded"), [])
        self.assertEqual(len(track(p)[0]), 0)

    def test_requalify_after_review_uses_new_voice_only(self):
        p = [1] * 5 + [0] * 8 + [1] + [0] * 100 + [1] * 4 + [0] * 25
        data = simulate(p, decisions(p, 19))
        self.assertEqual(releases(data, "live"), [[14, 109], [118, 137]])
        self.assertEqual(releases(data, "fresh"), [[118, 137]])
        self.assertEqual(releases(data, "bounded"), [[118, 137]])

    def test_real_worker_loss_keeps_the_qualified_watchdog(self):
        p = [1] * 5 + [0] * 96
        data = simulate(p, decisions(p, None))
        for v in data.values():
            self.assertEqual(v["endpoints"], [[5, 5 + WATCH]])
            self.assertEqual(v["qualified_recoveries"], [[5, 5 + WATCH]])
            self.assertFalse(v["unqualified_timeouts"])

    def test_new_voice_has_priority_over_recovery_at_exact_tick(self):
        p = [1] * 5 + [0] * (WATCH - 1) + [1] * 4 + [0] * 96
        data = simulate(p, decisions(p, None))
        for v in data.values():
            self.assertEqual(v["endpoints"], [[103, 198]])

    def test_invalid_and_stale_qualifications(self):
        gate = Rearm("fresh")
        with self.assertRaises(ValueError):
            gate.qualify(Candidate(0, 3, 3, 0), 7)
        with self.assertRaises(ValueError):
            gate.qualify(Candidate(0, 4, 4, 0), 8)
        gate.qualify(Candidate(15, 20, 5, 10), 11)
        self.assertFalse(gate.qualify(Candidate(0, 4, 4, 0), 7))
        self.assertAlmostEqual(gate.deadline(20 * TICK, 27 * TICK), 31 * TICK)
        self.assertIsNone(gate.deadline(24 * TICK, 31 * TICK))
        for now in (0.1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                gate.deadline(20 * TICK, now)

    def test_no_early_or_repeated_review(self):
        gate = Rearm("fresh")
        self.assertIsNone(gate.deadline(2 * TICK, (WATCH + 1) * TICK))
        self.assertEqual(gate.reviews, [])
        for _ in range(2):
            self.assertIsNone(gate.deadline(2 * TICK, (WATCH + 2) * TICK))
        self.assertEqual(gate.reviews, [[2, WATCH + 2]])

    def test_repeated_qualified_recovery_query_is_idempotent(self):
        gate = Rearm("fresh")
        gate.qualify(Candidate(0, 4, 4, 0), None)
        now = (WATCH + 4) * TICK
        for _ in range(2):
            self.assertEqual(gate.deadline(4 * TICK, now), now)
        self.assertEqual(gate.recoveries, [[4, WATCH + 4]])

    def test_prefix_invariance_and_exact_original_gate(self):
        rng = random.Random(179)
        for _ in range(20):
            p = []
            for _ in range(10):
                p += [
                    rng.choice((0.1, 0.36, 0.51, 0.9))
                    for _ in range(rng.randint(2, 12))
                ]
                p += [0.0] * rng.randint(2, 125)
            events, limits, _ = track(p)
            waits = {k: [rng.choice(ACTIONS) for e in events] for k in (18, 19)}
            all_data = generate(p, events, limits, waits)["controllers"]
            for k in (18, 19):
                schedule = {e.stop: v for e, v in zip(events, waits[k], strict=True)}
                actual = [v for _, v in all_data[f"gamma{k}_fresh"]["endpoints"]]
                self.assertEqual(
                    actual, list(stream(p, lambda e, lookup=schedule: lookup[e.stop]))
                )
            stop = rng.randint(1, len(p))
            prior = p[:stop]
            appearances, spans, _ = track(prior)
            first = generate(
                prior,
                appearances,
                spans,
                {k: v[: len(appearances)] for k, v in waits.items()},
            )["controllers"]
            for name, data in all_data.items():
                for field in data:
                    self.assertEqual(
                        [x for x in data[field] if x[1] <= stop], first[name][field]
                    )

    def test_corrupt_timestamps_block_transfer(self):
        p = [1] * 4 + [0] * 19
        with self.assertRaisesRegex(ValueError, "Original Gamma"):
            generate(p, *track(p)[:2], {18: [19], 19: [19]}, {"gamma_18": [736 + 32]})


class ReplayedInputs(unittest.TestCase):
    def test_numeric_npy_only_and_shape_bound(self):
        header = b"{'descr': '<i2', 'fortran_order': False, 'shape': (1, 2), }"
        payload = (
            b"\x93NUMPY\x01\x00"
            + struct.pack("<H", len(header))
            + header
            + struct.pack("<hh", 7, 39)
        )
        self.assertEqual(numbers(payload, "<i2", (1, 2)).tolist(), [7, 39])
        for value in (payload[:-2], payload + b"zz", payload.replace(b"<i2", b"|O ")):
            with self.assertRaises(ValueError):
                numbers(value, "<i2", (1, 2))

    def test_multi_speaker_overlap_excludes_ambiguous_handover(self):
        tokens = [
            Word(0, 500000, "A", "a", 4),
            Word(460000, 480000, "B", "b", 4),
            Word(960000, 1200000, "B", "c", 6),
            Word(1680000, 2200000, "A", "d", 5),
            Word(2400000, 2600000, "A", "d", 5),
            Word(2900000, 3400000, "B", "e", 1),
        ]
        ref = Reference.build(tokens, 5_100_000)
        self.assertEqual(
            [g.role for g in ref.gaps], ["other", "handover", "resume", "backchannel"]
        )
        self.assertEqual(ref.coverage([37]), Counter(trigger=1))
        counts, latency = ref.score(
            [[37, 45], [37, 47], [69, 73], [81, 88], [91, 98], [106, 119]]
        )
        self.assertEqual(counts["sent"], 6)
        self.assertEqual(counts["hold_same_act"], 1)
        self.assertEqual(counts["duplicate"], 1)
        self.assertEqual(counts["speech"], 1)
        self.assertEqual(counts["harm"], 4)
        self.assertEqual(latency["handover"], [240000])
        self.assertEqual(latency["terminal_1600"], [408000])

    def test_dialogue_act_reference_construction(self):
        token = '<r xmlns:n="http://nite.sourceforge.net/"><w n:id="k" starttime="0.10" endtime="0.34">ok</w></r>'
        act = (
            '<r xmlns:n="http://nite.sourceforge.net/"><a n:id="a"><p role="da-aspect" '
            'href="id(ami_da_4)"/><n:child href="id(k)"/></a></r>'
        )
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr("words/m.L.words.xml", token)
            z.writestr("dialogueActs/m.L.dialog-act.xml", act)
            doc = SimpleNamespace(meeting="m", channels=("L",), length=300000)
            self.assertEqual(list(words(z, doc)), [Word(100000, 300000, "L", "a", 4)])

    def test_no_trigger_stays_in_latency_and_missed_count(self):
        ref = Reference.build(
            [Word(0, 800000, "A", "a", 4), Word(4800000, 5100000, "B", "b", 6)],
            6_000_000,
        )
        self.assertEqual(ref.coverage([]), Counter(no_trigger=1))
        entry = ref.score([])[1]
        self.assertEqual(entry["idle_3040"], [None])
        self.assertEqual(tails(entry["handover"])["mean_capped_ms"], 1600.0)
        delayed = ref.score([[25, 120]])[1]["handover"]
        self.assertEqual(tails(delayed)["observed_ms"]["99"], 95 * CLOCK / 1000)
        self.assertEqual(tails(delayed)["over_1600ms_if_observed"], 1)

    def test_long_censoring_is_never_counted_as_an_answer(self):
        fate = Fate()
        fate.add([[4, 99], [610, 705]], [[600, 619]], {"packets": 801})
        self.assertEqual(fate.counts["different"], 2)
        self.assertEqual(fate.counts["no_later_release"], 1)
        self.assertEqual(fate.counts["over_8s_from_previous_voice"], 1)
        self.assertEqual(fate.next_any, [(619 - 99) * CLOCK, None])
        self.assertEqual(fate.lower_bound, [(619 - 99) * CLOCK, (801 - 705) * CLOCK])
        self.assertEqual(footprint([[4, 99]], [], 98 * CLOCK)["any_removed"], 0)
        self.assertEqual(footprint([[4, 99]], [], 99 * CLOCK)["all_lost"], 1)
        self.assertEqual(
            transitions([(1, 2), (3, None), (None, None)]),
            {"later": 1, "later_over_one_packet": 0, "lost": 1, "both_unreached": 1},
        )

    def test_no_harm_gate_refuses_even_one_lost_idle_interval(self):
        example = {
            "counts": {"harm": 1, "speech": 1},
            "teams": {"a": {"harm": 1, "speech": 1}},
            "capped_ms": {"per_team": [0.0]},
            "changed_endpoints": {"counts": {}},
            "latency": {"idle": {"paired": {}}},
        }
        base = {
            "counts": {"harm": 2, "speech": 2},
            "teams": {"a": {"harm": 2, "speech": 2}},
        }
        controls = {
            "paired_end": {},
            "additional_hold_cuts": 0,
            "livekit_native": {"any_removed": 0},
        }
        self.assertTrue(assess(example, base, controls)["pass"])
        example["latency"]["idle"]["paired"]["lost"] = 1
        self.assertFalse(assess(example, base, controls)["pass"])

    def test_uncertainty_clusters_by_team(self):
        labels = list("abcde")
        identical = dict.fromkeys(labels, 5)
        self.assertEqual(paired(labels, identical, identical)["paired95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
