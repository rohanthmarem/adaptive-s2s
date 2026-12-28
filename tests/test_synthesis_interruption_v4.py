import json
from dataclasses import replace
from pathlib import Path
from threading import RLock
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.engine import Settings, join_user_fragments, prime_reply
from inkling_duplex.floor import render_floor_prompt
from inkling_duplex.interruption import (
    CallSpan,
    ClipKey,
    ClipTiming,
    EndSource,
    VerifiedWordEnds,
    interrupted_word_count,
)
from inkling_duplex.live import Player
from inkling_duplex.llm import Turn
from scripts.synthesis_first_audio_v3.publication import Owner, Packet


KEY = ClipKey(1, 0, 0, 0)
TEXT = "Wait. Open the gate after the bell."
CALLS = (CallSpan("Wait.", 0, 16216), CallSpan("Open the gate after the bell.", 20536, 56376))
TIMING = ClipTiming(KEY, TEXT, 56376, CALLS)
MARKERS = VerifiedWordEnds(
    KEY, TEXT, 56376, (16216, 25536, 30536, 35536, 40536, 45536, 56376), EndSource.SYNTHETIC_MARKERS
)
VERIFIED = replace(TIMING, verified=MARKERS)


def count(p, timing=TIMING, key=KEY):
    return interrupted_word_count(TEXT, 56376, p, clip=key, timing=timing)


class QueueItem(list):
    def __init__(self, audio, text, clip, timing):
        super().__init__((audio, text, 0))
        self.clip = clip
        self.timing = timing


class OptInPlayer(Player):
    def __init__(self):
        super().__init__()
        self.lock = RLock()

    def enqueue(self, audio, text, *, clip=None, timing=None):
        with self.lock:
            self.queue.append(QueueItem(audio, text, clip, timing))

    def cut(self):
        with self.lock:
            if not self.queue:
                return super().cut()
            item = self.queue[0]
            audio, text, position = item
            n = interrupted_word_count(text, len(audio), position, clip=item.clip, timing=item.timing)
            words = self._turn_played_words + text.split()[:n]
            super().cut()
            return " ".join(words)


def pcm():
    data = np.ones(56376, dtype=np.float32)
    data[16216:20536] = 0
    data[20536:] = -0.5
    return data


class TimingTests(TestCase):
    def test_post_trim_call_bounds_only_constrain_impossible_counts(self):
        expected = {0: (0, 0), 1: (0, 1), 16215: (0, 1), 16216: (1, 1),
                    16896: (1, 1), 20536: (1, 1), 20537: (1, 7), 56376: (7, 7)}
        for p, bounds in expected.items():
            self.assertEqual(TIMING.bounds(p), bounds)
        self.assertEqual(count(16896, None), 2)
        self.assertEqual(count(16896), 1)
        self.assertEqual(count(20537), 3)
        self.assertEqual(count(20537, VERIFIED), 1)

    def test_no_early_credit_for_fricative_coda_after_vowel(self):
        timing = ClipTiming(KEY, "Pass.", 4800, (CallSpan("Pass.", 0, 4800),))
        aligned = replace(timing, verified=VerifiedWordEnds(
            KEY, "Pass.", 4800, (4560,), EndSource.INDEPENDENT_ALIGNMENT
        ))
        for cursor, expected in ((3000, 0), (4559, 0), (4560, 1), (4800, 1)):
            self.assertEqual(interrupted_word_count("Pass.", 4800, cursor, clip=KEY, timing=aligned), expected)
        self.assertEqual(interrupted_word_count("Pass.", 4800, 3000, clip=KEY, timing=timing), 1)

    def test_same_words_same_total_opposite_durations_need_independent_ends(self):
        for ends, expected in (((3200, 24000), 1), ((20800, 24000), 0)):
            markers = VerifiedWordEnds(KEY, "Go go", 24000, ends, EndSource.SYNTHETIC_MARKERS)
            info = ClipTiming(KEY, "Go go", 24000, (CallSpan("Go go", 0, 24000),), markers)
            self.assertEqual(interrupted_word_count("Go go", 24000, 11520, clip=KEY, timing=info), expected)
            self.assertEqual(interrupted_word_count("Go go", 24000, 11520), 1)

    def test_leading_trim_translates_every_clock_and_never_drops_completed_words(self):
        shifted = VERIFIED.after_trim(720)
        self.assertEqual(shifted.samples, 55656)
        self.assertEqual(shifted.calls[0], CallSpan("Wait.", 0, 15496))
        self.assertEqual(shifted.calls[1].start, 19816)
        self.assertEqual(shifted.verified.ends, tuple(x - 720 for x in MARKERS.ends))
        for p in (0, 15495, 15496, 19816, 19817, 24815, 24816, 55656):
            self.assertEqual(interrupted_word_count(TEXT, 55656, p, clip=KEY, timing=shifted), count(p + 720, VERIFIED))
        earlier = replace(MARKERS, ends=(80, *MARKERS.ends[1:]))
        for trim in (-1, 80, 16216, 56376, 1.5, True):
            self.assertIsNone(ClipTiming.from_calls(KEY, TEXT, 56376, CALLS, verified=earlier, trimmed=trim))

    def test_wrong_revision_reply_phrase_sequence_length_or_text_keeps_legacy(self):
        for key in (None, replace(KEY, revision=1), replace(KEY, reply=2),
                    replace(KEY, phrase=1), replace(KEY, sequence=2)):
            self.assertEqual(count(16896, VERIFIED, key), 2)
        for text, n in ((TEXT, 56375), (TEXT.upper(), 56376), (TEXT + " ", 56376)):
            self.assertEqual(interrupted_word_count(text, n, 16896, clip=KEY, timing=VERIFIED), 2)
        self.assertEqual(count(16896, (16216, 25536)), 2)

    def test_ambiguous_or_unbound_input_must_fall_back(self):
        for calls in ((), CALLS[::-1], CALLS[:1], [*CALLS], (None,),
                      (replace(CALLS[0], text="Wait. Wait."), CALLS[1]),
                      (CALLS[0], replace(CALLS[1], start=16215)),
                      (CALLS[0], replace(CALLS[1], end=56377))):
            timing = ClipTiming.from_calls(KEY, TEXT, 56376, calls)
            self.assertIsNone(timing)
            self.assertEqual(count(16896, timing), 2)
        for evidence in (MARKERS.ends, replace(MARKERS, clip=replace(KEY, revision=1)),
                         replace(MARKERS, text=TEXT.upper()), replace(MARKERS, samples=56377),
                         replace(MARKERS, ends=(16217, *MARKERS.ends[1:])),
                         replace(MARKERS, ends=(16216, 20536, *MARKERS.ends[2:]))):
            self.assertIsNone(ClipTiming.from_calls(KEY, TEXT, 56376, CALLS, verified=evidence))

    def test_model_ticks_and_proxy_labels_are_never_verified(self):
        for source in ("model_durations", "rms", "syllable_peak", "unknown", None, "independent_alignment"):
            with self.assertRaises(ValueError):
                replace(MARKERS, source=source)
        for ends in (MARKERS.ends[:6], list(MARKERS.ends), (0, *MARKERS.ends[1:]),
                     (True, *MARKERS.ends[1:]), (1.5, *MARKERS.ends[1:]),
                     (*MARKERS.ends[:6], 56377), (25536, *MARKERS.ends[1:])):
            with self.assertRaises(ValueError):
                replace(MARKERS, ends=ends)

    def test_invalid_coordinates(self):
        for start, stop in ((-1, 1), (0, 0), (5, 2), (True, 1), (2, 3.0)):
            with self.assertRaises(ValueError):
                CallSpan("go", start, stop)
        for cursor in (-1, 56377, 5.2, True):
            with self.assertRaises(ValueError):
                count(cursor)
        with self.assertRaises(ValueError):
            replace(KEY, revision=-1)


class PlaybackTests(TestCase):
    def test_move_default_and_single_call_match_original_player(self):
        text = "Move the meeting."
        info = ClipTiming(KEY, text, 24000, (CallSpan(text, 0, 24000),))
        for p in (0, 1, 4000, 6144, 6912, 12000, 23999, 24000):
            for meta in (None, info):
                old, new = Player(), OptInPlayer()
                audio = np.arange(24000, dtype=np.float32)
                old.enqueue(audio, text)
                new.enqueue(audio, text, clip=KEY, timing=meta)
                self.assertEqual(old.pull(p).tobytes(), new.pull(p).tobytes())
                legacy = old.cut()
                if p in (6144, 6912):
                    self.assertEqual(legacy, "Move")
                self.assertEqual(new.cut(), legacy)

    def test_only_cut_text_changes_in_gap_and_fresh_turn_recovers_gain(self):
        for mode, expected in ((None, "Wait. Open"), (TIMING, "Wait."), (VERIFIED, "Wait.")):
            old, new = Player(), OptInPlayer()
            data = pcm()
            old.enqueue(data, TEXT)
            new.enqueue(data, TEXT, clip=KEY, timing=mode)
            for i in range(22):
                old.duck(i >= 10)
                new.duck(i >= 10)
                self.assertEqual(old.pull(768).tobytes(), new.pull(768).tobytes())
                self.assertEqual(old.current_text(), new.current_text())
                self.assertEqual(old.spoken_text(), new.spoken_text())
                self.assertEqual(render_floor_prompt([], "Stop", old.active, old.spoken_text(), 0),
                                 render_floor_prompt([], "Stop", new.active, new.spoken_text(), 0))
            self.assertEqual(old.cut(), "Wait. Open")
            self.assertEqual(new.cut(), expected)
            self.assertFalse(new.active)
            self.assertFalse(new.pull(768).any())
            self.assertEqual(new.cut(), "")
            new.start_turn()
            new.enqueue(data, TEXT, clip=replace(KEY, revision=1), timing=mode)
            self.assertEqual(new.pull(16896).tobytes(), data[:16896].tobytes())
            self.assertEqual(new.cut(), "Wait. Open")

    def test_untimed_backchannel_and_multiple_seams_retain_queue_and_echo(self):
        for p, expected in ((0, ""), (249, "yes"), (250, "yes"), (419, "yes"),
                            (420, "yes"), (421, "yes"), (420 + 16896, "yes Wait."),
                            (420 + 56376, "yes " + TEXT)):
            old, new = Player(), OptInPlayer()
            for player in (old, new):
                player.enqueue(np.ones(250, dtype=np.float32), "yes")
                player.enqueue(np.zeros(170, dtype=np.float32), "")
            old.enqueue(pcm(), TEXT)
            new.enqueue(pcm(), TEXT, clip=KEY, timing=VERIFIED)
            self.assertEqual(old.pull(p).tobytes(), new.pull(p).tobytes())
            self.assertEqual(old.spoken_text(), new.spoken_text())
            self.assertEqual(old.played, new.played)
            self.assertEqual(new.cut(), expected)
            self.assertEqual(new.spoken_text(), "")
            self.assertFalse(new.pull(768).any())

    def test_both_marker_arms_follow_actual_packet_cursors_including_identical_positions(self):
        source = Path(__file__).resolve().parents[1] / "experiments/synthesis/first_audio_v3"
        cuts = json.loads((source / "result.json").read_bytes())["faults"]["cuts"]
        text = json.loads((source / "design.json").read_bytes())["fixtures"][0][3]
        first, last = text.split(". ")
        first += "."
        step, gap = 4800, 4320
        before = np.repeat(np.arange(1, 12, dtype=np.float32) / 64, step)
        after = np.repeat(np.arange(1, 4, dtype=np.float32) / -64, step)
        pause = np.zeros(gap, dtype=np.float32)
        data = np.concatenate([before, pause, after])
        a, b = len(before), len(before) + gap
        whole = (CallSpan(first, 0, a), CallSpan(last, b, len(data)))
        for arm, rows in cuts.items():
            self.assertEqual(len(rows), 13)
            packets = [(data, text, whole)] if arm == "A" else [
                (before, first, (CallSpan(first, 0, a),)),
                (pause, "", ()),
                (after, last, (CallSpan(last, 0, len(after)),)),
            ]
            for name, row in rows.items():
                with self.subTest(arm=arm, case=name):
                    original, bounded, exact = Player(), OptInPlayer(), OptInPlayer()
                    for i, (audio, phrase, calls) in enumerate(packets):
                        original.enqueue(audio, phrase)
                        if not phrase:
                            bounded.enqueue(audio, "")
                            exact.enqueue(audio, "")
                            continue
                        key = replace(KEY, sequence=i)
                        timing = ClipTiming(key, phrase, len(audio), calls)
                        ends = tuple(p for c in calls for p in range(c.start + step, c.end + 1, step))
                        markers = VerifiedWordEnds(key, phrase, len(audio), ends, EndSource.SYNTHETIC_MARKERS)
                        bounded.enqueue(audio, phrase, clip=key, timing=timing)
                        exact.enqueue(audio, phrase, clip=key, timing=replace(timing, verified=markers))
                    cursor = row["position"]
                    for player in (original, bounded, exact):
                        self.assertEqual(player.pull(cursor).tobytes(), data[:cursor].tobytes())
                        self.assertEqual(player.spoken_text(), original.spoken_text())
                    self.assertEqual(original.cut().split(), text.split()[:row["credited"]])
                    limited = len(bounded.cut().split())
                    self.assertLessEqual(abs(limited - row["complete"]), abs(row["credited"] - row["complete"]))
                    self.assertEqual(exact.cut().split(), text.split()[:row["complete"]])
                    if arm == "B" and cursor == 52799:
                        self.assertEqual((limited, row["complete"]), (11, 10))
                    for player in (original, bounded, exact):
                        self.assertFalse(player.pull(768).any())

    def test_stale_preview_rejected_before_or_after_release(self):
        class AttachedPlayer(OptInPlayer):
            def enqueue(self, audio, text):
                super().enqueue(audio, text, clip=KEY, timing=TIMING)

        for released in (False, True):
            owner = Owner(KEY)
            owner.player = AttachedPlayer()
            packet = Packet(0, TEXT, pcm())
            self.assertTrue(owner.offer(KEY, packet))
            if released:
                self.assertTrue(owner.authorize(KEY))
                self.assertEqual(owner.pull(KEY, 16896).tobytes(), packet.audio[:16896].tobytes())
            self.assertEqual(owner.invalidate(KEY), "Wait." if released else "")
            self.assertFalse(owner.authorize(KEY))
            self.assertFalse(owner.offer(KEY, packet))
            self.assertFalse(owner.pull(KEY, 768).any())
            self.assertFalse(owner.player.active)
            self.assertFalse(owner.player.pull(768).any())
            next_key = replace(KEY, revision=KEY.revision + 1)
            replacement = Owner(next_key)
            replacement.player = OptInPlayer()
            self.assertFalse(replacement.offer(KEY, packet))
            self.assertTrue(replacement.offer(next_key, packet))
            self.assertTrue(replacement.authorize(next_key))
            self.assertIsNone(replacement.invalidate(KEY))
            self.assertFalse(replacement.pull(KEY, 768).any())
            self.assertEqual(replacement.pull(next_key, 768).tobytes(), packet.audio[:768].tobytes())

    def test_backchannel_or_pause_has_no_words_even_with_timing_from_previous_clip(self):
        player = OptInPlayer()
        player.enqueue(pcm(), "", clip=KEY, timing=VERIFIED)
        player.pull(40000)
        self.assertEqual(player.spoken_text(), "")
        self.assertEqual(player.cut(), "")
        self.assertFalse(player.pull(768).any())

    def test_verified_active_coda_and_head_trim_use_delivered_coordinates(self):
        data = pcm()[720:]
        timing = ClipTiming.from_calls(KEY, TEXT, 56376, CALLS, verified=MARKERS, trimmed=720)
        for cursor, expected in ((15495, ""), (15496, "Wait."), (24815, "Wait."), (24816, "Wait. Open")):
            player = OptInPlayer()
            player.enqueue(data, TEXT, clip=KEY, timing=timing)
            self.assertEqual(player.pull(cursor).tobytes(), data[:cursor].tobytes())
            self.assertEqual(player.cut(), expected)

    def test_interruption_marker_blocks_join_and_preserves_prime_and_prior(self):
        for p, expected in ((0, ""), (16896, "Wait.")):
            player = OptInPlayer()
            player.enqueue(pcm(), TEXT, clip=KEY, timing=TIMING)
            player.pull(p)
            spoken = player.cut()
            interrupted = Turn("assistant", (spoken + " —").strip())
            self.assertEqual(interrupted.text, (expected + " —").strip())
            history = [Turn("user", "go"), interrupted]
            future = [*history, Turn("user", "hold on")]
            self.assertEqual(join_user_fragments(future), future)
            self.assertEqual(EndpointAudio.capture(pcm(), "hold on", history).previous, expected or None)
            settings = Settings(reply_policy="raw", join_unspoken=True)
            model = Mock()
            prime_reply(model, settings, history, "hold on")
            model.prime.assert_called_once_with(settings.system, settings.effort, history, "hold on")
