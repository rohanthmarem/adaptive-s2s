import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np

from adaptive_s2s.tts import KokoroTTS
from inkling_duplex.speech import KokoroOnnxVoice
from scripts.synthesis_first_audio_v3 import faults
from scripts.synthesis_first_audio_v3.__main__ import safety
from scripts.synthesis_first_audio_v3.clocks import compare, play
from scripts.synthesis_first_audio_v3.faults import FIRST, SECOND, TEXT, WORD, Synthetic, markers, setup
from scripts.synthesis_first_audio_v3.measure import cross, measure, onset, signal_hash
from scripts.synthesis_first_audio_v3.protocol import BLOCK, CASES, RATE, ROOT, SPEC, jobs, pairs
from scripts.synthesis_first_audio_v3.publication import Delivery, Owner, Packet, eligible, gap, parts
from scripts.synthesis_first_audio_v3.score import assemble, coverage, paired, score


class SyntheticModel:
    def __init__(self):
        self.sess = SimpleNamespace(run=self.run)

    def run(self, outputs, inputs):
        n = len(inputs["tokens"])
        return [np.pad(np.full(n * 1100, 0.125, np.float32), (1350, 1700))]

    def create(self, sentence, *, voice, speed, lang):
        feed = dict(tokens=np.frombuffer(sentence.encode(), dtype=np.uint8),
                    style=np.frombuffer(voice.encode(), dtype=np.uint8), speed=np.array([speed], dtype=np.float32))
        raw, = self.sess.run(None, feed)
        return raw[250:-450], RATE


def synthetic_voice():
    tts = KokoroTTS.__new__(KokoroTTS)
    tts._run_lock = Lock()
    tts._load_lock = Lock()
    tts._model = SyntheticModel()
    tts._run = SimpleNamespace(terminate=False)
    tts.calibrate = False
    tts.backend = "fourier"
    tts.fallback_reason = None
    tts.cpu_threads = 4
    voice = KokoroOnnxVoice.__new__(KokoroOnnxVoice)
    voice.tts = tts
    voice.speed = 1.0
    voice._contour = False
    return voice


class PublicationChecks(unittest.TestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)

    def test_frozen_controls_and_fallback_routes(self):
        for kind, _, _, text, _ in CASES:
            for route in ("confirmed_direct", "confirmed_endpoint_audio"):
                self.assertEqual(eligible(text, route), kind == "two")
        for route in ("preview", "streaming_lm", "focus", "contour", "fallback_backend"):
            self.assertFalse(eligible(TEXT, route))
        for text in ("Use the side door. !!!", "Here is a Dr. Try again.", "Do you agree now?  Fine.",
                     "Do you agree now? " + "Y" * 90 + ".", "Bring four yellow cups. Help. Thanks."):
            self.assertFalse(eligible(text, "confirmed_direct"))

    def test_model_free_audit_runs_installed_sentence_path_without_onnx(self):
        voice = synthetic_voice()
        for index, (kind, _, _, _, _) in enumerate(CASES):
            for trim in (False, True):
                a, b = (measure(voice, self.pool, index, arm, 0, trim) for arm in "AB")
                self.assertTrue(paired(a, b)["exact"])
                self.assertEqual(b["early"], kind == "two")
                self.assertEqual(b["audio"]["crossings"], 0 if kind == "single" else 2)
                json.dumps([a, b], allow_nan=False)

    def test_first_is_authorized_and_consumable_during_second(self):
        stream = setup(self.pool, route="confirmed_endpoint_audio")
        owner = stream.owner
        pulled = []

        def during():
            self.assertEqual([e.packet.text for e in owner.sent], [FIRST, ""])
            self.assertGreaterEqual(owner.sent[0].wall, owner.allowed)
            pulled.append(owner.pull(stream.key, BLOCK))

        stream.voice.during_second = during
        stream.run()
        self.assertEqual(stream.voice.events, [(FIRST, 1.15), (SECOND, 1.15)])
        self.assertTrue(np.array_equal(pulled[0], markers(FIRST, 1)[:BLOCK]))
        tail = owner.pull(stream.key, len(TEXT.split()) * WORD + len(gap(stream.voice)) - BLOCK)
        self.assertTrue(np.array_equal(np.concatenate([pulled[0], tail]), Synthetic().synthesize(TEXT, stream.style)))
        self.assertTrue(owner.done)
        self.assertFalse(owner.player.active)

    def test_whole_and_split_exact_across_every_join(self):
        baseline = Synthetic().synthesize(TEXT, SimpleNamespace(speed=1.15))
        for arm in "AB":
            stream = setup(self.pool, arm)
            stream.run()
            owner = stream.owner
            first = len(FIRST.split()) * WORD
            result = cross(owner, stream.key, baseline, [first, first + len(gap(stream.voice))])
            self.assertEqual(signal_hash(result), signal_hash(baseline))
            self.assertEqual(owner.player.spoken_text(), TEXT)
            self.assertEqual(len(owner.sent), 3 if arm == "B" else 1)

    def test_endpoint_confirmation_and_mic_priority_are_independent(self):
        for condition in (dict(confirmed=False), dict(endpoint=False), dict(floor=False), dict(mic_pending=True)):
            stream = setup(self.pool, authorized=False)
            stream.run()
            owner = stream.owner
            self.assertFalse(owner.authorize(stream.key, **condition))
            self.assertFalse(owner.sent)
            self.assertFalse(owner.pull(stream.key, BLOCK).any())
            self.assertTrue(owner.authorize(stream.key))
            self.assertTrue(owner.authorize(stream.key))
            self.assertEqual(len(owner.sent), 3)
            self.assertTrue(all(e.wall >= owner.allowed for e in owner.sent))

    def test_hold_until_release_in_middle_of_generation(self):
        stream = setup(self.pool, authorized=False)

        def release():
            self.assertFalse(stream.owner.sent)
            self.assertTrue(stream.owner.authorize(stream.key))
            self.assertEqual(len(stream.owner.sent), 2)

        stream.voice.during_second = release
        stream.run()
        self.assertEqual(len(stream.owner.sent), 3)

    def test_obsolete_held_phrase_and_identical_text_revision(self):
        old = setup(self.pool, authorized=False)
        old.run()
        old.cancel()
        fresh = setup(self.pool, revision=1)
        self.assertFalse(old.owner.authorize(old.key))
        self.assertFalse(old.owner.sent)
        self.assertFalse(fresh.owner.offer(old.key, Packet(0, TEXT, markers(FIRST, 1))))
        fresh.run()
        self.assertFalse(fresh.owner.pull(old.key, BLOCK).any())
        self.assertTrue(fresh.owner.pull(fresh.key, BLOCK).any())
        self.assertEqual(old.voice.cancellations, 1)
        self.assertIsNone(old.cancel())
        self.assertEqual(old.voice.cancellations, 1)

    def test_shutdown_before_render_and_after_queue(self):
        for advance in (False, True):
            stream = setup(self.pool)
            if advance:
                stream.run()
            stream.cancel()
            if not advance:
                stream.run()
                self.assertFalse(stream.voice.events)
            self.assertFalse(stream.owner.pull(stream.key, BLOCK).any())
            self.assertFalse(stream.owner.player.active)

    def test_active_suffix_cancellation_and_recovery(self):
        stream = setup(self.pool)
        entered, resume = Event(), Event()

        def block():
            entered.set()
            if not resume.wait(2):
                raise RuntimeError("Cancellation failed to resume")

        stream.voice.during_second = block
        with ThreadPoolExecutor(max_workers=1) as command:
            result = command.submit(stream.run)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(stream.owner.pull(stream.key, BLOCK).any())
                stream.cancel()
            finally:
                resume.set()
            result.result(timeout=3)
        self.assertEqual(stream.voice.cancellations, 1)
        self.assertFalse(stream.owner.pull(stream.key, BLOCK).any())
        self.assertEqual(len(stream.owner.sent), 2)
        fresh = setup(self.pool, revision=1)
        fresh.run()
        self.assertTrue(np.array_equal(fresh.owner.pull(fresh.key, BLOCK), markers(FIRST, 1)[:BLOCK]))

    def test_preview_discard_and_change_never_publish(self):
        stream = setup(self.pool)
        stream.dispatched.preview(TEXT)
        self.pool.submit(lambda: None).result(timeout=2)
        stream.dispatched.preview(None)
        stream.dispatched.finish()
        self.assertFalse(stream.owner.sent)
        self.assertFalse(stream.owner.player.active)
        with self.assertRaisesRegex(ValueError, "Revised"):
            stream.publish("Changed.", markers(FIRST, 1))

    def test_silent_first_never_escapes(self):
        stream = setup(self.pool, voice=Synthetic("silent_first"))
        stream.voice.during_second = lambda: self.assertFalse(stream.owner.sent)
        stream.run()
        self.assertFalse(stream.early)
        self.assertEqual(len(stream.owner.sent), 1)

    def test_short_after_trim_and_exact_longer_than_threshold(self):
        for n in (36000, 36700, 37000, 60000):
            left = np.pad(np.full(n - 1400, 0.1, dtype=np.float32), (1400, 0))
            right = markers(SECOND, -1)

            class QuietVoice(Synthetic):
                def synthesize(self, text, style):
                    if text == TEXT:
                        return np.concatenate((left, gap(self), right))
                    return left if text == FIRST else right

            published = []
            for arm in "AB":
                owner = Owner((1, 0, TEXT))
                stream = Delivery(QuietVoice(), self.pool, arm, TEXT, None, True, owner)
                owner.authorize(stream.key)
                stream.run()
                published.append(np.concatenate([e.packet.audio for e in owner.sent]))
            self.assertEqual(stream.early, n >= 37000)
            self.assertEqual(signal_hash(published[0]), signal_hash(published[1]))

    def test_sequence_and_invalid_sample_rejection_is_atomic(self):
        owner = Owner((1, 1, TEXT))
        owner.authorize(owner.key)
        first = Packet(0, FIRST, markers(FIRST, 1))
        for invalid in (first, Packet(2, FIRST, first.audio), Packet(1, "", np.zeros(0, dtype=np.float32)),
                        Packet(1, "", np.array([np.nan], dtype=np.float32))):
            with self.assertRaises(ValueError):
                owner.offer(owner.key, first, invalid)
            self.assertFalse(owner.sent)
        owner.offer(owner.key, first)
        with self.assertRaises(ValueError):
            owner.offer(owner.key, first)

    def test_irreversible_samples_and_injected_suffix_failures(self):
        failures = faults.disruptions(self.pool)
        self.assertEqual(set(failures), {"empty_second", "suffix_exception", "wrong_rate", "nonfinite"})
        for row in failures.values():
            self.assertTrue(row["detected"] and row["prefix_published"])
            self.assertEqual(row["irreversible_samples"], BLOCK)
            self.assertFalse(row["stale_samples"] or row["replayed"] or row["retained_packets"])

    def test_marker_oracle_counts_partial_words_and_pause(self):
        rows = faults.marker_cuts(self.pool, "B")
        self.assertEqual(rows["inside_first"]["complete"], 0)
        self.assertEqual(rows["pause"]["complete"], len(FIRST.split()))
        self.assertEqual(rows["second_phone"]["complete"], len(FIRST.split()))
        self.assertEqual(rows["end"]["complete"], len(TEXT.split()))
        self.assertTrue(all(r["same_samples"] and not r["stale_samples"] for r in rows.values()))
        self.assertTrue(all(r["overcredit"] == max(0, r["credited"] - r["complete"]) for r in rows.values()))


def example(early):
    return dict(early=early, audio=dict(played="fixed", samples=72000, prefix_samples=36000, pause_samples=4320,
                                       onset_sample=960, same_prefix=True, same_pcm=True, same_pause=True,
                                       same_history=True, calls=[dict(input="a"), dict(input="b")],
                                       untrimmed="fixed", crossings=2),
                timing=dict(first_call_ms=110, publish_ms=111 if early else 273, both_calls_ms=272,
                            complete_ms=273, full_ms=274, cpu_ms=340))


class TimingChecks(unittest.TestCase):
    def test_onset_threshold_and_reject_no_speech(self):
        sound = np.zeros(RATE, np.float32)
        sound[:240] = 0.001
        sound[960:1200] = 0.01
        self.assertEqual(onset(sound), 960)
        with self.assertRaises(ValueError):
            onset(sound[:960])

    def test_phases_and_late_endpoint_remove_gain(self):
        row = compare(example(False), example(True))
        self.assertEqual(row["before_first"]["phases"], 8)
        self.assertGreater(row["before_first"]["target_shift_ms"], 120)
        self.assertEqual(row["after_second"]["target_shift_ms"], 0)
        self.assertEqual(row["after_second"]["max_stall_samples"], 0)
        self.assertLess(row["between"]["target_shift_ms"], row["before_first"]["target_shift_ms"])

    def test_stall_and_nonidentical_pcm_invalidate_content_shift(self):
        data = faults.late()
        self.assertEqual(data["before"]["stall_samples"], 0)
        self.assertEqual(data["exact"]["stall_samples"], 0)
        self.assertGreater(data["after"]["stall_samples"], 0)
        self.assertGreater(data["delayed"]["stall_samples"], data["after"]["stall_samples"])
        wrong = example(True)
        wrong["audio"]["played"] = "changed"
        self.assertNotIn("target_shift_ms", compare(example(False), wrong)["before_first"])
        delayed = example(True)
        delayed["timing"]["complete_ms"] = 2000
        self.assertNotIn("target_shift_ms", compare(example(False), delayed)["before_first"])

    def test_callback_start_and_in_buffer_silence(self):
        trial = play(example(True), 0, "wake32", 0)
        self.assertEqual(trial["first_ms"], 128)
        self.assertEqual(trial["audible_ms"], 168)
        self.assertEqual(trial["finished_ms"], 3128)

    def test_original_guard_and_full_denominators(self):
        base = json.loads((ROOT / "experiments/synthesis/fourier/protocol.json").read_bytes())["resource"]
        self.assertEqual(safety(base)["combined_cap_mib"], 900)
        for name in ("swap_growth_mib", "combined_cap_mib", "pressure", "running_available_gib", "sample_s"):
            with self.assertRaises(ValueError):
                safety(base | {name: 42})
        self.assertEqual(len(list(jobs())), 16)
        self.assertEqual(len(list(pairs())), 8)
        self.assertEqual(sum(len(parts(r[3])) for r in CASES) * 8, SPEC["normal_model_calls_max"])
        self.assertEqual(coverage()["public_text_only"]["turns"], 39)

    def test_scoring_rejects_missing_or_reordered_rows_and_cpu_regression(self):
        def trial(index, **fields):
            row = example(fields["arm"] == "B" and index < 4)
            if len(parts(CASES[index][3])) == 1:
                row["audio"]["calls"] = row["audio"]["calls"][:1]
            if fields["arm"] == "B":
                row["timing"]["cpu_ms"] += 1
            return row | fields | dict(case=index)

        blocks = [dict(job=job, backend="fourier",
                       cold=trial(job["case"], pair=-1, trim=False, arm=job["cold"]),
                       warm=[trial(job["case"], **r) for r in pairs()] if job["warm"] else [])
                  for job in jobs()]
        report = score(blocks, faults.run())
        self.assertFalse(report["gates"]["cpu"])
        self.assertTrue(report["gates"]["target"])
        self.assertEqual(report["panels"]["warm"]["all"]["exact"], SPEC["warm_pairs"])
        with self.assertRaises(ValueError):
            assemble(blocks[:-1])
        blocks[1]["warm"].reverse()
        with self.assertRaises(ValueError):
            assemble(blocks)
