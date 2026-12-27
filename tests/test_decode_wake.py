from __future__ import annotations

import queue
import sys
import unittest
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from decode_wake_clock import grid, positions
from decode_wake_guard import known_upload
from decode_wake_live import Session, Source, proposed
from decode_wake_queue import FrameInbox, Publications, wake_on_audio
from decode_wake_score import changes, guards


def pcm(n=24000, gain=0.5):
    return np.full(n, gain, dtype=np.float32)


class TestInbox(unittest.TestCase):
    def setUp(self):
        self.frames = FrameInbox()
        self.ready = Publications(self.frames)
        self.item = (1, 0, pcm(), "Read the numbers.")

    def test_wake_does_not_move_microphone_clock(self):
        self.ready.put(self.item)
        self.assertIs(self.frames.get(timeout=0), False)
        self.assertIs(self.ready.get(), self.item)
        with self.assertRaises(queue.Empty):
            self.frames.get(timeout=0)

    def test_mic_first_even_when_both_are_already_ready(self):
        for first in (self.ready, self.frames):
            frame = pcm(512)
            if first is self.ready:
                self.ready.put(self.item)
                self.frames.put(frame)
            else:
                self.frames.put(frame)
                self.ready.put(self.item)
            self.assertTrue(self.ready.empty())
            self.assertIs(self.frames.get(timeout=0), frame)
            self.assertFalse(self.ready.empty())
            self.assertIs(self.ready.get(), self.item)
            with self.assertRaises(queue.Empty):
                self.frames.get(timeout=0)

    def test_mic_arrives_after_wake_before_drain(self):
        self.ready.put(self.item)
        self.assertIs(self.frames.get(timeout=0), False)
        self.frames.put(1)
        self.frames.put(2)
        for i in (1, 2):
            self.assertTrue(self.ready.empty())
            self.assertEqual(self.frames.get(timeout=0), i)
        self.assertIs(self.ready.get(), self.item)

    def test_collected_frames_and_shutdown_beat_ready_audio(self):
        self.frames.put(pcm(512))
        self.frames.put(None)
        self.ready.put(self.item)
        self.frames.get(timeout=0)
        self.assertTrue(self.ready.empty())
        self.assertIsNone(self.frames.get(timeout=0))

    def test_coalesces_publications_without_reordering(self):
        end = (1, 0, None, "")
        self.ready.put(self.item)
        self.ready.put(self.item)
        self.ready.put(end)
        self.assertIs(self.frames.get(timeout=0), False)
        for item in (self.item, self.item, end):
            self.assertIs(self.ready.get(), item)
        with self.assertRaises(queue.Empty):
            self.frames.get(timeout=0)

    def test_short_head_or_completion_cannot_wake(self):
        for audio in (None, pcm(21599)):
            self.ready.put((1, 0, audio, ""))
            with self.assertRaises(queue.Empty):
                self.frames.get(timeout=0)
            self.ready.get()
        self.ready.put((2, 0, pcm(21600), ""))
        self.assertIs(self.frames.get(timeout=0), False)

    def test_late_or_long_body_cannot_accelerate_a_short_head(self):
        self.ready.put((3, 2, pcm(17408), "All right."))
        self.ready.put((2, 1, pcm(), "Earlier reply."))
        self.ready.put((3, 2, pcm(), "Use the new calendar."))
        with self.assertRaises(queue.Empty):
            self.frames.get(timeout=0)

    def test_disabled_notification_control(self):
        ready = Publications(self.frames, wake=False)
        ready.put(self.item)
        with self.assertRaises(queue.Empty):
            self.frames.get(timeout=0)
        self.assertIs(ready.get(), self.item)


class TestOwner(unittest.TestCase):
    def session(self, wake=True, **options):
        return Session(
            ["Move the meeting.", " Tell them now."],
            [("Move the meeting.", pcm()), ("Tell them now.", pcm(gain=0.2))],
            wake=wake,
            **options,
        )

    def test_unselected_hook_matches_the_original(self):
        captured = []
        for injected in (False, True):
            session = self.session(wake=False)
            session.offline_candidate = injected
            with session as s:
                s.release(0)
                s.source.feed()
                self.assertTrue(s.enqueued.wait(1))
                s.voice.proceed.clear()
                s.source.feed(1.0)
                self.assertTrue(s.voice.cancelling.wait(1))
                captured.append(s.source.pull(768).copy())
                s.voice.proceed.set()
        self.assertTrue(captured[0].any())
        np.testing.assert_array_equal(*captured)

    def test_slow_cancel_reveals_original_cut_order(self):
        for wake in (False, True):
            with self.session(wake=wake) as s:
                s.release(0)
                s.source.feed()
                self.assertTrue(s.enqueued.wait(1))
                for _ in range(8):
                    self.assertTrue(s.source.pull(768).any())
                s.voice.proceed.clear()
                s.source.feed(1.0)
                self.assertTrue(s.voice.cancelling.wait(1))
                during_cancel = s.source.pull(768).copy()
                s.release(1)
                s.voice.proceed.set()
                self.assertEqual(bool(during_cancel.any()), not wake)
            self.assertEqual([e["type"] for e in s.result.result()["events"]], ["endpoint", "barge_in"])
            self.assertEqual(s.result.result()["history"][-1]["text"], "Move —")
            self.assertFalse(s.source.pull(768).any())

    def test_simultaneous_barge_and_publish_with_late_completion(self):
        for frames in (192, 768):
            with self.session() as s:
                s.release(0)
                self.assertTrue(s.enqueued.wait(1))
                self.assertTrue(s.source.pull(frames).any())
                inbox = s.source.frames
                s.voice.proceed.clear()
                with inbox.changed:
                    s.release(1, end=False)
                    s.source.feed(1.0)
                self.assertTrue(s.voice.cancelling.wait(1))
                self.assertFalse(s.source.pull(frames).any())
                s.ready.put(s.packets[-1])
                s.voice.proceed.set()
                s.ready.put(s.packets[1])
                s.source.feed(1.0)
                self.assertTrue(wait_drained(s))
                self.assertFalse(s.source.pull(frames).any())
            self.assertEqual(len(s.timestamps), 1)
            self.assertEqual(s.result.result()["history"][-1]["text"], "—")

    def test_held_until_endpoint(self):
        with self.session(patience=0.105) as s:
            s.release(0)
            self.assertTrue(wait_drained(s))
            self.assertFalse(s.source.pull(768).any())
            for _ in range(3):
                s.source.feed()
            self.assertTrue(s.enqueued.wait(1))
            self.assertTrue(s.source.pull(768).any())
        self.assertEqual([e["type"] for e in s.result.result()["events"]], ["candidate", "endpoint"])

    def test_held_invalidated_and_stale_reply_dropped(self):
        with self.session(patience=0.105) as s:
            s.release(0)
            self.assertTrue(wait_drained(s))
            self.assertFalse(s.source.pull(192).any())
            s.source.feed(1.0)
            self.assertTrue(s.voice.cancelling.wait(1))
            s.release(1)
            self.assertTrue(wait_drained(s))
            self.assertFalse(s.source.pull(192).any())
        self.assertFalse(s.timestamps)
        self.assertFalse(s.result.result()["history"])

    def test_backchannel_does_not_cut(self):
        with self.session(recognition="Uh-huh") as s:
            s.release(0)
            self.assertTrue(s.enqueued.wait(1))
            self.assertTrue(s.source.pull(192).any())
            s.source.feed(1.0)
            s.release(1)
            self.assertTrue(wait_drained(s))
            self.assertFalse(s.voice.cancelling.is_set())
            self.assertTrue(s.source.pull(768).any())
        self.assertEqual([e["type"] for e in s.result.result()["events"]], ["endpoint", "overlap_ignored"])


class TestGuard(unittest.TestCase):
    def test_uploader_must_match_owner_command_and_budget(self):
        cli = str(Path.home() / ".local/bin/colab")
        python = str(Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python")
        task = [python, cli, "upload", "sample"]
        before = {
            1: (0, 20000, [".venv/bin/python", "-u", "-m", "scripts.run_v6_paths"]),
            2: (1, 30000, [python, cli + "-pool", "run"]),
            3: (2, 190000, task),
        }
        self.assertTrue(known_upload(3, 2, before))
        self.assertFalse(known_upload(3, 1, before))
        for other in (
            {1: (0, 20000, [".venv/bin/python", "-u", "-m", "other"])},
            {2: (1, 30000, [python, cli, "run"])},
            {3: (2, 262144, task)},
            {3: (2, 190000, [python, cli, "exec"])},
            {3: (5, 190000, task)},
        ):
            self.assertFalse(known_upload(3, 2, before | other))


class TestMeasurement(unittest.TestCase):
    def test_earlier_filler_later_word_fails(self):
        first = {
            "playback": "a",
            "gaps": [0],
            "sample": 48000,
            "word_us": 2000000,
            "onset_sample": 24000,
            "handoff_us": 30000,
        }
        later = first | {
            "playback": "b",
            "gaps": [2880],
            "sample": 48960,
            "word_us": 2040000,
            "onset_sample": 22080,
            "handoff_us": 200,
        }
        row = {"group": "contrast", "observed": {"a": first, "b": later}}
        delta = changes([row], "a", "b")
        self.assertEqual(delta["onset_grid_saved_ms"]["mean"], 80)
        self.assertEqual(delta["word_wall_saved_ms"]["mean"], -40)
        self.assertFalse(any(guards(delta | {"cluster": {"mean_ci95": [-40, -40]}}).values()))

    def test_excludes_corruption_insertions_and_extra_audio(self):
        blocks = [("A", pcm(64)), ("B", pcm(48, 0.25))]
        a, b = [v.tobytes() for _, v in blocks]
        starts, signature = positions(bytearray(bytes(8) + a + bytes(16) + b + bytes(4)), blocks)
        self.assertEqual(starts, [2, 70])
        self.assertEqual(positions(a + bytes(16) + b, blocks)[1], signature)
        self.assertNotEqual(positions(a + b, blocks)[1], signature)
        for wrong in (a + b + a, b + a, a + a + b, a[:-4] + b, bytes(1) + a + b):
            with self.assertRaises(ValueError):
                positions(wrong, blocks)

    def test_microphone_must_be_fresh_and_opt_in(self):
        with self.assertRaises(ValueError):
            wake_on_audio(object())
        source = Source(queue.Queue())
        source.frames.put(pcm(512))
        with self.assertRaises(ValueError):
            wake_on_audio(source)
        source.frames.get()
        wake_on_audio(source)
        with self.assertRaises(ValueError):
            wake_on_audio(source)
        with self.assertRaises(ValueError):
            proposed("def changed(): pass")

    def test_common_output_epoch_across_callback_periods(self):
        for phase in range(768):
            slow = grid(1243, 7200, phase, 768)
            fast = grid(1243, 7200, phase, 192)
            self.assertTrue(all(t in fast for t in slow))


def wait_drained(s):
    frames = s.source.frames
    reached = Event()
    marker = (-1, -1, None, "")
    read = s.delay.get

    def observe():
        item = read()
        if item is marker:
            reached.set()
        return item

    with frames.changed:
        s.delay.get = observe
        s.ready.put(marker)
        frames.signaled = True
        frames.changed.notify()
    return reached.wait(1)


if __name__ == "__main__":
    unittest.main()
