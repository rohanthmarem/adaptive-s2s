import inspect
import sys
import unittest
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_fifo import FramedLink, frame
from reasoning_direct_fifo_guard import CAP_SECONDS, END, LIMITS, START, permitted, safe
from reasoning_direct_fifo_probe import fields, synthetic
from reasoning_direct_native import Link, packet


class FillBoundaries(unittest.TestCase):
    def test_dispatch_clock_and_receipt_checks_match_the_frozen_link(self):
        start = "require(self.ready()"
        self.assertEqual(inspect.getsource(Link.exchange).split(start, 1)[1],
                         inspect.getsource(FramedLink.exchange).split(start, 1)[1])
        self.assertIs(FramedLink.startup, Link.startup)
        self.assertIs(FramedLink.ready, Link.ready)

    def test_initial_and_subsequent_frames_preserve_every_integer(self):
        sent = 1
        for i in range(256):
            row = synthetic(i, 6 + i % 251, 2, i % 2 == 0)
            original = packet(row)
            wire = frame(original, sent)
            self.assertEqual(list(map(int, wire.split())), fields(row))
            self.assertEqual(wire[:len(original)], original)
            self.assertEqual(wire[len(original):].strip(b" "), b"")
            self.assertEqual(len(wire), 4092 if i else 4095)
            sent += len(wire)

    def test_padding_is_minimal_when_one_fill_is_crossed_or_overshot(self):
        message = packet(synthetic(33, 103, 47, True))
        for sent in (1, 4096, 4096 + 37, 4096 + 4092 * 9 + 4050):
            for length in (len(message), 4091, 4092, 4093, 4095, 4096, 4097, 8193):
                original = message.rjust(length)
                wire = frame(original, sent)
                end = sent + len(wire)
                self.assertGreaterEqual(end, 4096)
                self.assertEqual((end - 4096) % 4092, 0)
                self.assertGreater(sent + length, end - 4092)
                self.assertEqual(wire.split(), original.split())

    def test_zero_or_multiple_records_are_rejected(self):
        for wire, sent in ((b"\n", 1), (b"1", 1), (b"1\n2\n", 1), (b"1\n", 0)):
            with self.subTest(wire=wire, sent=sent), self.assertRaises(ValueError):
                frame(wire, sent)


class ResourceLimits(unittest.TestCase):
    def test_reservation_excludes_early_and_short_launches(self):
        self.assertTrue(permitted(START))
        self.assertFalse(permitted(START - timedelta(microseconds=1)))
        self.assertFalse(permitted(END - timedelta(seconds=CAP_SECONDS)))
        self.assertFalse(permitted(END))

    def test_any_single_limit_stops_the_probe(self):
        self.assertTrue(safe(LIMITS))
        for key, value in {
            "pressure": 2, "available_gib": 7.999, "free_swap_mib": 849.99,
            "file_backed_gib": 4.999, "combined_mib": 450.01, "swapouts": 1, "swap_growth_mib": 0.01,
        }.items():
            with self.subTest(key=key):
                self.assertFalse(safe(LIMITS | {key: value}))
