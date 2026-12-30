from copy import deepcopy
from itertools import count
from types import SimpleNamespace
from unittest import TestCase

from scripts.decode_d58.policy import Branch
from scripts.decode_d61.oracle import check_probe, contrasts, walk
from test_decode_d58_score import turn


class Target:
    def __init__(self, tokens):
        self._text = SimpleNamespace(make_cache=lambda: [None] * 24)
        self.tokens = tokens
        self.commits = []
        self.pairs = []
        self.singles = []
        self.closed = False
        self.wrong = None

    def branch(self, i):
        return Branch(self.tokens[i], object(), [i] * 24)

    def prefill(self, prompt, cache):
        if cache != [None] * 24 or prompt != list(range(44)):
            raise AssertionError
        self.cache = cache
        return self.branch(0)

    def prior(self, token, cache):
        i = len(self.commits)
        if cache is not self.cache or cache != [i - 1] * 24 or token != self.tokens[i - 1]:
            raise AssertionError
        return i

    def single(self, token, cache):
        i = self.prior(token, cache)
        self.singles.append(i)
        return self.branch(i + int(self.wrong == ("single", i)))

    def pair(self, token, guess, cache):
        i = self.prior(token, cache)
        if guess != self.tokens[i]:
            raise AssertionError
        self.pairs.append(i)
        return self.branch(i + int(self.wrong == ("first", i))), self.branch(i + int(self.wrong != ("second", i)))

    def committed(self, branch, cache):
        if cache is not self.cache or cache != [len(self.commits)] * 24:
            raise AssertionError
        self.commits.append(branch.token)

    def close(self):
        self.cache.clear()
        self.closed = True


def probe(audit=False):
    row = dict(arm="oracle", wall_ns=7_000_000, cpu_ns=6_000_000, pair_ns=[21000] * 32,
               pair_cpu_ns=[3200] * 32, generated=69, terminal="stop", discarded=32,
               identity_sha256="a" * 64, paired_calls=151 * 32, retained_bytes=0)
    if audit:
        row["shadow"] = dict(rows=101, logits=101 * 248320, hidden_positions=144, state_tensors=170 * 48,
                             commits=69, discards=32, invalidations=1, finite=True, released=True)
    return row


def controls():
    def control():
        return turn("native") | {"paired_calls": 0, "retained_bytes": 0}

    return dict(audit=probe(True), first=[control(), probe()], warm=[
        control(), probe(), probe(), control(), probe(), control(), control(), probe(),
    ])


class OracleChecks(TestCase):
    def setUp(self):
        self.tokens = [*range(68), 248046]
        self.target = Target(self.tokens)
        self.row = {}

    def run_walk(self):
        walk(self.target, list(range(44)), self.tokens, self.row,
             now=count(step=97).__next__, cpu=count(step=11).__next__)

    def test_all_32_overlapping_starts_are_costed_but_second_is_never_committed(self):
        self.run_walk()
        self.assertEqual(self.target.commits, self.tokens)
        self.assertEqual(self.target.pairs, list(range(1, 33)))
        self.assertEqual(self.target.singles, list(range(33, 69)))
        self.assertEqual(self.row["pair_ns"], [97] * 32)
        self.assertEqual(self.row["pair_cpu_ns"], [11] * 32)
        self.assertEqual(self.row["discarded"], 32)
        self.assertEqual(self.row["generated"], 69)
        self.assertEqual(self.row["terminal"], "stop")
        self.assertTrue(self.target.closed)
        self.assertFalse(self.target.cache)
        self.assertNotIn("tokens", self.row)

    def test_drift_on_either_row_or_late_tail_stops_and_releases(self):
        for position in (("second", 1), ("first", 31), ("second", 32), ("single", 65)):
            self.target = Target(self.tokens)
            self.target.wrong = position
            self.row = {}
            with self.assertRaises(ValueError):
                self.run_walk()
            self.assertTrue(self.target.closed)
            self.assertEqual(len(self.target.commits), position[1])
            self.assertFalse(self.target.cache)

    def test_audit_covers_all_101_comparisons_and_69_commits(self):
        row = probe(True)
        check_probe(row, "a" * 64, True)
        for key in row["shadow"]:
            changed = deepcopy(row)
            changed["shadow"][key] = 0
            with self.assertRaises(ValueError):
                check_probe(changed, "a" * 64, True)
        with self.assertRaises(ValueError):
            check_probe(row, "a" * 64, False)

    def test_probe_does_not_accept_missing_costs_or_unreleased_memory(self):
        original = probe()
        for key, value in (
            ("paired_calls", 31 * 151), ("discarded", 31), ("terminal", "length"), ("generated", 68),
            ("pair_ns", [1] * 31), ("pair_ns", [2] * 31 + [False]), ("pair_ns", [250000] * 32),
            ("pair_cpu_ns", [-1] * 32), ("retained_bytes", 2**26 + 1), ("identity_sha256", "b" * 64),
        ):
            with self.assertRaises(ValueError):
                check_probe(original | {key: value}, "a" * 64, False)

    def test_paired_readout_uses_only_matched_native_and_all_repetitions(self):
        data = controls()
        first, *warm = contrasts(data, "a" * 64)
        self.assertEqual(first, (330_000_000, [21000] * 32))
        self.assertEqual(warm, [first] * 4)
        for mutate in (
            lambda x: x["warm"].pop(),
            lambda x: x["warm"][0].update(arm="oracle"),
            lambda x: x["first"][0].update(identity_sha256="1" * 64),
            lambda x: x["warm"][6].update(shadow={}),
            lambda x: x["warm"][3].update(checks=[{}]),
            lambda x: x["warm"][2].update(paired_calls=0),
            lambda x: x["warm"][5].update(retained_bytes=2**26 + 1),
            lambda x: x["audit"].update(paired_calls=0),
        ):
            changed = deepcopy(data)
            mutate(changed)
            with self.assertRaises(ValueError):
                contrasts(changed, "a" * 64)
