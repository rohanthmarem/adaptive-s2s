from copy import deepcopy
from unittest import TestCase

from scripts.decode_d55.score import costs, deadlines, evaluate, opportunity, prefix_length, score_pair


MS = 1_000_000


def reply():
    return dict(request=1010, steps=[[1015, 1050], [1055, 1075], [1080, 1120], [1130, 1160]],
                decision=1170, issue=1077, complete=1165, releases=[1185, 1210], frames=[480, 800])


def sample(arm):
    end = 800 * MS
    identity = {k: "1" * 64 for k in ("input", "final_asr", "aligned_words", "listener_scores",
                                     "prompt", "ordinary_ids", "native_ids", "text", "route", "segments", "pcm")}
    identity.update(hard_code=2, terminal="stop", status="accepted")
    actual = reply()
    for key in ("request", "decision", "issue", "complete"):
        actual[key] *= MS
    actual["steps"] = [[a * MS, b * MS] for a, b in actual["steps"]]
    actual["releases"] = [a * MS for a in actual["releases"]]
    actual["prefix"] = [f"{i:064x}" for i in range(3)]
    packets = [[t + i * MS for i in (0, 1, 2, 5, 4, 6)] for t in range(80 * MS, end + 1, 80 * MS)]
    return dict(slot=1, arm=arm, identity=identity, origin=0, samples=12800, start=-MS, end=1300 * MS,
                cpu=300 * MS, packets=packets, reply=actual,
                draft=dict(winner=None, work=[], prefix=[], late_steps=0, streams=[], skipped={}))


def event(stream, ordinal, a, b, deadline=1000):
    return dict(kind="step", stream=stream, ordinal=ordinal, start=a, end=b, deadline=deadline)


class ClockTests(TestCase):
    def test_bonus_feedback_no_prefill_credit(self):
        obs = opportunity(reply(), 1000, 1)
        self.assertEqual(obs["credit_D"], 20)
        self.assertEqual(obs["credit_S"], 20)
        self.assertEqual(obs["modeled"], 165)
        self.assertEqual(obs["actual"], 185)

    def test_only_head_start_matters_when_pcm_becomes_last(self):
        obs = opportunity(reply(), 1000, 3)
        self.assertEqual(obs["credit_D"], 90)
        self.assertEqual(obs["credit_S"], 20)
        self.assertEqual(obs["modeled"], 160)
        self.assertEqual(obs["last"], 210)

    def test_step_completes_at_cutpoint(self):
        record = reply()
        record.update(issue=1075)
        self.assertEqual(opportunity(record, 1000, 1)["credit_S"], 20)
        record.update(issue=1074)
        self.assertEqual(opportunity(record, 1000, 1)["credit_S"], 0)

    def test_no_preview_and_zero_match(self):
        record = reply()
        record.update(issue=1175, complete=1180)
        self.assertEqual(opportunity(record, 1000, 0)["modeled"], 185)
        self.assertEqual(opportunity(record, 1000, 3)["modeled"], 95)

    def test_invalid_clocks_and_caps(self):
        for values in ({"complete": 1190}, {"request": 990}, {"decision": 1155}, {"releases": [1185, 1170]},
                       {"issue": 1180}, {"steps": [[1020, 1100], [1090, 1115]]}):
            with self.assertRaises(ValueError):
                opportunity(reply() | values, 1000, 1)
        with self.assertRaises(ValueError):
            opportunity(reply(), 1000, 17)

    def test_first_mismatch_and_no_resurrection(self):
        self.assertEqual(prefix_length([1, 2], [1, 3]), 1)
        self.assertEqual(prefix_length([1, 2], [1]), 1)
        self.assertEqual(prefix_length([], [1]), 0)
        with self.assertRaises(ValueError):
            prefix_length([1, 2, 3], [1, 0, 3])

    def test_true_shorter_tail(self):
        packets = [[80, 81, 82, 102, 91, 93], [100, 101, 103, 119, 115, 116]]
        ns = deadlines([[x * MS for x in packet] for packet in packets], 0, 1600)
        self.assertEqual(ns["asr"]["misses"], 1)
        self.assertEqual(ns["joint"]["excess"], 2 * MS)
        self.assertEqual(ns["foreground"]["misses"], 0)
        self.assertEqual(ns["asr"]["max"], 22 * MS)
        self.assertEqual(ns["asr"]["count"], 1)

    def test_invalid_packet_order(self):
        data = sample("stock")
        data["packets"][0][2] = 5
        with self.assertRaises(ValueError):
            deadlines(data["packets"], data["origin"], data["samples"])

    def test_cost_overlap_and_no_double_charge(self):
        work = [event(3, 1, 5, 20), event(4, 1, 25, 35), event(4, 2, 40, 55, 50)]
        result = costs(work, 4, 1, 50, [(8, 10), (13, 16), (20, 27), (42, 55)])
        self.assertEqual(result["wall"], 40)
        self.assertEqual(result["asr_overlap"], 20)
        self.assertEqual(result["non_overlap"], 20)
        self.assertEqual(result["useful"], 10)
        self.assertEqual(result["superseded"], 15)
        self.assertEqual(result["unmatched"], 15)
        self.assertEqual(result["unused"], 30)
        self.assertEqual(result["post_E"], 5)
        self.assertEqual(result["pre_E"], 35)
        self.assertEqual(result["overrun"], 5)

    def test_identical_decline_and_nonlead(self):
        a, b = sample("stock"), sample("shadow")
        self.assertEqual(score_pair(a, b)["saved_ns"], 0)
        for row in (a, b):
            row["identity"].update(status="blocked", pcm=None, segments=None)
            row["reply"].update(releases=[], frames=[], issue=None, complete=None)
        pair = score_pair(a, b)
        self.assertTrue(pair["exact"])
        self.assertFalse(pair["accepted"])
        self.assertEqual(pair["saved_ns"], 0)

    def test_pre_E_work_only_and_exact_parity(self):
        a, b = sample("stock"), sample("shadow")
        b["draft"].update(prefix=b["reply"]["prefix"][:1], winner=3,
                          work=[event(3, 1, 200 * MS, 210 * MS, 240 * MS)])
        pair = score_pair(a, b)
        self.assertEqual(pair["j"], 1)
        self.assertEqual(pair["saved_ns"], 20 * MS)
        self.assertEqual(pair["serialized_ns"], 375 * MS)
        b["identity"]["text"] = "b" * 64
        changed = score_pair(a, b)
        self.assertFalse(changed["exact"])
        self.assertEqual(changed["j"], 0)

    def test_incomplete_identities_cannot_match(self):
        a, b = sample("stock"), sample("shadow")
        for row in (a, b):
            row["identity"]["pcm"] = None
        with self.assertRaises(ValueError):
            score_pair(a, b)

    def test_final_chain_cannot_contradict_recorded_token_equality(self):
        a, b = sample("stock"), sample("shadow")
        b["reply"]["prefix"][0] = "d" * 64
        with self.assertRaises(ValueError):
            score_pair(a, b)

    def test_late_credit_fails_closed(self):
        a, b = sample("stock"), sample("shadow")
        b["draft"].update(prefix=b["reply"]["prefix"][:1], winner=3,
                          work=[event(3, 1, 790 * MS, 810 * MS, 880 * MS)])
        with self.assertRaises(ValueError):
            score_pair(a, b)

    def test_cost_categories_cannot_overlap(self):
        with self.assertRaises(ValueError):
            costs([event(3, 1, 10, 20), event(4, 1, 19, 30)], 4, 1, 50, [])


class GateTests(TestCase):
    def setUp(self):
        self.pairs = []
        for i in range(16):
            pair = score_pair(sample("stock"), sample("shadow"))
            pair.update(slot=i, kind="long" if i % 2 == 0 else "brief", cold=i in (0, 6, 11, 13),
                        saved_ns=151 * MS if i % 2 == 0 else 0)
            self.pairs.append(pair)

    def test_complete_denominator(self):
        self.assertTrue(evaluate(self.pairs)["review"])
        for invalid in (self.pairs[:-1], self.pairs[:-1] + self.pairs[:1]):
            with self.assertRaises(ValueError):
                evaluate(invalid)

    def test_gates_include_controls(self):
        for key, value in (("exact", False), ("saved_ns", -81 * MS)):
            pairs = deepcopy(self.pairs)
            pairs[-1][key] = value
            self.assertFalse(evaluate(pairs)["review"])
        for arm_field in ("cpu", "stall"):
            pairs = deepcopy(self.pairs)
            pairs[1]["shadow"][arm_field] += 1000 * MS
            self.assertFalse(evaluate(pairs)["review"])
        for key in ("misses", "excess"):
            pairs = deepcopy(self.pairs)
            pairs[1]["shadow"]["deadlines"]["asr"][key] += 1
            self.assertFalse(evaluate(pairs)["review"])

    def test_strict_boundary(self):
        for pair in self.pairs[::2]:
            pair["saved_ns"] = 150 * MS
        self.assertFalse(evaluate(self.pairs)["review"])
