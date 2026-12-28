import copy
import unittest
from collections import Counter
from pathlib import Path

from scripts import reasoning_rehearsal as r
from scripts import reasoning_rehearsal_data as data
from scripts import reasoning_rehearsal_score as score

PLAN = r.wire.parse((Path(__file__).resolve().parents[1] / "experiments/reasoning/rehearsal/protocol.json").read_bytes())


class Controller(unittest.TestCase):
    def setUp(self):
        from scripts import reasoning_rehearsal_guard as guard

        self.check = guard.host_scope
        self.permit = dict(parent=41, pids=[42, 43, 44], module="scripts.run_v6_listener_reply",
                           job="c" * 32, session="listenerreply-cccccccc")
        self.lines = [
            "42 41 S 0.0 12000 .venv/bin/python -B -u -m scripts.run_v6_listener_reply --launch",
            "43 42 S 0.0 24000 python /a/colab-pool run --account auto --gpu T4 --session listenerreply-cccccccc",
            "44 43 S 0.0 36000 python /a/colab exec --session listenerreply-cccccccc",
        ]

    def test_bound_only_sleeping_controller_or_exit(self):
        self.assertEqual(self.check(self.lines, self.permit), 3)
        self.assertEqual(self.check([], self.permit), 0)

    def test_wrong_session_or_lineage(self):
        for before, after in (("cccccccc", "bbbbbbbb"), ("44 43", "44 42"), (" S ", " R ")):
            changed = [line.replace(before, after) for line in self.lines]
            with self.assertRaises(r.wire.Rejected):
                self.check(changed, self.permit)

    def test_other_controller_and_local_workers_rejected(self):
        for extra in ("python -m scripts.run_v6_listener_reply --launch", "llama-server -m example",
                      ".venv/bin/python scripts/train.py", "ffmpeg input"):
            with self.assertRaises(r.wire.Rejected):
                self.check(self.lines + ["51 9 R 14.0 90000 " + extra], self.permit)


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.keys = data.bundle(PLAN)

    def test_sources_are_checked_after_every_correction(self):
        rows, labels, info = data.build("audit", PLAN, labels=True)
        count = 0
        for row, label in zip(rows, labels, strict=True):
            if info[row["id"]]["kind"] != "core":
                continue
            states = r.supervision(row, label, PLAN)
            for t, marker in enumerate(label["authority"]):
                if marker != "user_replacement":
                    continue
                count += 1
                for index, (op, role, a, b) in enumerate(label["edits"][t]):
                    if op == "replace":
                        self.assertEqual(states[t][index], [role, t, a, b])
                        self.assertEqual(r.source_text(row["turns"], states[t][index][1:], PLAN),
                                         r.phrase(row["turns"][t], a, b, PLAN))
                    elif op == "keep" and t:
                        self.assertEqual(states[t][index], states[t - 1][index])
        self.assertGreater(count, 0)

    def test_complete_balanced_disjoint(self):
        self.assertNotIn("dev", self.keys)
        self.assertEqual(set(data.audit_language()), set(r.SPLITS))
        report = r.validate_splits(self.public, self.keys, PLAN)
        contrast = data.audit_design(self.public, PLAN)
        for split, worlds in PLAN["splits"].items():
            self.assertEqual(report[split]["rows"], 16 * worlds)
            self.assertEqual(contrast[split]["word_bags"], 8 * worlds)
            self.assertIsNone(contrast[split]["token_bags"])
            self.assertEqual(contrast[split]["counts"]["core"], 8 * worlds)

    def test_remote_scoring_code_cannot_import_the_answer_generator(self):
        from scripts import reasoning_rehearsal_train as train

        self.assertNotIn("reasoning_rehearsal_data.py", train.SOURCE)
        self.assertNotIn("reasoning_rehearsal_language.py", train.SOURCE)
        self.assertNotIn("reasoning_rehearsal_job.py", train.SOURCE)
        packet = dict(job="1" * 32, lock="2" * 40, plan=PLAN, recipients={"dev": "3" * 64}, target="dev",
                      splits=self.public, supervision=self.keys, wire=dict(public={}, tokens={}))
        with self.assertRaises(r.wire.Rejected):
            train.packet_valid(packet | {"annotations": []})
        with self.assertRaises(r.wire.Rejected):
            train.packet_valid(packet | {"target": "test"})
        with self.assertRaises(r.wire.Rejected):
            train.packet_valid(packet | {"recipients": {"dev": "4" * 64, "test": "5" * 64}})

    def test_timing_replay_keeps_each_request_paired(self):
        from scripts import reasoning_rehearsal_job as job

        self.assertEqual(job.timings([100., 2., 3., 4.]), dict(median_ms=3., max_ms=100., n=4, p95_ms=100.))
        expected = job.expected_counts(PLAN)
        self.assertEqual(set(expected), set(PLAN["learners"]))
        self.assertEqual(expected["links"], expected["unlinked"])
        self.assertEqual(expected["edits"], expected["lexical"])
        self.assertLessEqual(max(expected.values()), PLAN["runtime"]["max_reader_parameters"])

    def test_no_dev_key_in_remote_packet(self):
        with self.assertRaises(r.wire.Rejected):
            r.validate_splits(self.public, self.keys | {"dev": []}, PLAN)

    def test_rejects_token_change_with_surviving_word_bags(self):
        packet = {key: ([r.Utterance((), (), (i,)) for i, _ in enumerate(rows)],
                        [], [[i] for i, _ in enumerate(rows)]) for key, rows in self.public.items()}
        with self.assertRaises(r.wire.Rejected):
            data.audit_design(self.public, PLAN, packet)

    def test_report_catches_bad_correction_with_plausible_old_words(self):
        rows, keys, _ = data.build("audit", PLAN, labels=True)
        proof = []
        count = 0
        authorities = PLAN["design"]["labels"]["authorization"]
        for row, key in zip(rows, keys, strict=True):
            states = r.supervision(row, key, PLAN)
            record = []
            for i, (state, changes) in enumerate(zip(states, key["edits"], strict=True)):
                after = state.copy()
                marker = key["authority"][i]
                if marker == "user_replacement" and changes[2][0] == "replace" and i:
                    after[2] = states[i - 1][2]
                    count += 1
                record.append([[r.OPS.index(x[0]) for x in changes], after, authorities.index(marker)])
            proof.append(dict(trace=record))
        self.assertGreater(count, 0)
        result = score.state_metrics(rows, keys, proof, PLAN)["corrections"]["reset"]
        self.assertEqual(result["trials"] - result["exact"], count)
        self.assertLess(result["words"], result["trials"])
        self.assertLess(result["location"], result["trials"])

    def test_reused_field_cannot_be_renamed_to_sneak_into_another_split(self):
        bad = copy.deepcopy(self.public)
        bad["dev"][0]["current"] = self.public["train"][0]["current"]
        with self.assertRaises(r.wire.Rejected):
            r.validate_splits(bad, self.keys, PLAN)

    def test_assignment_and_role_are_independent(self):
        _, labels, info = data.build("audit", PLAN, labels=True)
        joint = Counter((k["expected"]["role"], info[k["id"]]["b"], info[k["id"]]["v"])
                        for k in labels if info[k["id"]]["kind"] == "core")
        self.assertEqual(len(joint), 8)
        self.assertEqual(len(set(joint.values())), 1)
        for i in range(0, len(labels), 16):
            box = labels[i:i + 8]
            self.assertEqual(set(Counter(k["expected"]["text"] for k in box).values()), {4})
            self.assertEqual(set(Counter(k["expected"]["role"] for k in box).values()), {4})

    def test_ignored_rule_is_not_active(self):
        labels = self.keys["audit"]
        seen = False
        for key in labels:
            for edits, evidence in zip(key["edits"], key["evidence"], strict=True):
                for cue, _, active, *_ in evidence:
                    if not active:
                        self.assertEqual(edits[cue], r.empty("keep"))
                        seen = True
        self.assertTrue(seen)

    def test_no_dev_supervision_before_lock(self):
        with self.assertRaises(r.wire.Rejected):
            data.build("dev", PLAN, labels=True)

    def test_rejects_authority_mismatch_before_reporting(self):
        for row, key in zip(self.public["audit"], self.keys["audit"], strict=True):
            for t, events in enumerate(key["evidence"]):
                if events and events[0][2]:
                    changed = copy.deepcopy(key)
                    changed["authority"][t] = "non_authoritative"
                    with self.assertRaises(r.wire.Rejected):
                        r.supervision(row, changed, PLAN)
                    return
        self.fail("Missing assertion")

    def test_aggregate_failures_distinguish_exclusion_and_error(self):
        rows, labels, info = data.build("audit", PLAN, labels=True)
        answers = [k["expected"] for k in labels]
        full = score.measure(rows, labels, info, answers)
        self.assertEqual(full["complete"], len(rows) // 16)
        self.assertEqual(full["risk"], 0.)
        self.assertEqual(full["coverage"], 1.)
        self.assertEqual(full["strata"]["direct_request"]["exact_pairs"], len(rows) // 16)
        self.assertEqual(full["strata"]["same_role"]["unchanged_read"], len(rows) // 16)
        omitted = score.measure(rows, labels, info, [r.abstain()] * len(rows))
        self.assertEqual(omitted["complete"], 0)
        self.assertIsNone(omitted["risk"])
        self.assertEqual(omitted["coverage"], 0.)
        self.assertEqual(omitted["direct_errors"], 32)

    def test_accepted_stale_source_is_wrong_even_with_right_role(self):
        rows, labels, info = data.build("audit", PLAN, labels=True)
        answers = [k["expected"] for k in labels]
        changed = dict(answers[0], source=[0, 0, 1], text=r.phrase(rows[0]["turns"][0], 0, 1, PLAN))
        answers[0] = changed
        report = score.measure(rows, labels, info, answers)
        self.assertEqual(report["complete"], len(rows) // 16 - 1)
        self.assertEqual(report["errors"], 1)
        self.assertGreater(report["risk"], 0.)

    def test_calibration_never_splits_ties(self):
        answer = dict(route="conditional", source=[0, 0, 1], role=0, text="a", rule=[1, 0, 1])
        records = [(answer, .5), (answer, .5), (answer, .8)]
        keys = [{"expected": v} for v in [answer, r.abstain(), answer]]
        self.assertEqual(score.calibrate(records, keys, PLAN)["cut"], .8)
        self.assertIsNone(score.calibrate(records[:2], keys[:2], PLAN)["cut"])

    def test_gates_enforce_pairings_and_reject_empty_selection(self):
        controls = PLAN["gates"]["controls"]
        core = dict(worlds=4, complete=3, coverage=.75, risk=.05, direct_errors=0, opt_out_errors=0,
                    unsupported_reads=0)
        rivals = {arm: {"complete": 2} for arm in controls}
        counts = {"edits": 20} | {arm: 19 for arm in controls}
        cuts = {"edits": {"cut": .5}}
        results = dict(raw={"edits": core}, selected={"edits": core} | rivals, matched={"correct": counts}, cuts=cuts)
        timing = dict(cached_read={"edits": {"p95_ms": 5.}}, state_bytes=4096, parameters={"edits": 500000},
                      delta_ms={arm: {"p95_ms": 1.} for arm in controls})
        self.assertTrue(score.gates(results, timing, PLAN)["passed"])
        for field, value in (("complete", 2), ("coverage", .74), ("risk", None), ("risk", .051),
                             ("unsupported_reads", 1), ("direct_errors", 1), ("opt_out_errors", 1)):
            changed = copy.deepcopy(results)
            changed["selected"]["edits"][field] = value
            self.assertFalse(score.gates(changed, timing, PLAN)["passed"])
        for arm in controls:
            changed = copy.deepcopy(timing)
            changed["delta_ms"][arm]["p95_ms"] = 1.01
            self.assertFalse(score.gates(results, changed, PLAN)["passed"])
            changed = copy.deepcopy(results)
            changed["matched"]["correct"][arm] = 20
            self.assertFalse(score.gates(changed, timing, PLAN)["passed"])
        cuts["edits"]["cut"] = None
        self.assertFalse(score.gates(results, timing, PLAN)["passed"])

    def test_grade_requires_one_lock_per_id(self):
        rows, keys, info = data.build("audit", PLAN, labels=True)
        with self.assertRaises(r.wire.Rejected):
            score.evaluate(rows, keys, info, [{"id": rows[0]["id"]}] * len(rows), {}, PLAN)
