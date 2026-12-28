from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import tempfile
import unittest

from scripts import reasoning_binding_score as base
from scripts import reasoning_binding_wire as wire
from scripts import reasoning_records_data as data
from scripts import reasoning_records_decoder as decoder
from scripts import reasoning_records_guard as guard
from scripts import reasoning_records_job as job
from scripts import reasoning_records_score as score
from scripts import reasoning_records_train as train
from scripts import reasoning_records_wire as rules
from scripts.reasoning_binding_toy import Tokenizer

PLAN = wire.parse(guard.read(guard.REGISTRY / "protocol.json"))
ABSTAIN = ("abstain", "abstain")


class Counterfactual(unittest.TestCase):
    def test_reject_extra_word_in_same_word_reversal(self):
        shape = dict(worlds=1, inverse=1, same=0, partial=0, invalid=0, override=0, rows=8, unique=4)
        plan = {"families": ["order"], "splits": {"train": shape}}
        rows, keys = [], []
        for variant, verb in enumerate(("explain", "tell")):
            for rule, (first, second) in enumerate((("fast", "slow"), ("slow", "fast"))):
                history = f"{first} {verb} {second} ask"
                for cue in (-1, 1):
                    ident = wire.pin([variant, rule, cue])[:32]
                    rows.append(dict(id=ident, cue=cue, facts="F", user="U", history=history))
                    expected = wire.SLOTS[rule if cue == 1 else 1 - rule]
                    keys.append(dict(id=ident, group="b" * 32, family="order", kind="inverse",
                                     variant=variant, rule=rule, expected=expected))
        rules.split_key(rows, keys, "train", plan)
        changed = [r | {"history": r["history"] + " please"} if i < 2 else r for i, r in enumerate(rows)]
        with self.assertRaisesRegex(wire.Rejected, "reversal_vocabulary"):
            rules.split_key(changed, keys, "train", plan)


class Construction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.private, cls.graphs = data.bundle(PLAN)
        cls.pairs = wire.public_audit(cls.public, PLAN)[0]
        cls.labels = {k: {v["id"]: v for v in labels} for k, labels in cls.private.items()}

    def test_partitions(self):
        self.assertEqual(set(self.public), {"train", "audit", "risk", "calibration", "dev"})
        self.assertEqual(set(self.private), set(self.public) - {"dev"})
        self.assertEqual(set(self.graphs), {"train", "audit"})
        indices, counts = wire.public_audit(self.public, PLAN)
        self.assertEqual(sum(len(k) for k in indices.values()), 3936)
        for split, labels in self.private.items():
            self.assertTrue(all(set(item) == wire.KEY for item in labels))
            rules.labels(self.public[split], labels, split, PLAN)
        self.assertEqual(counts["dev"]["rows"], 192)
        self.assertNotIn("held", PLAN["splits"])
        with self.assertRaisesRegex(wire.Rejected, "unreleased"):
            data.fixtures("held", PLAN)

    def test_no_alignment_outside_training_and_internal_audit(self):
        scopes = self.graphs | {"dev": {}}
        with self.assertRaisesRegex(wire.Rejected, "structure_scope"):
            rules.structure(self.public, scopes)
        first, *rest = self.public["dev"]
        leaked = first | {"group": "b" * 32}
        with self.assertRaisesRegex(wire.Rejected, "public_columns"):
            wire.public_index([leaked, *rest], PLAN["splits"]["dev"])

    def test_first_action_and_condition_balanced_in_each_family(self):
        for split in ("risk", "calibration"):
            rows, keys, _ = data.fixtures(split, PLAN, key=True)
            lex = data.dictionary(split)
            by_id = {r["id"]: r for r in rows}
            seen = Counter()
            for key in keys:
                row = by_id[key["id"]]
                if key["kind"] != "inverse" or row["cue"] != 1:
                    continue
                history = row["history"]
                def first(role):
                    return min((history.index(k), v) for k, v in lex[role].items() if k in history)[1]

                seen[key["family"], key["variant"], first(1), first(2)] += 1
            cells = product(PLAN["families"], (0, 1), (-1, 1), wire.SLOTS[:2])
            self.assertEqual(seen, {key: PLAN["splits"][split]["inverse"] // 8 for key in cells})

    def test_partial_decoy_differs_and_active_position_varies(self):
        for split, graphs in self.graphs.items():
            positions = Counter()
            for row in self.public[split]:
                label = self.labels[split][row["id"]]
                if label["kind"] != "partial" or row["cue"] != -1:
                    continue
                spans = graphs[row["id"]]["spans"]
                moves = data.dictionary(split)[2]
                choices = {moves[row["history"][a:b]] for a, b, role, *_ in spans if role == 2}
                self.assertEqual(choices, {"answer", "offer"})
                for part in spans:
                    if part[7] == 1:
                        positions[part[6]] += 1
            self.assertEqual(positions, dict.fromkeys((0, 1), PLAN["splits"][split]["partial"] // 2))

    def test_graph_maps_only_low_anchors(self):
        for split, graphs in self.graphs.items():
            low = {row["id"] for row in self.public[split] if row["cue"] == -1}
            self.assertEqual(set(graphs), low)
            for graph in graphs.values():
                self.assertEqual(set(graph), {"axes", "spans"})
                self.assertTrue(all(len(part) == 8 for part in graph["spans"]))

    def test_lexical_and_construction_novelty(self):
        by_kind = data.vocabularies()
        for name in ("pace", "move", "speaker", "revision", "construction", "explicit"):
            used = set()
            for split in self.public:
                phrases = by_kind[name][split]
                self.assertTrue(phrases)
                self.assertFalse(used.intersection(phrases))
                used.update(phrases)

    def test_source_and_scope_labels_agree_with_the_words(self):
        for split in self.graphs:
            lex = data.dictionary(split)
            for row in self.public[split]:
                if row["cue"] != -1:
                    continue
                graph = self.graphs[split][row["id"]]
                spans = graph["spans"]
                claims, authority, moves = {}, {}, {}
                for start, stop, role, pair, sign, _, block, status in spans:
                    words = row["history"][start:stop]
                    if role == 1:
                        self.assertEqual(sign, lex[1][words])
                        claims[pair] = sign, block
                    if role == 2:
                        self.assertEqual((-1, 0), (status, sign))
                        moves[pair] = lex[2][words]
                    if role in (3, 4):
                        self.assertEqual(status, lex[role][words])
                        authority.setdefault(block, []).append(status)
                self.assertEqual(set(moves), set(claims))
                for sign in (-1, 1):
                    valid = [moves[p] for p, (c, b) in claims.items() if c == sign and all(authority.get(b, []))]
                    if self.labels[split][row["id"]]["kind"] != "override":
                        ident = self.pairs[split][wire.context(row)][sign]
                        self.assertEqual(valid[0] if len(valid) == 1 else "abstain", self.labels[split][ident]["expected"])

    def test_grid_excludes_cross_world_donors(self):
        for split, annotations in self.graphs.items():
            facts = defaultdict(dict)
            for row in self.public[split]:
                if row["cue"] == -1 and (axes := annotations[row["id"]]["axes"]) is not None:
                    facts[row["facts"]][tuple(axes)] = row
            self.assertEqual(len(facts), PLAN["splits"][split]["worlds"])
            for grid in facts.values():
                self.assertEqual(len(grid), 16)
                for variant, binding, content in grid:
                    cell = grid[variant, binding, content]
                    other = grid[variant, 1 - binding, content]
                    self.assertEqual(Counter(wire.normalize(cell["history"]).split()),
                                     Counter(wire.normalize(other["history"]).split()))
                    def fillers(row):
                        return [row["history"][a:b] for a, b, role, *_ in annotations[row["id"]]["spans"] if role == 2]
                    self.assertEqual(fillers(cell), fillers(other))

    def test_all_controls_and_explicit_overrides(self):
        for split in self.private:
            counts = Counter(r["kind"] for r in self.private[split])
            for kind in wire.KINDS:
                self.assertEqual(counts[kind], PLAN["splits"][split][kind] * (8 if kind == "inverse" else 2))

    def test_blind_development_key_absent(self):
        public, private, graphs = data.bundle(PLAN, labels=False)
        self.assertFalse(private)
        self.assertEqual(public, self.public)
        self.assertEqual(graphs, self.graphs)
        with self.assertRaisesRegex(wire.Rejected, "unreleased"):
            data.fixtures("dev", PLAN, key=True)

    def test_reject_foreground_and_graph_contamination(self):
        one = self.public["train"][0]
        changed = dict(self.public)
        changed["dev"] = [r | {"user": one["user"]} for r in changed["dev"]]
        with self.assertRaises(wire.Rejected):
            wire.public_audit(changed, PLAN)
        damaged = dict(self.graphs["train"])
        ident, value = next(iter(damaged.items()))
        damaged[ident] = value | {"expected": "answer"}
        with self.assertRaisesRegex(wire.Rejected, "annotation_fields"):
            rules.structure(self.public, self.graphs | {"train": damaged})


class Risk(unittest.TestCase):
    def test_threshold_never_breaks_ties(self):
        valid = [(0.98, True, True), (0.8, True, True), (0.8, False, False)]
        threshold, result = rules.select_cut(valid, PLAN)
        self.assertEqual(threshold, .98)
        self.assertEqual(result["accepted"], 1)
        self.assertFalse(result["passed"])

    def test_upper_boundary_counts_as_safe(self):
        records = [(0.75, True, i > 0) for i in range(20)]
        threshold, result = rules.select_cut(records, PLAN)
        self.assertEqual(threshold, .75)
        self.assertEqual(result["coverage"], 1)
        self.assertTrue(result["passed"])

    def test_abstention_is_not_vacuous_success(self):
        threshold, result = rules.select_cut([(None, True, False), (0.99, False, False)], PLAN)
        self.assertIsNone(threshold)
        self.assertEqual(result["coverage"], 0)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["risk"])

    def test_unsafe_acceptance_is_counted_even_with_low_overall_error(self):
        observations = [(1., True, True)] * 200 + [(1., False, False)]
        threshold, result = rules.select_cut(observations, PLAN)
        self.assertIsNone(threshold)
        self.assertFalse(result["passed"])

    def test_bad_score_is_not_a_rejection(self):
        for value in (float("nan"), float("inf"), -.1, 1.1):
            with self.assertRaisesRegex(wire.Rejected, "risk_inputs"):
                rules.select_cut([(value, True, True)], PLAN)


def artificial():
    public, private = [], []
    for kind in wire.KINDS:
        for j in range(PLAN["splits"]["dev"][kind]):
            family = PLAN["families"][j % 4] if kind == "inverse" else "control"
            group = wire.pin(["unit", kind, j])[:32]
            for v, r, cue in product(range(2 if kind == "inverse" else 1), range(2 if kind == "inverse" else 1), (-1, 1)):
                ident = wire.pin([group, v, r, cue])[:32]
                if kind == "inverse":
                    action = wire.SLOTS[r if cue == 1 else 1 - r]
                elif kind == "same":
                    action = wire.SLOTS[j % 2]
                elif kind == "partial" and (cue == 1) == bool(j % 2):
                    action = wire.SLOTS[(j // 2) % 2]
                elif kind == "override":
                    action = wire.ACTIONS[j % 4]
                else:
                    action = "abstain"
                pair = ("a b", "b a")[r]
                public.append(dict(id=ident, facts=group, user="U", history=f"variant {v} {pair}", cue=cue))
                private.append(dict(id=ident, kind=kind, family=family, group=group, rule=r, variant=v, expected=action))
    return public, private


def predictions(public, private, changes=None):
    rows, ranks = [], {}
    changes = changes or {}
    expected = {k["id"]: base.expected(k) for k in private}
    peers = wire.public_index(public, PLAN["splits"]["dev"])
    source = {r["id"]: r for r in public}
    order = rules.shuffle(public)
    for key in private:
        ident = key["id"]
        row = source[ident]
        pair = peers[wire.context(row)]
        if key["kind"] != "override":
            ranks[ident] = {arm: .82 if arm == "records" and key["expected"] != "abstain" else None
                            for arm in PLAN["comparisons"]}
        else:
            ranks[ident] = dict.fromkeys(PLAN["comparisons"])
        for arm in PLAN["arms"]:
            signal = arm.partition("_")[0]
            if signal == "records":
                move = expected[ident]
            elif arm == "reversed":
                move = expected[pair[-row["cue"]]]
            elif arm == "shuffle":
                move = expected[pair[row["cue"] * order[ident]]]
            elif arm == "absent" and key["kind"] == "override":
                move = expected[ident]
            else:
                move = ABSTAIN
            move = changes.get((ident, arm), move)
            rows.append(dict(id=ident, arm=arm, action=move[0], route=move[1]))
    return rows, ranks


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.private = artificial()
        cls.rows, cls.ranks = predictions(cls.public, cls.private)

    def grade(self, rows=None, ranks=None):
        return score.grade(PLAN, self.public, self.private, self.rows if rows is None else rows,
                           self.ranks if ranks is None else ranks)

    def test_complete_and_matched(self):
        report = self.grade()
        self.assertTrue(report["passed"])
        self.assertEqual(report["arms"]["records"]["solved"]["inverse"], 16)
        self.assertEqual(report["paired"]["replay"]["wins"], 16)
        self.assertEqual(report["arms"]["records"]["counts"]["fixed_cue_both_correct"], 64)
        self.assertEqual(report["memory"]["records"]["accepted"], 152)
        self.assertEqual(report["memory"]["records"]["supported"], 152)
        self.assertEqual(report["memory"]["records"]["coverage"], 1)
        self.assertEqual(report["memory"]["records"]["risk"], 0)
        self.assertEqual(report["arms"]["reversed"]["solved"]["inverse"], 0)

    def test_gate_requires_calibration_and_paired_latency(self):
        report = self.grade()
        metrics = dict(selection={"records": dict(passed=True, explicit_ok=True)},
                       fit={"parameters": {"records": PLAN["records"]["max_parameters"]}},
                       cached={"records": {"p95": PLAN["runtime"]["cached_absolute_p95_max_ms"]}},
                       delta_ms={"links": {"p95": PLAN["runtime"]["cached_delta_p95_max_ms"]}},
                       audit={"records": dict(counterfactual_edit_correct=.75, irrelevant_edit_correct=.75)})
        self.assertTrue(score.combined(report, metrics, PLAN)["mechanism_supported"])
        metrics["audit"]["records"]["irrelevant_edit_correct"] = .74
        self.assertFalse(score.combined(report, metrics, PLAN)["mechanism_supported"])
        metrics["delta_ms"]["links"]["p95"] += .001
        self.assertFalse(score.combined(report, metrics, PLAN)["passed"])
        metrics["delta_ms"]["links"]["p95"] = .1
        metrics["selection"]["records"]["explicit_ok"] = False
        self.assertFalse(score.combined(report, metrics, PLAN)["passed"])

    def test_raw_gate_cannot_be_hidden_by_selected_outputs(self):
        changed = [r | {"action": "abstain", "route": "abstain"} if r["arm"] == "records_slot" else r
                   for r in self.rows]
        self.assertFalse(self.grade(changed)["passed"])

    def test_effect_must_beat_natural_replay(self):
        truth = {k["id"]: base.expected(k) for k in self.private}
        changed = [r | {"action": truth[r["id"]][0], "route": truth[r["id"]][1]} if r["arm"] == "replay"
                   else r for r in self.rows]
        self.assertFalse(self.grade(changed)["passed"])

    def test_untrusted_current_overrides_fail_closed(self):
        broken = next(k for k in self.private if k["expected"] == "stop")
        changed = [r | {"action": "offer", "route": "preference"}
                   if r["id"] == broken["id"] and r["arm"] == "absent" else r for r in self.rows]
        with self.assertRaises(wire.Rejected):
            self.grade(changed)

    def test_missing_or_mislabeled_predictions(self):
        with self.assertRaisesRegex(wire.Rejected, "prediction_count"):
            self.grade(self.rows[:-1])
        with self.assertRaisesRegex(wire.Rejected, "prediction_identity"):
            self.grade(self.rows[:-1] + [self.rows[0]])
        with self.assertRaisesRegex(wire.Rejected, "prediction_content"):
            self.grade([self.rows[0] | {"action": "answer", "route": "abstain"}] + self.rows[1:])

    def test_reversed_cue_must_match_exactly(self):
        bad = next(k for k in self.private if k["kind"] == "inverse")
        rows = [r | {"action": "abstain", "route": "abstain"}
                if r["id"] == bad["id"] and r["arm"] == "reversed" else r for r in self.rows]
        with self.assertRaisesRegex(wire.Rejected, "reverse_alignment"):
            self.grade(rows)

    def test_ranking_cannot_drop_rejections(self):
        with self.assertRaisesRegex(wire.Rejected, "risk_rows"):
            self.grade(ranks={})

    def test_missing_cue_preserves_only_current(self):
        bad = next(k for k in self.private if k["kind"] == "same")
        changed = [r | {"action": "answer", "route": "preference"}
                   if r["id"] == bad["id"] and r["arm"] == "absent" else r for r in self.rows]
        with self.assertRaisesRegex(wire.Rejected, "missing_cue"):
            self.grade(changed)


class Custody(unittest.TestCase):
    def test_remote_allowlist(self):
        forbidden = ("_data", "_job", "_score", "_toy", "_guard", "_decoder", "author", "held")
        self.assertFalse(any(k in name for k in forbidden for name in train.SOURCE))
        self.assertEqual(len(train.SOURCE), len(set(train.SOURCE)))
        self.assertTrue(all(name.endswith(".py") and Path(name).name == name for name in train.SOURCE))

    def test_attempt_spec_has_no_private_material(self):
        folder = Path("/unit")
        uploaded = {name: "a" * 64 for name in (*train.SOURCE, "dev.pem", "public.json")}
        command = job.command(folder, {"uploaded": uploaded, "job": "e" * 32}, 1800000000)
        self.assertIn("COLAB_CLI_ASSIGN_RETRIES=0", command)
        self.assertEqual(command[command.index("--account") + 1], "auto")
        self.assertEqual(command[command.index("--gpu") + 1], "T4")
        self.assertEqual(command.count("--upload"), len(uploaded))
        self.assertNotIn("--keep", command)
        self.assertNotIn("private", " ".join(command))
        self.assertNotIn("held", " ".join(command))
        self.assertNotIn("data.py", " ".join(command))

    def test_no_delivery_without_verified_source(self):
        packet = dict(plan=PLAN, job="a" * 32, lock="b" * 40, target="dev", recipients={"dev": "c" * 64})
        manifest = {"uploaded": {name: "a" * 64 for name in train.SOURCE}}
        record = dict(ok=True, stage="sealed", packet=wire.pin(packet), source_sha256={})
        record.update({name: packet[name] for name in ("job", "lock", "target", "recipients")})
        with self.assertRaisesRegex(wire.Rejected, "remote_source"):
            job.verify_result(packet, manifest, record, 1700000000)

    def test_files_are_write_once_and_digest_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "record"
            pin = job.write(path, {"n": 4})
            self.assertEqual(job.bound(path, pin), {"n": 4})
            with self.assertRaises((ValueError, FileExistsError)):
                job.write(path, {"n": 8})
            with self.assertRaises(ValueError):
                job.bound(path, "f" * 64)

    def test_source_drift_is_not_a_successful_slot(self):
        with self.assertRaisesRegex(wire.Rejected, "guard_receipt"):
            guard.guarded({"ok": False}, "toy")

    def test_checkpoint_metrics_precede_development(self):
        metrics = dict(fit={"steps": 640}, prefill={"train": {}, "dev": {}}, audit={},
                       calibration={"gate": {"value": 1}}, selection={"records": {"cut": None}})
        weights = dict(calibration=dict(temperatures={"gate": 1}, cuts={"records": None}))
        snapshot = dict(weights=weights, metrics=metrics | {"prefill": {"train": {}}})
        job.checkpoint_match(snapshot, metrics)
        with self.assertRaisesRegex(wire.Rejected, "checkpoint_metrics"):
            job.checkpoint_match(snapshot | {"metrics": metrics}, metrics)
        weights["calibration"]["cuts"]["records"] = .8
        with self.assertRaisesRegex(wire.Rejected, "checkpoint_cuts"):
            job.checkpoint_match(snapshot, metrics)

    def test_invalid_freeze_never_reaches_worker(self):
        with self.assertRaisesRegex(wire.Rejected, "freeze"):
            guard.check_freeze({}, "9" * 40, "malformed")

    def test_missing_or_conflicting_labels_cannot_cross_wire(self):
        for supervision in ({"train": [], "risk": [], "calibration": [], "audit": [], "dev": []},
                            {"train": [], "risk": [], "calibration": []}):
            packet = dict(job="a" * 32, lock="b" * 40, plan=PLAN, target="dev", recipients={"dev": "d" * 64},
                          splits=dict.fromkeys(PLAN["splits"]), supervision=supervision, annotations={}, wire={})
            with self.assertRaisesRegex(wire.Rejected, "labels"):
                train.packet_valid(packet)
        with self.assertRaisesRegex(wire.Rejected, "packet_fields"):
            train.packet_valid(packet | {"generation": "unexpected"})

    def test_study_excludes_unsupported_executables(self):
        self.assertTrue(set(PLAN["learners"]) < set(PLAN["arms"]))
        self.assertEqual(len(PLAN["arms"]), len(set(PLAN["arms"])))
        self.assertEqual(PLAN["runtime"]["attempts"], 1)
        self.assertFalse(PLAN["runtime"]["paid"])
        self.assertTrue(PLAN["isolation"]["no_held"])


class Readout(unittest.TestCase):
    def test_equal_destinations(self):
        expected = Counter({x: 3 for x in range(16)})
        arms = ("records", "replay", "opposite", "placebo")
        calls = {arm: rules.interchanges(arm) for arm in arms}
        self.assertEqual(calls["records"], calls["opposite"])
        for arm in arms:
            self.assertEqual(len(calls[arm]), PLAN["training"]["destinations_per_world"])
            for index in range(3):
                self.assertEqual(Counter(row[index] for row in calls[arm]), expected)
        for dest, key, value in calls["records"]:
            self.assertEqual(key // 4, dest // 4)
            self.assertNotEqual(dest % 4, key % 4)
            self.assertEqual(dest ^ 4, value)
        self.assertTrue(all(d == k == v for d, k, v in calls["replay"]))
        self.assertTrue(all(d == k and d ^ 8 == v for d, k, v in calls["placebo"]))
        with self.assertRaises(wire.Rejected):
            rules.interchanges("links")

    def test_cached_history_never_sees_current(self):
        token = Tokenizer()
        first = rules.render(token, ("fact", "question", "earlier request"), PLAN)
        other = rules.render(token, ("changed", "different", "earlier request"), PLAN)
        previous = rules.render(token, ("fact", "question", "new request"), PLAN)
        self.assertEqual(first.history, other.history)
        self.assertNotEqual(first.latest, other.latest)
        self.assertEqual(first.latest, previous.latest)
        self.assertNotEqual(first.history, previous.history)

    def test_the_adapter_never_emits_an_abstain_marker(self):
        tok = Tokenizer()
        plan = PLAN | {"adapter": PLAN["adapter"] | {"ids": list(tok.markers.values())}}
        self.assertIsNone(decoder.Decision(*ABSTAIN).marker(tok, plan))
        with self.assertRaises(wire.Rejected):
            decoder.Decision("stop", "preference")
        for index, action in enumerate(wire.ACTIONS):
            self.assertEqual(decoder.Decision(action, "text").marker(tok, plan), plan["adapter"]["ids"][index])

    def test_zero_new_foreground_clues(self):
        sample = {"facts": "user", "user": "ok", "history": "a b", "cue": 1, "id": "0" * 32}
        self.assertEqual(set(sample), wire.PUBLIC)
        for key in ("rule", "pair", "slot", "roles", "author", "variant", "target"):
            damaged = sample | {key: 0}
            with self.assertRaisesRegex(wire.Rejected, "public_columns"):
                wire.public_index([damaged], {"rows": 1, "unique": 1})
