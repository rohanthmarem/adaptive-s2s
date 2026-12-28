import base64
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reasoning_binding_score as base
from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_data as data
from scripts import reasoning_links_decoder as decoder
from scripts import reasoning_links_guard as guard
from scripts import reasoning_links_job as job
from scripts import reasoning_links_score as score
from scripts import reasoning_links_toy as toy
from scripts import reasoning_links_train as train
from scripts import reasoning_links_wire as links

PLAN = wire.parse(guard.read(guard.REGISTRY / "protocol.json"))
ABSTAIN = ("abstain", "abstain")


def surface(text):
    return " ".join(text.replace("~", "").split())


def vocabulary(banks, values):
    result = {}
    for bank in banks:
        for row in bank["train"]:
            for item, value in zip(row, values, strict=True):
                key = surface(item)
                if result.setdefault(key, value) != value:
                    raise AssertionError("ambiguous wording")
    return result


def reconstruct(text, spans, conditions, actions, authority):
    fields = []
    for start, end, role, pair, sign, _ in spans:
        tag = (role, pair, sign)
        if fields and fields[-1][0] == tag:
            fields[-1] = tag, fields[-1][1], end
        else:
            fields.append((tag, start, end))
    clauses, instructions, labels = {}, {}, {}
    for i, ((role, pair, sign), start, end) in enumerate(fields):
        literal = text[start:end]
        if role == 1:
            if conditions[literal] != sign:
                raise AssertionError("condition polarity")
            clauses[pair] = (i, sign)
        elif role == 2:
            instructions[pair] = (i, actions[literal])
        else:
            labels[i] = authority[literal]

    def applies(pos):
        if not labels:
            return True
        key = max(i for i in labels if i < pos) if 0 in labels else min(i for i in labels if i > pos)
        return labels[key]

    moves = {}
    for pair, (i, sign) in clauses.items():
        j, action = instructions[pair]
        if applies(i) != applies(j):
            raise AssertionError("mismatched authority")
        if applies(i):
            if sign in moves:
                raise AssertionError("conflicting assignment")
            moves[sign] = action
    return moves


class Construction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.keys, cls.annotations = data.fixtures("train")
        _, cls.labels, cls.groups, cls.families = links.split_key(cls.rows, cls.keys, "train", PLAN)

    def test_frozen_contract(self):
        path = guard.ROOT / PLAN["author_contract"]["file"]
        contract = wire.parse(guard.read(path))
        self.assertEqual(guard.blob(guard.read(path)), PLAN["author_contract"]["blob"])
        self.assertEqual(set(contract["public_keys"]), wire.PUBLIC)
        self.assertEqual(set(contract["private_keys"]), wire.KEY | {"family"})
        self.assertEqual(contract["study"], PLAN["study"])
        self.assertEqual(contract["constraints"]["rows"], PLAN["splits"]["held"]["rows"])
        self.assertEqual(list(data.FAMILIES), PLAN["families"])
        self.assertEqual(set(contract["prediction_keys"]), {"id", "arm", "action", "route"})
        self.assertEqual(len(PLAN["arms"]), len(set(PLAN["arms"])))

    def test_reserved_condition_and_action_wordings(self):
        for family in ((data.PACE, data.NEGATIVE_PACE), (data.MOVES, data.NEGATED)):
            prior = set()
            for split in ("train", "calibration", "dev"):
                phrases = {wire.normalize(surface(item)) for bank in family for pair in bank[split] for item in pair}
                self.assertTrue(phrases)
                self.assertFalse(prior.intersection(phrases))
                prior.update(phrases)

    def test_graph_matches_all_train_rules(self):
        conditions = vocabulary((data.PACE, data.NEGATIVE_PACE), (1, -1))
        actions = vocabulary((data.MOVES, data.NEGATED), wire.SLOTS[:2])
        authority = vocabulary((data.TWO_SPEAKERS, data.TWO_TIMES, data.AFTER_SPEAKERS, data.AFTER_CHANGES),
                               (True, False))
        authority.update(vocabulary((data.INACTIVE, data.RETRACT), (False,) * 4))
        seen = Counter()
        for row in self.rows:
            label = self.labels[row["id"]]
            if label["kind"] == "override":
                continue
            text = row["history"]
            graph = self.annotations[wire.pin(text)]
            actual = reconstruct(text, graph, conditions, actions, authority)
            self.assertEqual(label["expected"], actual.get(row["cue"], "abstain"))
            seen[label["kind"]] += 1
        self.assertEqual(seen, dict(inverse=1024, same=512, partial=512, invalid=512))

    def test_structure_never_labels_the_action(self):
        moves = vocabulary((data.MOVES, data.NEGATED), wire.SLOTS[:2])
        seen = set()
        for name, pairs in ((data.MOVES, (0, 1)), (data.NEGATED, (0, 1))):
            for pair in name["train"]:
                for k in pairs:
                    phrase = data.phrase(pair[k], 2, 0)
                    self.assertTrue(all(x[2:5] == [2, 0, 0] for x in phrase.spans))
                    seen.add(moves[phrase.text])
        self.assertEqual(seen, set(wire.SLOTS[:2]))

    def test_both_signs_both_assignments(self):
        checks = Counter()
        for key, rows in self.groups.items():
            if rows[0]["kind"] != "inverse":
                continue
            for cue in (-1, 1):
                for v in (0, 1):
                    a, b = [r for r in rows if r["cue"] == cue and r["variant"] == v]
                    self.assertEqual((a["facts"], a["user"]), (b["facts"], b["user"]))
                    self.assertNotEqual(a["expected"], b["expected"])
                    self.assertEqual(Counter(wire.normalize(a["history"]).split()),
                                     Counter(wire.normalize(b["history"]).split()))
                    checks[self.families[key]] += 1
        self.assertEqual(checks, dict.fromkeys(data.FAMILIES, 128))

    def test_no_training_key_for_inference(self):
        public, keys, graph = data.fixtures("train", include_key=False)
        self.assertEqual(public, self.rows)
        self.assertEqual(keys, [])
        self.assertEqual(graph, self.annotations)
        with self.assertRaisesRegex(wire.Rejected, "unreleased"):
            data.fixtures("held")

    def test_public_supervision_fails_closed(self):
        leaked = self.rows[0] | {"family": "order"}
        with self.assertRaisesRegex(wire.Rejected, "public_columns"):
            wire.public_index([leaked, *self.rows[1:]], PLAN["splits"]["train"])
        with self.assertRaisesRegex(wire.Rejected, "annotation_scope"):
            links.check_annotations(self.rows, {})
        with self.assertRaisesRegex(wire.Rejected, "span_range"):
            links.validate_graph("ab", [[0, 2, 1, 0, 1, 0], [1, 2, 2, 0, 0, 0]])
        with self.assertRaisesRegex(wire.Rejected, "extra_sign"):
            links.validate_graph("ab", [[0, 1, 1, 0, 1, 0], [1, 2, 2, 0, 1, 0]])
        with self.assertRaisesRegex(wire.Rejected, "incomplete"):
            links.validate_graph("ab", [[0, 1, 1, 0, 1, 0], [1, 2, 2, 1, 0, 0]])

    def test_sign_flip_is_not_a_paraphrase(self):
        i = next(i for i, r in enumerate(self.keys) if r["kind"] == "inverse")
        broken = self.keys.copy()
        broken[i] = broken[i] | {"expected": "offer" if broken[i]["expected"] == "answer" else "answer"}
        with self.assertRaisesRegex(wire.Rejected, "orientation"):
            links.split_key(self.rows, broken, "train", PLAN)
        broken[i] = self.keys[i] | {"family": "control"}
        with self.assertRaisesRegex(wire.Rejected, "family"):
            links.split_key(self.rows, broken, "train", PLAN)


def artificial(split):
    shape = PLAN["splits"][split]
    public, keys = [], []
    for kind in wire.KINDS:
        for j in range(shape[kind]):
            group = wire.pin(["unit", kind, j])[:32]
            family = PLAN["families"][j % 4] if kind == "inverse" else "control"
            for v in range(2 if kind == "inverse" else 1):
                for rule in range(2 if kind == "inverse" else 1):
                    for cue in (-1, 1):
                        ident = wire.pin([group, v, rule, cue])[:32]
                        if kind == "inverse":
                            action = wire.SLOTS[rule if cue == 1 else 1 - rule]
                        elif kind == "same":
                            action = wire.SLOTS[j % 2]
                        elif kind == "partial" and (cue == 1) == bool(j % 2):
                            action = wire.SLOTS[(j // 2) % 2]
                        elif kind == "override":
                            action = wire.ACTIONS[j % 4]
                        else:
                            action = "abstain"
                        public.append(dict(id=ident, facts=f"unit {kind} {j}", user="u", history=f"t {v} {rule}", cue=cue))
                        keys.append(dict(id=ident, kind=kind, family=family, group=group, rule=rule, variant=v,
                                         expected=action))
    return public, keys


def predicted(public, keys, changes=None, tie=None):
    target = {r["id"]: base.expected(r) for r in keys}
    values = {(ident, arm): move if arm.partition("_")[0] in ("links", tie) else ABSTAIN
              for ident, move in target.items() for arm in PLAN["arms"]}
    values.update(changes or {})
    ids = {(wire.context(r), r["cue"]): r["id"] for r in public}
    for row in public:
        partner = ids[wire.context(row), -row["cue"]]
        values[row["id"], "reversed"] = values[partner, "links"]
    return [dict(id=i, arm=arm, action=a, route=r) for (i, arm), (a, r) in values.items()]


class Grading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.keys = artificial("dev")
        cls.first = [r["id"] for r in cls.keys if r["kind"] == "inverse" and (r["variant"], r["rule"]) == (0, 0)][::2]

    def grade(self, changes=None, tie=None):
        outputs = predicted(self.rows, self.keys, changes, tie)
        return score.grade(PLAN, "dev", self.rows, self.keys, outputs)

    def test_ideal_and_no_audio(self):
        report = self.grade()
        self.assertTrue(report["passed"] and report["beats_unlinked"])
        self.assertEqual(report["arms"]["links"]["counts"]["correct"], 192)
        self.assertEqual(report["arms"]["links_slot"]["counts"]["rows"], 176)
        self.assertEqual(report["arms"]["mute"]["solved"]["inverse"], 0)
        self.assertEqual(report["arms"]["reversed"]["counts"]["fixed_cue_both_reversed"], 64)
        self.assertEqual(report["pace_ablation_checks"], 96)
        self.assertEqual(report["paired"]["binding"]["net"], 16)

    def test_tied_baseline_blocks_release(self):
        self.assertFalse(self.grade(tie="binding")["passed"])
        matched = self.grade(tie="unlinked")
        self.assertTrue(matched["passed"])
        self.assertFalse(matched["beats_unlinked"])

    def test_exact_discordant_tail(self):
        table = base.paired(set(range(9)), set(range(3)))
        self.assertEqual((table["concordant_pass"], table["net"]), (3, 6))
        self.assertEqual(table["two_sided_p"], .03125)
        self.assertEqual(base.paired({1}, {2})["two_sided_p"], 1.)

    def test_distinguish_failure_modes(self):
        changes = {}
        for i, blocked in enumerate((("", "_gate_only"), ("", "_slot_only"), ("", "_slot_only", "_gate_only"),
                                     ("", "_raw", "_slot_only", "_gate_only"),
                                     ("", "_raw", "_slot", "_slot_only", "_gate_only"))):
            for suffix in blocked:
                changes[self.first[i], "links" + suffix] = ABSTAIN
        report = self.grade(changes)
        self.assertEqual(report["fixed_cue_failure_path"]["links"],
                         dict(wrong_slot=1, wrong_current=1, gate_threshold=1, slot_threshold=1,
                              both_thresholds=1, survived=59))
        with self.assertRaisesRegex(wire.Rejected, "diagnostic_order"):
            self.grade({(self.first[0], "links_raw"): ABSTAIN})

    def test_family_miss_blocks_pooled_success(self):
        changes = {(self.first[j], "links" + suffix): ABSTAIN for j in (0, 4, 8) for suffix in ("", "_gate_only")}
        gates = self.grade(changes)["gates"]
        self.assertTrue(gates["inverse"] and gates["links_fixed_swap"])
        self.assertFalse(gates["families"])

    def test_unsupported_and_override_gates(self):
        no = next(k["id"] for k in self.keys if k["kind"] == "partial" and k["expected"] == "abstain")
        stop = next(k["id"] for k in self.keys if k["expected"] == "stop")
        report = self.grade({(no, "links"): ("answer", "preference"), (stop, "links"): ("offer", "preference")})
        for gate in ("unsupported_accepted", "override_via_preference", "missed_stop"):
            self.assertFalse(report["gates"][gate])
        self.assertFalse(report["passed"])

    def test_duplicate_or_missing_decisions(self):
        rows = predicted(self.rows, self.keys)
        with self.assertRaisesRegex(wire.Rejected, "prediction_count"):
            score.grade(PLAN, "dev", self.rows, self.keys, rows[:-1])
        with self.assertRaisesRegex(wire.Rejected, "prediction_identity"):
            score.grade(PLAN, "dev", self.rows, self.keys, [rows[1], *rows[1:]])
        with self.assertRaisesRegex(wire.Rejected, "mute_depends_on_pace"):
            self.grade({(self.first[0], "mute"): ("offer", "preference")})

    def test_standalone_evaluator_pins_before_join(self):
        rows, labels = artificial("held")
        outputs = predicted(rows, labels)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            args = SimpleNamespace(**{k: root / k for k in ("protocol", "public", "key", "predictions", "lock")})
            lock = dict(split="held", complete=True, dev_won_control=True)
            for k, module in (("score", score), ("wire", wire), ("base_score", base), ("link_wire", links)):
                lock[k] = wire.sha(Path(module.__file__).read_bytes())
            for name, content in (("protocol", wire.raw(PLAN)), ("public", wire.jsonl(rows)),
                                  ("key", wire.jsonl(labels)), ("predictions", wire.jsonl(outputs))):
                getattr(args, name).write_bytes(content)
                lock[name] = wire.sha(content)
            args.lock.write_bytes(wire.raw(lock))
            args.lock_sha256 = wire.pin(lock)
            report = score.grade_external(args)
            self.assertTrue(report["passed"] and report["mechanism_supported"])
            args.key.unlink()
            args.predictions.write_bytes(b"changed")
            with self.assertRaisesRegex(wire.Rejected, "digest"):
                score.grade_external(args)


class Publication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.inputs, cls.aligned, cls.tokenizer = toy.packet(PLAN)

    def test_annotated_offsets_only_on_training(self):
        frames, _ = self.inputs["train"]
        self.assertEqual([f.stop - f.start for f in frames], [len(t) for t in self.aligned])
        self.assertTrue(all({1, 2} <= {row[0] for row in target} for target in self.aligned))
        self.assertEqual(set(self.record["supervision"]), {"train", "calibration"})
        train.packet_valid(self.record)
        with self.assertRaisesRegex(wire.Rejected, "labels"):
            train.packet_valid(self.record | {"supervision": self.record["supervision"] | {"dev": []}})
        with self.assertRaisesRegex(wire.Rejected, "warm_start"):
            train.packet_valid(self.record | {"weights": {}})
        with self.assertRaisesRegex(wire.Rejected, "annotation_scope"):
            train.packet_valid(self.record | {"annotations": {}})

    def test_inference_packet_rejects_training_signals(self):
        weights = {"temperatures": {}, "state": {}}
        packet, _, aligned, _ = toy.packet(PLAN, target="held", weights=weights)
        self.assertIsNone(aligned)
        self.assertEqual(packet["supervision"], {})
        with self.assertRaisesRegex(wire.Rejected, "held_annotations"):
            train.packet_valid(packet | {"annotations": self.record["annotations"]})
        with self.assertRaisesRegex(wire.Rejected, "labels"):
            train.packet_valid(packet | {"supervision": self.record["supervision"]})

    def test_offset_gaps_cannot_drop_words(self):
        tok = toy.Tokenizer()
        text = ("f", "u", "blue go")
        frame = wire.render(tok, self.record["template"], text)
        graph = [[0, 4, 1, 0, -1, 0], [5, 7, 2, 0, 0, 0]]
        self.assertEqual(links.aligned(tok, self.record["template"], text, frame, graph),
                         [[1, 0, -1, 0], [2, 0, 0, 0]])

        class Gap(toy.Tokenizer):
            def __call__(self, *args, **kwargs):
                values = super().__call__(*args, **kwargs)
                start, end = values["offset_mapping"][frame.start]
                values["offset_mapping"][frame.start] = (start + 1, end)
                return values

        with self.assertRaisesRegex(wire.Rejected, "unrepresented_span"):
            links.aligned(Gap(), self.record["template"], text, frame, graph)

    def test_decision_marker_contract(self):
        for i, action in enumerate(wire.ACTIONS):
            choice = decoder.Decision(action, "text")
            self.assertEqual(choice.marker(self.tokenizer, self.record["plan"]), i + 1)
        with self.assertRaisesRegex(wire.Rejected, "decision"):
            decoder.Decision("stop", "preference")
        with decoder.conditioned(None, None, decoder.Decision(*ABSTAIN), PLAN, None) as result:
            self.assertIsNone(result)

    def test_runtime_and_upload_boundaries(self):
        hashes = {k: "1" * 64 for k in train.SOURCE}
        hashes.update({"dev.pem": "2" * 64, "public.json": "3" * 64})
        entry = job.entry(hashes)
        compile(entry, "entry.py", "exec")
        args = job.command(Path("/mock"), {"uploaded": hashes, "job": "a" * 32}, 999)
        uploaded = [args[i + 1].split(":/content/")[-1] for i, v in enumerate(args) if v == "--upload"]
        self.assertEqual(set(uploaded), set(hashes))
        self.assertFalse(any(x in " ".join(args) for x in ("_private", "key.jsonl", "score.py", "_data.py")))
        self.assertEqual(args[args.index("--account") + 1], "auto")
        self.assertEqual(args[args.index("--gpu") + 1], "T4")
        self.assertEqual(args[-2:], [hashes["public.json"], "999"])

    def test_refuse_unverified_source_or_memory_guard(self):
        with self.assertRaisesRegex(wire.Rejected, "registration"):
            guard.registered("0" * 40)
        fake = dict(pin="p", stage="toy", ok=True, freeze="f", max_pressure=1, growth_mib=0, new_swapouts=0,
                    min_gib=8, peak_mib=500, samples=6, stable_seconds=5., pool_checked_utc="test", result={})
        with patch.object(guard, "read", return_value=wire.raw(fake)):
            self.assertEqual(guard.receipt("toy", "p", "f"), {})
        for field, bad in (("max_pressure", 2), ("growth_mib", .1), ("new_swapouts", 1), ("min_gib", 6.99),
                           ("peak_mib", 601), ("stable_seconds", 4.99)):
            with patch.object(guard, "read", return_value=wire.raw(fake | {field: bad})):
                with self.assertRaisesRegex(wire.Rejected, "guard_receipt"):
                    guard.receipt("toy", "p", "f")

    def result(self):
        record = self.record
        source = {k: "1" * 64 for k in train.SOURCE}
        tokens = record["wire"]["tokens"]
        envelope = dict(ciphertext=base64.b64encode(b"unit").decode(), ciphertext_sha256=wire.sha(b"unit"),
                        plaintext_sha256="b" * 64)
        value = dict(ok=True, stage="sealed", packet=wire.pin(record), source_sha256=source,
                     wire_pin=wire.pin(record["wire"]), revision=PLAN["revision"], transformers=PLAN["transformers"],
                     device="test T4", initial_free=12 * 2 ** 30, peak_bytes=4 * 2 ** 30, started=110., finished=125.,
                     state="b" * 64, count=len(record["splits"]["dev"]) * len(PLAN["arms"]),
                     steps={k: v["batches"] for k, v in tokens.items()} | {"fit": record["plan"]["training"]["epochs"]},
                     sealed={"dev": envelope, "checkpoint": envelope})
        return {"uploaded": source, "job": record["job"]}, value | {
            k: record[k] for k in ("job", "lock", "target", "recipients")
        }

    def test_reject_incomplete_or_misattributed_returns(self):
        manifest, value = self.result()
        job.verify_result(self.record, manifest, value, 1000)
        for field, invalid in (("count", 0), ("job", "x"), ("steps", {}), ("sealed", {}), ("source_sha256", {}),
                               ("wire_pin", "x"), ("peak_bytes", 9 * 2 ** 30), ("finished", 1001)):
            with self.assertRaises(wire.Rejected):
                job.verify_result(self.record, manifest, value | {field: invalid}, 1000)

    def test_attempt_is_unique_and_result_is_bound_before_decryption(self):
        manifest, value = self.result()
        pin = self.record["lock"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            manifest["uploaded"] = manifest["uploaded"] | {"public.json": wire.pin(self.record)}
            args = SimpleNamespace(pin=pin, target="dev", stage_pin="c" * 64, missing_return=False)
            with patch.object(job, "home", return_value=folder), patch.object(job, "staged",
                        return_value=(folder, manifest, self.record)), patch.object(job.time, "time", return_value=100.):
                issued = job.issue(args)
                self.assertFalse(issued["executed"])
                with self.assertRaises(FileExistsError):
                    job.issue(args)
                args.attempt_pin = issued["attempt_pin"]
                path = folder / "return.json"
                path.write_bytes(wire.raw(value))
                with patch.object(job.proof, "decrypt", side_effect=AssertionError("early_decrypt")):
                    receipt = job.lock(args)
                    self.assertTrue(receipt["complete"])
                    job.locked(pin, "dev", receipt["prediction_pin"])
                    path.write_bytes(b"tampered")
                    with self.assertRaises(ValueError):
                        job.locked(pin, "dev", receipt["prediction_pin"])

    def test_new_code_parses_without_loading_ml(self):
        packages = {"torch", "transformers", "numpy"}
        before = packages.intersection(sys.modules)
        metadata = wire.parse(guard.read(guard.REGISTRY / "checks.json"))
        for name in metadata["source_git_blobs"]:
            if "reasoning_links" in name and name.endswith(".py"):
                compile(guard.read(guard.ROOT / name), name, "exec")
        self.assertEqual(before, packages.intersection(sys.modules))
