import json
import time
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import reasoning_reply_sets as owner
from scripts import reasoning_reply_sets_blind as blind
from scripts import reasoning_reply_sets_data as data
from scripts import reasoning_reply_sets_score as score
from scripts import reasoning_gain_store as store


SECRET = "54" * 32
NATIVE = "8e" * 32
TEXTS = ("Explain a choice", "Congratulate", "Offer to listen", "Ask a question", "Suggest a plan")
ACTS = ("answer", "celebrate", "listen", "clarify", "advise")


def situation(i):
    return {
        "prompt": [100 + i],
        "messages": [
            {"role": "system", "content": "Help the caller."},
            {"role": "assistant", "content": f"Here is situation {i}."},
            {"role": "user", "content": "That was a surprise."},
        ],
        "references": dict(zip(data.CODES, TEXTS[:4], strict=True)) | {"fearful": "Check first"},
    }


def generated(prompts, start, end, identity, guard):
    return [
        {
            "scene": i, "native": identity, "prompt_hash": store.digest(prompts[i]), "mlx_peak_bytes": 1,
            "replies": [
                {
                    "text": text, "valid": True, "malformed": False, "capped": False, "ids": [123 + j, 248046],
                    "first_s": 0.01, "elapsed_s": 0.03, "condition": j if j < 4 else None,
                }
                for j, text in enumerate(TEXTS)
            ],
        }
        for i in range(start, end)
    ]


def panel(n):
    return {
        "scenes": [situation(i) for i in range(n)],
        "clips": [
            {"scene": i, "actor": i, "code": code, "label": label}
            for i in range(n) for label, code in (("neutral", 0), ("happy", 1), ("sad", 2))
        ],
        "primary": [[3 * i, 3 * i + 1] for i in range(n)] + [[3 * i, 3 * i + 2] for i in range(n)],
        "secondary": [[3 * i + 1, 3 * i + 2] for i in range(n)],
    }


def review(packets):
    replies = []
    for item in packets["replies"]["items"]:
        j = TEXTS.index(item["reply"])
        fit = {v: 2 if j == 4 or v == data.CODES[j] else 0 for v in blind.HYPOTHESES}
        replies.append({"id": item["id"], "facts": "supported", "action": ACTS[j], "fit": fit})
    return {
        "reviewer": {"kind": "model_proxy", "family": "toy", **dict.fromkeys(blind.ATTESTATIONS, True)},
        "hashes": blind.pack_hashes(packets),
        "situations": [
            {"id": r["id"], "policy": dict.fromkeys(blind.PAIRS, "contrast")}
            for r in packets["situations"]["items"]
        ],
        "replies": replies,
    }


def fixture(n=1):
    cohort = panel(n) | {"secret": SECRET}
    groups = generated([r["prompt"] for r in cohort["scenes"]], 0, n, NATIVE, None)
    packs = blind.packs(SECRET, cohort["scenes"], groups)
    return cohort, groups, packs


class BlindTests(unittest.TestCase):
    def test_contents_and_repeats(self):
        cohort, groups, packs = fixture(7)
        ids = []
        for section, expected in (("situations", 7), ("replies", 42)):
            items = packs[section]["items"]
            self.assertEqual(len(items), expected)
            ids.extend(r["id"] for r in items)
            for item in items:
                self.assertEqual(set(item), {"id", "conversation"} | ({"reply"} if section == "replies" else set()))
                self.assertIn(item["conversation"], [s["messages"] for s in cohort["scenes"]])
                self.assertRegex(item["id"], r"^[0-9a-f]{64}$")
        self.assertEqual(len(set(ids)), 49)
        self.assertNotIn(SECRET, json.dumps(packs))
        self.assertNotIn("Check first", json.dumps(packs))
        self.assertEqual(blind.packs(SECRET, cohort["scenes"], groups), packs)
        changed = blind.packs("a1" * 32, cohort["scenes"], groups)
        self.assertFalse(set(ids) & {row["id"] for v in changed.values() for row in v["items"]})
        self.assertEqual(blind.pack_hashes(packs), blind.pack_hashes(blind.parse(blind.pack_bytes(packs))))

    def test_order_independent_and_no_metadata(self):
        _, groups, packs = fixture()
        grades = review(packs)
        validated = blind.validate(grades, packs)
        grades["replies"].reverse()
        self.assertEqual(blind.validate(grades, packs), validated)
        submission = {k: grades[k] for k in ("reviewer", "situations", "replies")}
        self.assertEqual(blind.parse(blind.grade_bytes(packs, **submission)), grades)
        _, _, audit = blind.join(SECRET, groups, validated)
        self.assertEqual(audit["repeat_agreement"], 1)
        self.assertEqual(audit["natural_duplicate_slots"], 0)
        cohort = panel(1)
        cohort["scenes"][0]["messages"][0]["route"] = 0
        with self.assertRaises(ValueError):
            blind.packs(SECRET, cohort["scenes"], groups)

    def test_strict_schema(self):
        _, _, packs = fixture()
        edits = [
            lambda g: g["reviewer"].update(family="Qw-en-3"),
            lambda g: g["reviewer"].update(no_reference=False),
            lambda g: g["reviewer"].update(isolated=1),
            lambda g: g["hashes"].update(replies="0" * 64),
            lambda g: g["situations"][0]["policy"].pop(blind.PAIRS[0]),
            lambda g: g["replies"].pop(),
            lambda g: g["replies"][0].update(id=g["replies"][1]["id"]),
            lambda g: g["replies"][0].update(code=1),
            lambda g: g["replies"][0].update(facts="okay"),
            lambda g: g["replies"][0]["fit"].update(angry=True),
            lambda g: g["replies"][0]["fit"].update(angry=2.0),
        ]
        for edit in edits:
            grades = review(packs)
            edit(grades)
            with self.assertRaises(ValueError):
                blind.validate(grades, packs)
        for raw in (b'{"id":"1","id":"2"}', b'{"v":NaN}'):
            with self.assertRaises(ValueError):
                blind.parse(raw)

    def test_conflicting_repeat_blocks_all_natural_copies(self):
        cohort, groups, _ = fixture()
        for row in groups[0]["replies"]:
            row["text"] = TEXTS[0]
        packs = blind.packs(SECRET, cohort["scenes"], groups)
        grades = review(packs)
        grades["replies"][-1]["facts"] = "uncertain"
        _, joined, audit = blind.join(SECRET, groups, blind.validate(grades, packs))
        self.assertEqual((audit["natural_duplicate_slots"], audit["conflicting_groups"]), (4, 1))
        self.assertTrue(all(r["conflict"] for r in joined[0]))


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.groups, packets = fixture()
        self.grades = blind.validate(review(packets), packets)

    def result(self, refs=False):
        return score.score(self.panel, self.groups, self.grades, refs, lambda: None)["primary"]

    def test_direct_swapped_no_code_and_reference_bounds(self):
        report = self.result(True)
        self.assertEqual(report["identical_take_reuses"], 1)
        self.assertEqual(report["bounds_and_misses"]["optimistic_train_best_shared_codes"], 2)
        self.assertEqual(report["bounds_and_misses"]["outcomes"], {"routed_success": 2})
        for name in score.ARMS:
            hits = 0 if name in ("full_pair_swap", "text_bypass") else 2
            self.assertEqual(report["arms"][name]["contrast"]["hits"], hits)
            self.assertEqual(report["authored_reference_chrf_only"]["arms"][name]["both"], hits)
        self.assertEqual(report["authored_reference_chrf_only"]["oracle_both"][4], 2)

    def test_same_code_and_unsupported_projection(self):
        self.panel["clips"][1]["code"] = 0
        self.panel["clips"][2]["label"] = "fearful"
        result = self.result()
        self.assertEqual(result["arms"]["forced_exact"]["unavailable"], 1)
        self.assertEqual(result["arms"]["forced_projected"]["contrast"]["hits"], 1)
        self.assertEqual(result["bounds_and_misses"]["route_collisions"], 1)
        self.assertEqual(result["bounds_and_misses"]["outcomes"]["exact_success_lost_by_router"], 1)
        self.assertEqual(result["bounds_and_misses"]["four"]["raw_distinct_valid_all"], 2)

    def test_invariant_and_unknown_are_separate(self):
        policy = next(iter(self.grades["situations"].values()))["policy"]
        policy["happy|neutral"] = "invariant"
        policy["neutral|sad"] = "uncertain"
        result = self.result()
        self.assertEqual(result["policy_counts"], {"contrast": 0, "invariant": 1, "uncertain": 1})
        self.assertIsNone(result["bounds_and_misses"]["optimistic_train_best_shared_codes"])
        self.assertIsNone(result["arms"]["hard_acoustic"]["contrast"]["macro"]["scene"]["mean"])
        self.assertEqual(result["arms"]["hard_acoustic"]["invariant"]["changed_action"], 1)
        self.assertEqual(result["arms"]["text_bypass"]["invariant"]["invariant_exact"], 1)

    def test_invalid_conflicting_ties_and_wrong_fact_cannot_pass(self):
        _, candidates, _ = blind.join(SECRET, self.groups, self.grades)
        left, right = candidates[0][:2]
        self.assertTrue(score._pair(left, right, "neutral", "happy")["strict"])
        for edit in (
            lambda r: r.update(valid=False),
            lambda r: r.update(conflict=True),
            lambda r: r["grade"].update(facts="unsupported"),
            lambda r: r["grade"].update(action="answer"),
            lambda r: r["grade"].update(action="uncertain"),
            lambda r: r["grade"]["fit"].update(neutral=None),
            lambda r: r["grade"]["fit"].update(neutral=2),
            lambda r: r["grade"]["fit"].update(happy=1),
        ):
            changed = deepcopy(right)
            edit(changed)
            self.assertFalse(score._pair(left, changed, "neutral", "happy")["strict"])
        self.groups[0]["replies"][0].update(valid=False, capped=True)
        report = self.result(True)
        self.assertEqual(report["n"], 2)
        self.assertEqual(report["arms"]["hard_acoustic"]["all_pairs"]["valid"], 0)
        self.assertEqual(report["authored_reference_chrf_only"]["arms"]["hard_acoustic"]["valid"], 0)

    def test_crossed_joins(self):
        rows = self.groups[0]["replies"]
        rows[1], rows[2] = rows[2], rows[1]
        with self.assertRaises(ValueError):
            self.result()
        rows[1], rows[2] = rows[2], rows[1]
        self.groups[0]["prompt_hash"] = "bad"
        with self.assertRaises(ValueError):
            self.result()
        self.groups[0]["prompt_hash"] = store.digest(self.panel["scenes"][0]["prompt"])
        self.panel["clips"][1]["actor"] = 5
        with self.assertRaises(ValueError):
            self.result()

    def test_whitespace_is_neither_exact_nor_a_meaningful_alternative(self):
        _, candidates, _ = blind.join(SECRET, self.groups, self.grades)
        left, right = candidates[0][:2]
        row = score._pair(left, right | {"text": left["text"] + " "}, "neutral", "happy")
        self.assertFalse(row["same_text"])
        self.assertFalse(row["distinct_valid"])
        self.assertFalse(row["strict"])

    def test_assignment_ceiling_not_pair_oracle(self):
        x = (0, "neutral", "happy")
        y = (1, "neutral", "happy")
        cells = {x: {"table": {(0, 1): {"strict": True}}}, y: {"table": {(2, 1): {"strict": True}}}}
        self.assertEqual(score._best_shared(cells, {x: 10, y: 8}), 10)


class NativeStubTests(unittest.TestCase):
    def test_only_paired_train_lines_reach_the_parser(self):
        sample = {"split": "train", "pair_id": "train_cremad_1001_ABC_neutral_vs_happy"}
        source = [
            store.encode(sample | {"split": "test"}),
            store.encode(sample | {"pair_id": None}),
            store.encode(sample | {"pair_id": "train_not_studio"}),
            store.encode(sample | {"pair_id": "test_cremad_1001_ABC_neutral_vs_happy"}),
            json.dumps(sample).encode(),
            b'{"split":"val","invalid":',
        ]
        self.assertEqual([json.loads(line) for line in data.train_lines(source)], [sample])

    def test_stream_and_invalid_retention(self):
        def run(ids, reason="stop"):
            events = [
                SimpleNamespace(
                    index=i, token_id=t, is_stop=t in data.STOPS,
                    finish_reason=reason if i == len(ids) - 1 else None,
                )
                for i, t in enumerate(ids)
            ]
            stream = Mock(return_value=nullcontext(events))
            model = SimpleNamespace(
                model=SimpleNamespace(stream=stream),
                vocab=SimpleNamespace(decode=lambda values, **options: " hello " if values else ""),
            )
            value = data.decode(model, [10], None, lambda: None)
            stream.assert_called_once_with([10], None, data.STOPS, 40)
            return value

        self.assertEqual(run([8, 248046])["text"], " hello ")
        self.assertTrue(run([8] * 39 + [248044])["valid"])
        self.assertFalse(run([248046])["valid"])
        self.assertFalse(run([8] * 40, "length")["valid"])
        malformed = run([248055, 248046])
        self.assertFalse(malformed["valid"])
        self.assertEqual(malformed["text"], " hello ")

    def test_no_shifted_code_order_or_partial_exposure(self):
        model = SimpleNamespace(identity=NATIVE, mx=SimpleNamespace(get_peak_memory=lambda: 0))
        guard = Mock()
        guard.left.return_value = 60
        prompts = [[i] for i in range(7)]
        with patch("scripts.reasoning_gain_apple.apple", return_value=nullcontext(model)), patch.object(
            data, "decode", side_effect=lambda m, p, code, g: code
        ):
            rows = data.generate(prompts, 1, 3, NATIVE, guard)
            self.assertEqual(rows[0]["replies"], [0, 1, 2, 3, None])
            self.assertEqual([r["scene"] for r in rows], [1, 2])
            with self.assertRaises(ValueError):
                data.generate(prompts, 0, 1, "different", guard)


class CustodyTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        root = Path(folder).resolve()
        self.enterContext(patch.object(owner, "ROOT", root / "private"))
        self.enterContext(patch.object(owner, "receipt", lambda stage: root / "public" / f"{stage}.json"))
        self.enterContext(patch.object(owner, "contract", return_value=({"generator": {"native": NATIVE}}, "pin")))
        self.enterContext(patch.object(owner, "committed", store.read))
        self.enterContext(patch.object(owner.original, "_identity", return_value="test"))
        self.enterContext(patch.object(data, "prepare", return_value=panel(7)))
        self.generate = self.enterContext(patch.object(data, "generate", side_effect=generated))
        self.enterContext(patch.object(store, "rss", return_value=1000))
        guard = Mock(start=time.monotonic())
        guard.left.return_value = 60
        guard.bounded.side_effect = lambda seconds: nullcontext()
        self.enterContext(patch.object(store, "Guard", return_value=guard))
        self.enterContext(owner.exclusive())

    def launch(self, stage, scripts=7, refs=False):
        return owner.run(stage, "2099-01-01T00:00:00Z", scripts, refs)

    def test_full_chain_interrupt_and_grade_pin(self):
        self.assertTrue(self.launch("prepare")["passed"])
        self.assertEqual(self.launch("generate", 2)["state"], "partial")
        self.assertFalse(owner.receipt("generate").exists())
        self.assertFalse((owner.ROOT / "blind/replies.json").exists())
        with self.assertRaises(ValueError):
            self.launch("blind")
        self.generate.side_effect = MemoryError()
        self.assertEqual(self.launch("generate")["state"], "interrupted")
        self.generate.side_effect = generated
        self.assertTrue(self.launch("generate")["passed"])
        self.assertEqual(self.generate.call_args.args[1], 2)
        self.assertTrue(self.launch("blind")["passed"])
        grades = review(owner._packets())
        path = owner.ROOT / "owner/grades.json"
        store.save(path, store.encode(grades))
        self.assertTrue(self.launch("seal")["passed"])
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            self.launch("score")
        path.write_bytes(raw)
        self.assertTrue(self.launch("score", refs=True)["passed"])
        result = json.loads(owner.receipt("score").read_bytes())
        self.assertEqual(result["evidence"]["aggregate"]["primary"]["n"], 14)
        for name in owner.LIMITS:
            proof = owner.receipt(name).read_text()
            self.assertFalse(any(value in proof for value in TEXTS))
            self.assertNotIn("situation 0", proof)
        with self.assertRaises(ValueError):
            self.launch("score", refs=True)

    def test_changed_input_or_runtime_stops_resume(self):
        self.launch("prepare")
        self.launch("generate", 1)
        with patch.object(owner.original, "_identity", return_value="changed"), self.assertRaises(ValueError):
            self.launch("generate")
        path = owner.ROOT / "owner/prompts.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.launch("generate")
        self.assertEqual(self.generate.call_count, 1)

    def test_unsealed_and_bad_review_input(self):
        self.launch("prepare")
        self.launch("generate")
        self.launch("blind")
        with self.assertRaises(FileNotFoundError):
            self.launch("score")
        store.save(owner.ROOT / "owner/grades.json", b"{}")
        with self.assertRaises(ValueError):
            self.launch("seal")
        self.assertFalse((owner.ROOT / "journal/seal").exists())

    def test_resource_and_nonresource_faults(self):
        self.assertTrue(owner._interruption(store.WindowEnd()))
        self.assertFalse(owner._interruption(ValueError("integrity")))
        self.launch("prepare")
        self.generate.side_effect = ValueError("not public")
        result = self.launch("generate")
        self.assertEqual(result["failure"]["kind"], "ValueError")
        self.assertNotIn("not public", str(result))
        with self.assertRaises(ValueError):
            self.launch("generate")
