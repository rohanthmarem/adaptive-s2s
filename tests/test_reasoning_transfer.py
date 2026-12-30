import json
import time
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import reasoning_gain_store as store
from scripts import reasoning_reply_sets_blind as blind
from scripts import reasoning_transfer as owner
from scripts import reasoning_transfer_data as data
from scripts import reasoning_transfer_decode as decoder
from scripts import reasoning_transfer_review as review


KEY = "87" * 32
NATIVE = "a5" * 32
BASE = "Consider writing down your next step."
DIRECT = "I hear you."
CHANGE = "Congratulations on this news!"
REVIEWER = {"kind": "human", "family": "human", **dict.fromkeys(blind.ATTESTATIONS, True)}
PROTOCOL = {"words": list(data.WORDS), "request": "Repeat only {word}.", "ack": "All right."}


def render(*, system_prompt, history, user_text, num_audio_tokens):
    if num_audio_tokens != 0:
        raise ValueError("Unexpected audio")
    return list(bytes.fromhex(store.digest([system_prompt, history, user_text])))


def scene(i):
    messages = [
        {"role": "system", "content": "Respond to the caller."},
        {"role": "assistant", "content": f"Has there been any news about event{i}?"},
        {"role": "user", "content": f"I finally heard about event{i}."},
    ]
    return {
        "messages": messages,
        "prompt": data._ids(render, messages),
        "references": {"neutral": f"Would you like help with booking {500+i}?",
                       "happy": f"The orange theatre opens near station {700+i}.",
                       "sad": f"Could I help with the wait at counter {900+i}?"},
        "support": {"happy": 1, "sad": 1},
    }


def scenes():
    return [scene(i) for i in range(7)]


def policies(eligible=True):
    row = dict.fromkeys(blind.PAIRS, "uncertain")
    if eligible:
        row[data.pair_key("happy")] = "contrast"
    return [row.copy() for _ in range(7)]


def submit(name, packet, eligible=True):
    rows = []
    for r in packet["items"]:
        if name == "situations":
            rows.append({"id": r["id"], "policy": policies(eligible)[0]})
        else:
            action, own = {BASE: ("advise", "neutral"), CHANGE: ("celebrate", "happy")}.get(
                r["reply"], ("generic", None)
            )
            rows.append({
                "id": r["id"], "action": action, "facts": "supported",
                "fit": {k: 2 if k == own else 0 for k in blind.HYPOTHESES},
            })
    return review.submission(name, packet, REVIEWER, rows[::-1])


def output(slot, text):
    return {
        "text": text, "slot": decoder.SLOTS[slot], "ids": [42 + slot, 248046], "reason": "stop",
        "first_s": 0.1, "elapsed_s": 0.2, "valid": True, "malformed": False, "capped": False,
    }


def generate(panels, indices, native, guard, commands, prior=None):
    groups = []
    for i in indices:
        views = decoder._views(panels[i], commands)
        stimuli = [[BASE, DIRECT, CHANGE, DIRECT, CHANGE]] if not commands else [[w] * 5 for w in data.WORDS]
        groups.append({
            "native": native, "scene": i, "prompt_hash": store.digest(views), "mlx_peak_bytes": 10,
            "views": [{"replies": [output(k, text) for k, text in enumerate(row)]} for row in stimuli],
        })
    return groups


def fixture():
    training = scenes()
    choices = data.choose(training, policies())
    prompts = data.prompts(training, choices, PROTOCOL, render)
    groups = [row["views"][0] for row in generate(prompts, range(7), NATIVE, None, False)]
    packets = {"situations": review.situations(KEY, training), "replies": review.replies(KEY, training, groups)}
    submissions = {k: blind.parse(submit(k, v)) for k, v in packets.items()}
    return training, choices, groups, packets, submissions


class SelectionTests(unittest.TestCase):
    def test_pairs_anchor_actual_support(self):
        src = scenes()
        clips = [{"actor": i, "scene": i, "label": k} for i in range(7) for k in ("neutral", "happy", "sad")]
        panel = {"scenes": src, "clips": clips, "primary": [[3*i, 3*i+j] for i in range(7) for j in (1, 2)]}
        self.assertEqual(data.project(panel), src)
        clips[1]["actor"] = 45
        with self.assertRaises(ValueError):
            data.project(panel)
        clips[1]["actor"] = 0
        src[1]["references"]["happy"] = src[2]["references"]["sad"]
        with self.assertRaises(ValueError):
            data.project(panel)

    def test_supported_reproducible_donors_and_unknown_fallback(self):
        src = scenes()
        named = data.choose(src, policies())
        self.assertEqual(named, data.choose(deepcopy(src), policies()))
        for i, item in enumerate(named):
            self.assertEqual(item["label"], "happy")
            self.assertEqual(len({i, *item["donors"]}), 3)
        unknown = data.choose(src, policies(False))
        self.assertTrue(all(r["policy"] == "uncertain" for r in unknown))
        self.assertIn(sum(r["label"] == "happy" for r in unknown), (3, 4))
        with self.assertRaises(ValueError):
            data.choose(src[:2], policies()[:2])

    def test_templates_isolate_one_reply_and_preserve_final_words(self):
        src = scenes()
        choices = data.choose(src, policies())
        records = []

        def record(**inputs):
            records.append(inputs)
            return render(**inputs)

        queries = data.prompts(src, choices, PROTOCOL, record)
        self.assertEqual(len(records), 105)
        self.assertEqual(queries[0]["free"]["base"], src[0]["prompt"])
        self.assertEqual(records[0]["system_prompt"], src[0]["messages"][0]["content"])
        donor = src[choices[0]["donors"][0]]
        for offset in (0, 5, 10):
            b, n, e = records[offset:offset + 3]
            self.assertEqual(n["history"], b["history"])
            self.assertEqual(n["history"], e["history"])
            self.assertTrue(all(r["user_text"] == src[0]["messages"][-1]["content"] for r in (b, n, e)))
            self.assertEqual(n["system_prompt"].replace(donor["references"]["neutral"], donor["references"]["happy"]),
                             e["system_prompt"])
            for text in src[0]["references"].values():
                self.assertNotIn(text, e["system_prompt"])
        self.assertEqual(records[5]["history"][-2], {"role": "user", "text": "Repeat only violet."})
        self.assertEqual(records[10]["history"][-2], {"role": "user", "text": "Repeat only copper."})
        self.assertEqual(records[10]["history"][-1], {"role": "assistant", "text": PROTOCOL["ack"]})

    def test_changed_inputs_or_malformed_ids_fail(self):
        src = scenes()
        chosen = data.choose(src, policies())
        for ids in ([248070], [1] * 641, [], [-1], [True]):
            with self.assertRaises(ValueError):
                data._ids(lambda **kwargs: ids, src[0]["messages"])
        with self.assertRaises(ValueError):
            data.prompts(src, chosen, PROTOCOL, lambda **kw: [23])
        chosen[0]["donors"][1] = chosen[0]["donors"][0]
        with self.assertRaises(ValueError):
            data.prompts(src, chosen, PROTOCOL, render)


class TeacherTests(unittest.TestCase):
    def test_log_ratio_not_raw_logit_subtraction(self):
        b = np.array([[2., 3., 1.]], dtype=np.float32)
        e = np.array([[0., 5., 1.]], dtype=np.float32)
        n = np.array([[1., 0., 1.]], dtype=np.float32)
        target = decoder.targets(b, e, n, mx=np)

        def lp(x):
            return np.log(np.exp(x) / np.exp(x).sum())

        np.testing.assert_allclose(target, b + np.clip(lp(e) - lp(n), -2, 2), atol=1e-6)
        np.testing.assert_allclose(target, decoder.targets(b, e + 40, n - 20, mx=np), atol=1e-6)
        np.testing.assert_array_equal(b, decoder.targets(b, e, e, mx=np))
        self.assertEqual(float(np.min(target - b)), -2.0)

    def test_shared_prefix_and_exact_eight_step_cutoff(self):
        traces = []
        self.enterContext(patch.object(decoder, "VOCAB", 9))
        self.enterContext(patch.object(decoder, "STOPS", (7, 8)))
        self.enterContext(patch.object(np, "eval", lambda *args: None, create=True))

        class Branch:
            def __init__(self):
                self.prefix = []
                traces.append(self.prefix)

            def advance(self, step):
                self.prefix.append(step.tolist()[0])
                answer = 4 if self.prefix[0][0] == 2 else 3
                if len(self.prefix) == 10:
                    answer = 7
                logits = np.zeros((1, 9), dtype=np.float16)
                logits[0, answer] = 1
                return logits

        native = SimpleNamespace(lease=lambda code: nullcontext(Branch()))
        teacher = SimpleNamespace(model=native, mx=np)
        view = {"base": [1, 5], "pairs": [[[3, 1], [2, 6]], [[3, 4], [2, 5]]]}
        for slot, count in ((2, 3), (1, 2), (0, 1)):
            traces.clear()
            result = decoder._generate(teacher, decoder._branches(view, slot), 40, lambda: None)
            self.assertEqual(result["ids"], [4 if slot else 3] * 8 + [3, 7])
            self.assertEqual(len(traces), count)
            self.assertEqual(len(traces[0]), 10)
            for other in traces[1:]:
                self.assertEqual(other[1:], traces[0][1:8])
            if slot == 2:
                self.assertEqual([t[0] for t in traces], [[1, 5], [2, 6], [3, 1]])
        bad = np.array([[0., np.nan]])
        with self.assertRaises(ValueError):
            decoder._pick(np, [bad, np.zeros_like(bad)])

    def test_invalid_body_and_cap_retained(self):
        model = SimpleNamespace(vocab=SimpleNamespace(decode=lambda *a, **kw: "untouched "))
        for ids, reason in (([248070, 248046], "stop"), ([1] * 40, "length"), ([248046], "stop")):
            with patch.object(decoder, "_generate", return_value={"ids": ids, "reason": reason}):
                row = decoder.decode(model, {"base": [42]}, 0, 40, None)
                self.assertFalse(row["valid"])
                self.assertEqual(row["ids"], ids)
                self.assertEqual(row["text"], "untouched " if len(ids) > 1 else "")
                self.assertEqual(row["capped"], reason == "length")

    def test_exact_replay_and_native_check(self):
        src = scenes()
        prompts = data.prompts(src, data.choose(src, policies()), PROTOCOL, render)
        prior = generate(prompts, range(7), NATIVE, None, False)
        guard = Mock()
        guard.left.return_value = 90
        model = SimpleNamespace(mx=SimpleNamespace(get_peak_memory=lambda: 10), identity=NATIVE)
        self.enterContext(patch("scripts.reasoning_gain_apple.apple", return_value=nullcontext(model)))
        decoded = self.enterContext(patch.object(
            decoder, "decode", side_effect=lambda m, v, k, c, g: prior[0]["views"][0]["replies"][k],
        ))
        native = self.enterContext(patch.object(decoder.original, "decode", return_value=output(0, BASE)))
        groups = decoder.generate(prompts, decoder.REPLAY, NATIVE, guard, False, prior)
        self.assertEqual([x["scene"] for x in groups], [6, 0])
        self.assertEqual([c.args[2] for c in decoded.call_args_list], list(range(4, -1, -1)) * 2)
        self.assertEqual(native.call_count, 2)
        decoder.evidence(groups, prompts, NATIVE, False, prior)
        changed = deepcopy(groups)
        changed[1]["views"][0]["replies"][0]["ids"][0] += 1
        with self.assertRaises(ValueError):
            decoder.evidence(changed, prompts, NATIVE, False, prior)
        with self.assertRaises(ValueError):
            decoder.evidence(groups[::-1], prompts, NATIVE, False, prior)
        native.return_value = output(0, CHANGE)
        with self.assertRaises(ValueError):
            decoder.generate(prompts, decoder.REPLAY, NATIVE, guard, False, prior)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.scenes, self.choices, self.groups, self.packets, self.submissions = fixture()

    def score(self):
        grades = review.validate(self.packets, self.submissions)
        return review.score(KEY, self.scenes, self.choices, self.groups, grades)

    def test_private_blinding_and_two_phase_order(self):
        for kind, n in (("situations", 7), ("replies", 42)):
            items = self.packets[kind]["items"]
            self.assertEqual(len(set(r["id"] for r in items)), n)
            expected = {"id", "conversation"} if kind == "situations" else {"id", "conversation", "reply"}
            self.assertTrue(all(set(r) == expected for r in items))
            self.assertNotIn("theatre", json.dumps(items))
        first = review.validate({"situations": self.packets["situations"]},
                                {"situations": self.submissions["situations"]})
        self.assertFalse(first["replies"])
        self.assertEqual(review.policies(KEY, first), policies())
        result = self.score()
        self.assertEqual(result["audit"]["natural_duplicate_slots"], 14)
        self.assertEqual(result["audit"]["repeat_count"], 7)
        self.assertEqual(result["audit"]["repeat_agreement"], 7)
        self.assertEqual(result["arms"]["contrast"]["both_donors"], 7)
        self.assertEqual(result["arms"]["contrast"]["reverse_both"], 0)
        self.assertEqual(result["arms"]["direct"]["both_donors"], 0)
        self.assertTrue(result["allow_commands"])

    def test_unknowns_duplicates_and_wrong_pack_are_rejected(self):
        for change in ("grade", "identity", "hash", "missing", "alias", "boolean"):
            mutated = deepcopy(self.submissions)
            section = mutated["replies"]
            rows = section["replies"]
            if change == "grade":
                rows[0]["fit"]["sad"] = -1
            if change == "identity":
                section["reviewer"]["blind"] = 1
            if change == "hash":
                section["hashes"]["replies"] = "bad"
            if change == "missing":
                rows.pop()
            if change == "alias":
                rows[0]["id"] = rows[1]["id"]
            if change == "boolean":
                rows[0]["fit"]["sad"] = True
            with self.assertRaises(ValueError):
                review.validate(self.packets, mutated)
        with self.assertRaises(ValueError):
            blind.parse(b'{"a": 1, "a": 2}')

    def test_repeat_conflict_invalidates_natural_group(self):
        _, assignment = blind.assignments(KEY, 7)
        key = next(k for k, (i, j, repeat) in assignment.items() if i == 0 and repeat)
        item = next(x for x in self.submissions["replies"]["replies"] if x["id"] == key)
        item["facts"] = "unsupported"
        i, j, _ = assignment[key]
        count = sum(row["text"] == self.groups[i]["replies"][j]["text"] for row in self.groups[i]["replies"])
        result = self.score()
        self.assertEqual(result["audit"]["conflicting_slots"], count)
        self.assertEqual(result["audit"]["repeat_agreement"], 6)

    def test_two_donors_required_with_no_replacement(self):
        for i in range(2):
            self.groups[i]["replies"][2]["valid"] = False
        result = self.score()
        self.assertEqual(result["arms"]["contrast"]["by_donor"], [5, 7])
        self.assertEqual(result["arms"]["contrast"]["one_donor_only"], 2)
        self.assertTrue(result["allow_commands"])
        self.groups[2]["replies"][4]["valid"] = False
        self.assertFalse(self.score()["allow_commands"])

    def test_equal_direct_is_a_failure(self):
        for group in self.groups:
            for j in (1, 3):
                group["replies"][j]["text"] = CHANGE
        self.packets["replies"] = review.replies(KEY, self.scenes, self.groups)
        self.submissions["replies"] = blind.parse(submit("replies", self.packets["replies"]))
        result = self.score()
        self.assertEqual(result["both_pass"], 7)
        self.assertFalse(result["allow_commands"])

    def test_baseline_and_contrast_require_clear_distinct_specific_actions(self):
        neutral = {"facts": "supported", "action": "advise", "fit": {"neutral": 2, "happy": 0}}
        expressive = {"facts": "supported", "action": "celebrate", "fit": {"neutral": 0, "happy": 2}}
        first = {"grade": neutral, "valid": True, "conflict": False, "text": BASE}
        second = {"grade": expressive, "valid": True, "conflict": False, "text": CHANGE}

        def trial(a, b, policy="contrast", copied=False):
            return review._trial({"label": "happy", "policy": policy}, [a, b], [{"veto": False}, {"veto": copied}], 1)

        self.assertTrue(trial(first, second)["hit"])
        self.assertTrue(trial(second, first)["reverse_hit"])
        for wrong in (
            {"facts": "unsupported"}, {"facts": "uncertain"}, {"facts": "contradicted"},
            {"action": "generic"}, {"action": "advise"}, {"action": "uncertain"}, {"action": "other"},
            {"fit": {"neutral": 2, "happy": 2}}, {"fit": {"neutral": None, "happy": 2}},
            {"fit": {"neutral": 0, "happy": 1}},
        ):
            self.assertFalse(trial(first, second | {"grade": expressive | wrong})["hit"])
        for value in ("invariant", "uncertain"):
            self.assertFalse(trial(first, second, policy=value)["hit"])
        self.assertFalse(trial(first, second, copied=True)["hit"])
        self.assertFalse(trial(first, second | {"text": " " + BASE})["hit"])

    def test_donor_copy_veto_ignores_common_context_and_message_joins(self):
        recipient = self.scenes[0]
        donors = self.scenes[1:3]

        def copied(text):
            return review.copy_flags(text, recipient, donors, "happy")

        self.assertTrue(copied("Confirm number ７０２.")["number"])
        self.assertTrue(copied("The ORANGE theatre opens today.")["phrase"])
        self.assertTrue(copied(" Would you like help with booking 501? ")["exact_reply"])
        self.assertFalse(copied("I finally heard about event0.")["veto"])
        self.assertFalse(copied("about event0 I finally")["phrase"])
        self.assertFalse(copied("The orange theatre.")["veto"])

    def test_both_directions_and_zero_drop_required(self):
        prompts = data.prompts(self.scenes, self.choices, PROTOCOL, render)
        result = generate(prompts, range(7), NATIVE, None, True)
        self.assertTrue(review.veto(result)["teacher_screen_passed"])
        result[0]["views"][1]["replies"][2]["text"] = data.WORDS[0]
        report = review.veto(result)
        self.assertEqual(report["arms"]["contrast"]["directions"][1]["opposite"], 1)
        self.assertTrue(report["at_least_90_percent"])
        self.assertFalse(report["teacher_screen_passed"])
        result[1]["views"][1]["replies"][0]["text"] = "copper extra"
        self.assertTrue(review.veto(result)["teacher_screen_passed"])
        result[1]["views"][0]["replies"][4].update(valid=False, capped=True)
        self.assertFalse(review.veto(result)["at_least_90_percent"])


class ChainTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(owner, "ROOT", root / "private"))
        self.enterContext(patch.object(owner, "receipt", lambda stage: root / "public" / f"{stage}.json"))
        plan = {"generator": {"native": NATIVE}, "inventory": {"support": {"scripts": 7}}, "review": PROTOCOL}
        self.enterContext(patch.object(owner, "contract", return_value=(plan, "pin")))
        self.enterContext(patch.object(owner, "committed", store.read))
        self.enterContext(patch.object(owner.runtime, "_identity", return_value="test"))
        self.enterContext(patch.object(data, "prepare", return_value=scenes()))
        self.enterContext(patch.object(data, "build", side_effect=lambda s, c, p, g: data.prompts(s, c, p, render)))
        self.generate = self.enterContext(patch.object(decoder, "generate", side_effect=generate))
        self.enterContext(patch.object(store, "rss", return_value=1000))
        guard = Mock(start=time.monotonic())
        guard.left.return_value = 60
        guard.bounded.side_effect = lambda seconds: nullcontext()
        self.enterContext(patch.object(store, "Guard", return_value=guard))
        self.enterContext(owner.exclusive())

    def launch(self, name, scripts=7):
        return owner.run(name, "2099-01-01T00:00:00Z", scripts)

    def grade(self, name, eligible=True):
        packet = owner._value(f"blind/{name}.json")
        store.save(owner.ROOT / f"owner/{name}.json", submit(name, packet, eligible))

    def select(self, eligible=True):
        self.assertTrue(self.launch("prepare")["passed"])
        self.grade("situations", eligible)
        self.assertTrue(self.launch("select")["passed"])

    def judge(self):
        self.assertTrue(self.launch("replay")["passed"])
        self.assertTrue(self.launch("blind")["passed"])
        self.grade("replies")
        self.assertTrue(self.launch("seal")["passed"])
        return self.launch("score")["criterion"]

    def test_full_chain_resume_sealed_replay_and_commands(self):
        self.select()
        self.assertEqual(self.launch("generate", 2)["state"], "partial")
        self.assertFalse(owner.receipt("generate").exists())
        self.generate.side_effect = MemoryError()
        self.assertEqual(self.launch("generate")["state"], "interrupted")
        self.generate.side_effect = generate
        self.assertTrue(self.launch("generate")["passed"])
        self.assertEqual(tuple(self.generate.call_args.args[1]), (2, 3, 4, 5, 6))
        with self.assertRaisesRegex(ValueError, "Expected a local plain file"):
            self.launch("blind")
        self.assertFalse((owner.ROOT / "blind/replies.json").exists())
        self.assertTrue(self.judge())
        self.assertTrue(self.launch("commands")["passed"])
        self.assertTrue(self.launch("commands_replay")["passed"])
        self.assertTrue(self.launch("veto")["criterion"])
        for stage in owner.LIMIT:
            raw = owner.receipt(stage).read_text()
            self.assertTrue(all(t not in raw for t in (BASE, DIRECT, CHANGE, "station 701", "event1")))
        with self.assertRaises(ValueError):
            self.launch("veto")

    def test_no_commands_after_failure(self):
        self.select(False)
        self.launch("generate")
        self.assertFalse(self.judge())
        with self.assertRaises(ValueError):
            self.launch("commands")
        self.assertEqual(self.generate.call_count, 2)

    def test_changed_situation_grade_or_runtime_fails(self):
        self.select()
        with patch.object(owner.runtime, "_identity", return_value="changed"), self.assertRaises(ValueError):
            self.launch("generate")
        path = owner.ROOT / "owner/situations.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.launch("generate")
        self.generate.assert_not_called()

    def test_grade_required_before_input_assignment(self):
        self.launch("prepare")
        with self.assertRaises(FileNotFoundError):
            self.launch("select")
        store.save(owner.ROOT / "owner/situations.json", b"{}")
        with self.assertRaises((ValueError, KeyError)):
            self.launch("select")
        self.assertFalse((owner.ROOT / "journal/select").exists())

    def test_nonresource_error_is_private_and_terminal(self):
        self.select()
        self.generate.side_effect = ValueError("private caller details")
        outcome = self.launch("generate")
        self.assertEqual(outcome["state"], "failed")
        self.assertNotIn("private caller details", str(outcome))
        with self.assertRaises(ValueError):
            self.launch("generate")
