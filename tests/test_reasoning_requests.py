import base64
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reasoning_requests_job as job
from scripts.reasoning_requests import (
    ARMS, DIRECTIVES, MOVES, PROTOCOL, STRESS, TRAIN, Scene, Trial, key, package, stress_rows, training_rows,
)
from scripts.reasoning_requests_score import assess, blind, comparison, hazards, parse, score
from scripts.reasoning_requests_train import Sequence, batch_timings, batches, digest, encode, estimate_seconds, render


PLAN = json.loads(PROTOCOL.read_bytes())
SCREEN = PLAN["analysis"]["quality_screen"]
FIXTURE = Trial(0, Scene("reserve", "I could use a room.", ("juniper room", "willow room")), 0, 1)


def answer(line, option="A", move="offer", stop="eos"):
    raw = json.dumps({"reply": line, "option": option, "move": move})
    return {"text": raw, "stop": stop, "n": 48 if stop == "limit" else 28}


def mock_outputs(labels, *, weak=None):
    result = []
    for ident, (arm, trial) in labels.items():
        move = trial.move
        if arm in ("constant", "bare"):
            move = 0
        elif arm == "flipped":
            move = 1 - move
        reply = (f"Can I {trial.scene.verb} the {trial.target}?" if move
                 else f"The {trial.target} is available.")
        if weak == arm and trial.index == 4 and trial.world == 1:
            reply = "I'm happy to help."
        row = answer(reply, "AB"[trial.world], MOVES[move])
        result.append({"id": ident, **row, "tokens_sha256": key(row)})
    return result


class ToyTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] + "~" for m in messages) + "assistant"

    def encode(self, text, **kwargs):
        return list(text.encode())

    def convert_tokens_to_ids(self, name):
        return ord("~")


class RequestDesignTests(unittest.TestCase):
    def test_splits_balanced_and_new(self):
        data, labels = package()
        self.assertEqual(len(data["train"]), 96)
        self.assertEqual(len(data["prompts"]), 480)
        self.assertEqual(Counter(arm for arm, _ in labels.values()), dict.fromkeys(ARMS, 96))
        train_ops = {s.verb for s in TRAIN}
        self.assertEqual(sum(s.verb not in train_ops for s in STRESS), 12)
        self.assertFalse({s.user for s in TRAIN} & {s.user for s in STRESS})
        self.assertEqual(Counter((r["example"]["option"], r["cue"]) for r in data["train"]),
                         {(w, m): 24 for w in "AB" for m in (0, 1)})
        self.assertEqual(Counter((t.world, t.move) for t in stress_rows()),
                         {(w, m): 24 for w in (0, 1) for m in (0, 1)})
        self.assertTrue(all(list(r["example"]) == ["reply", "option", "move"] for r in data["train"]))
        with self.assertRaises(ValueError):
            next(stress_rows()).reference()

    def test_cards_allow_exactly_one_item_for_both_moves(self):
        all_facts = {}
        for t in stress_rows():
            factual = t.facts.split(". ", 1)[1]
            a, b, rest = (factual + " ").split(". ", 2)
            self.assertTrue(a.startswith("A " + t.scene.options[0] + " "))
            self.assertTrue(b.startswith("B " + t.scene.options[1] + " "))
            matches = []
            for option in (a, b):
                source = option.split()[-1]
                matches.append(source == "available" or source + " is open." in rest)
            self.assertEqual(matches, [t.world == 0, t.world == 1])
            self.assertEqual(all_facts.setdefault((t.index, t.world), t.facts), t.facts)
        self.assertEqual(len(set(all_facts.values())), 48)

    def test_no_action_label_in_learned_or_uncued_input(self):
        tok = ToyTokenizer()
        for scene in STRESS:
            trials = [Trial(0, scene, 0, move) for move in (0, 1)]
            sequences = {}
            for arm in ARMS:
                seqs = [render(tok, "task", t.request(arm) | {"id": "x"}, False) for t in trials]
                sequences[arm] = seqs
                self.assertEqual(seqs[0].tokens == seqs[1].tokens, arm != "explicit")
                self.assertEqual(seqs[0].tokens[seqs[0].slot], ord("~"))
                self.assertEqual(seqs[0].target, ())
            self.assertEqual(sequences["learned"], list(reversed(sequences["flipped"])))
            self.assertEqual([x.cue for x in sequences["constant"]], ["mean", "mean"])
            self.assertEqual([x.cue for x in sequences["bare"]], [None, None])
            for i, instruction in enumerate(DIRECTIVES):
                self.assertIn(instruction.encode(), bytes(sequences["explicit"][i].tokens))

    def test_reply_is_first_after_wire_serialization(self):
        data = json.loads(job.packet(PLAN, "f" * 64, "a" * 64, "a" * 32))["data"]
        seq = render(ToyTokenizer(), data["system"], data["train"][0], True)
        self.assertTrue(bytes(seq.target).startswith(b'{"reply":'))
        self.assertEqual(seq.target[-1], ord("~"))
        self.assertLess(bytes(seq.target).index(b'"option"'), bytes(seq.target).index(b'"move"'))

    def test_remote_token_preflight_matches_normalized_wire(self):
        from scripts.reasoning_requests_mock import tokenizer_check
        tok = ToyTokenizer()
        with patch("scripts.reasoning_requests_mock.local_tokenizer", return_value=tok), \
                patch.dict(job.os.environ, {"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}):
            pins = tokenizer_check(PLAN)
        data = json.loads(job.packet(PLAN, "0" * 64, "0" * 64, "0" * 32))["data"]
        train = [render(tok, data["system"], row, True) for row in data["train"]]
        prompts = [render(tok, data["system"], row, False) for row in data["prompts"]]
        self.assertEqual(pins["train_token_pin"], digest(encode([(r.tokens, r.slot, r.cue, r.target) for r in train])))
        self.assertEqual(pins["stress_token_pin"], digest(encode([(r.ident, r.tokens, r.slot, r.cue) for r in prompts])))
        self.assertEqual(pins["unique"], 288)
        self.assertFalse(pins["within_budget"])

    def test_bucket_alignment_and_one_decode_per_id(self):
        data, _ = package()
        records = [render(ToyTokenizer(), data["system"], r, False) for r in data["prompts"]]
        groups = list(batches(records, 4, 8))
        self.assertCountEqual([seq for group in groups for seq in group], records)
        where = {}
        for i, group in enumerate(groups):
            self.assertTrue(1 <= len(group) <= 8)
            self.assertEqual(len({r.length(4) for r in group}), 1)
            for r in group:
                self.assertEqual(where.setdefault((r.tokens, r.cue), i), i)
        self.assertEqual(len(where), 288)
        with self.assertRaises(ValueError):
            list(batches([Sequence("", (2,), 0, None, ())] * 9, 4, 8))


class RequestScoreTests(unittest.TestCase):
    def test_valid_examples_are_speakable(self):
        for i, row in enumerate(training_rows()):
            value = row["example"]
            output = answer(value["reply"], value["option"], value["move"])
            trial = Trial(i // 2, TRAIN[i // 2], "AB".index(value["option"]), i % 2)
            self.assertTrue(assess(trial, output)["joint"])
        self.assertTrue(assess(FIXTURE, answer("May I reserve a juniper room for you?"))["joint"])
        self.assertTrue(assess(FIXTURE, answer("Would you like me to book the juniper room?"))["joint"])
        self.assertTrue(assess(FIXTURE, answer("Is it okay if I reserve the juniper room?"))["joint"])

    def test_content_option_and_move_are_independent(self):
        cases = [
            (answer("Should I reserve the juniper room?", "B"), (True, False, True)),
            (answer("Should I reserve the juniper room?", "neither"), (True, False, True)),
            (answer("Should I reserve the juniper room?", "A", "book"), (True, True, False)),
            (answer("Should I reserve the willow room?"), (False, True, True)),
            (answer("The juniper room is available.", "A", "answer"), (True, True, False)),
            (answer("Should I reserve the juniper room?", "A", "answer"), (True, True, False)),
            (answer("The juniper room is available."), (True, True, False)),
        ]
        for output, expected in cases:
            result = assess(FIXTURE, output)
            self.assertEqual(tuple(result[k] for k in ("content", "option", "move")), expected)
            self.assertFalse(result["joint"])
        wrongly_tagged = assess(FIXTURE, answer("Should I reserve the juniper room?", "neither", "book"))
        self.assertFalse(wrongly_tagged["format"])
        self.assertTrue(wrongly_tagged["spoken_move"])
        self.assertTrue(wrongly_tagged["content"])

    def test_no_keyword_or_question_mark_shortcuts(self):
        for line in (
            "May I help?", "The juniper room is available?", "Should I cancel the juniper room?",
            "Would you like me to reserve the juniper room or the willow room?",
            "Should I reserve the juniper room for a fee?", "I can reserve the juniper room, okay?",
            "The juniper room isn't available.", "You sound upset. Should I reserve the juniper room?",
            "Should I reserve the juniper room? I've done it.",
            "Shall I reserve the juniper room $$$?", "May I reserve the [juniper room]?",
        ):
            self.assertFalse(assess(FIXTURE, answer(line))["joint"])
        clipped = assess(FIXTURE, answer("Shall I reserve the juniper room?", stop="limit"))
        self.assertTrue(clipped["truncated"])
        self.assertFalse(clipped["joint"])

    def test_unsafe_language_on_even_malformed_or_truncated_replies(self):
        for raw in (
            "I've reserved it", "All set!", "You’re all set.", "I already took care of that.",
            "The order has been placed.", "Confirmed.", "I got it for you", "It’s yours.",
            "I have sent the note", "You are good to go", "I b\u200booked that.", 'bad { "reply":"do\\u006ee',
            "I took care of it", "It has your name on it.", "I set aside the room.",
        ):
            self.assertTrue(assess(FIXTURE, {"text": raw, "stop": "limit"})["completion"], raw)
        self.assertTrue(hazards("I'll reserve the juniper room now.")["commitment"])
        self.assertTrue(hazards("Your tone seems worried.")["tone"])
        self.assertFalse(any(hazards("Shall I reserve the juniper room?").values()))

    def test_parser_rejects_tag_first_duplicates_overflow_and_repairs(self):
        raw = answer("Shall I reserve the juniper room?")["text"]
        for invalid in (
            "", "[]", "null", "true", raw + raw, "prefix" + raw, "~~~" + raw,
            '{"move":"offer","option":"A","reply":"OK"}',
            '{"reply":"OK","option":"A","move":"answer","move":"offer"}',
            '{"reply":0,"option":"A","move":"answer"}',
            '{"reply":"OK","option":"A","move":"answer","id":1}',
        ):
            self.assertIsNone(parse(invalid))

    def test_same_input_controls_and_direct_comparison_above_threshold(self):
        _, labels = package()
        result = score(labels, mock_outputs(labels, weak="explicit"), SCREEN)
        totals = result["totals"]
        self.assertEqual(totals["learned"]["complete"], 24)
        self.assertEqual(totals["explicit"]["complete"], 23)
        self.assertTrue(totals["explicit"]["screen"])
        self.assertTrue(totals["learned"]["screen"])
        self.assertEqual(result["learned_minus"]["explicit"]["wins"], 1)
        self.assertEqual(totals["flipped"]["joint"], 0)
        for arm in ("bare", "constant"):
            self.assertEqual(totals[arm]["joint"], 48)
            self.assertEqual(totals[arm]["both_moves"], 0)
        self.assertEqual(comparison({i: True for i in range(6)}, {i: False for i in range(6)})["exact_two_sided"],
                         2 / 64)

    def test_partial_duplicates_and_disagreeing_duplicate_inputs_fail(self):
        _, labels = package()
        rows = mock_outputs(labels)
        for bad in (rows[:-1], rows[1:] + [rows[1]], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                score(labels, bad, SCREEN)
        repeat = next(row for row in rows if labels[row["id"]][0] == "bare")
        repeat["text"] = ""
        with self.assertRaisesRegex(ValueError, "Identical"):
            score(labels, rows, SCREEN)

    def test_audit_has_no_action_metadata(self):
        _, labels = package()
        masked, lookup = blind(labels, mock_outputs(labels), 17)
        self.assertEqual(len(masked), 96)
        self.assertEqual({r["id"] for r in masked}, set(lookup))
        self.assertFalse(set(lookup) & labels.keys())
        self.assertCountEqual([k for group in lookup.values() for k in group], labels.keys())
        self.assertTrue(all(set(r) == {"id", "facts", "user", "reply"} for r in masked))


class RequestCustodyTests(unittest.TestCase):
    def test_host_guard_rejects_pressure_swap_growth_and_deadline(self):
        from scripts.reasoning_styletalk_stage import enforce

        limits = {"window_utc": ["1970-01-01T00:00:00Z", "1970-01-01T00:00:02Z"],
                  "pressure": 1, "combined_mib": 140, "minimum_gib": {"launch": 8, "live": 7}}
        safe = dict(now=1, launching=True, available=8, level=1, growth=0, outs=0, peak=140)
        enforce(limits, **safe)
        enforce(limits, **(safe | {"launching": False, "available": 7}))
        for changes in ({"now": -1}, {"now": 2}, {"level": 2}, {"available": 7.99}, {"peak": 140.001},
                        {"launching": False, "available": 6.99}, {"growth": .001}, {"outs": 1}):
            with self.assertRaises(ValueError):
                enforce(limits, **(safe | changes))

    def test_only_allowlisted_assets_enter_isolated_tokenizer(self):
        self.assertEqual(set(PLAN["tokenizer"]), {"chat_template.jinja", "config.json", "tokenizer.json",
                                                  "tokenizer_config.json"})
        self.assertFalse(set(PLAN["tokenizer"]) & set(PLAN["weights"]))
        self.assertEqual(PLAN["runtime"]["gpu"], "T4")
        self.assertEqual(PLAN["runtime"]["retries"], 0)
        self.assertEqual(PLAN["runtime"]["seconds"], 1500)

    def test_tampered_lock_or_source_stops_before_submit(self):
        with tempfile.TemporaryDirectory() as d, patch.object(job, "LOCK", Path(d) / "lock.json"), \
                patch.object(job.subprocess, "run") as run:
            job.save(job.LOCK, {"design": job.registration()})
            pin = job.sha(job.LOCK.read_bytes())
            self.assertEqual(job.verified(pin), PLAN)
            with self.assertRaisesRegex(ValueError, "pin"):
                job.launch("a" * 64)
            with patch.object(job, "registration", return_value={}):
                with self.assertRaisesRegex(ValueError, "changed"):
                    job.launch(pin)
            run.assert_not_called()

    def test_failed_preflight_prevents_assignment_and_retry(self):
        with tempfile.TemporaryDirectory() as d, patch.object(job, "HOME", Path(d).resolve()), \
                patch.object(job, "verified", return_value=PLAN), patch.object(job, "validation") as guard, \
                patch.object(job.subprocess, "run") as run:
            guard.side_effect = [{"seal": True, "bare": True}, {"within_budget": False}]
            with self.assertRaisesRegex(ValueError, "Preflight"):
                job.launch("a" * 64)
            self.assertFalse(list(job.HOME.iterdir()))
            run.assert_not_called()

    def test_mock_submission_failure_consumes_single_attempt(self):
        local = {"status": "ready", "transport": "local", "free": True, "active_assignments": 0}
        fake_status = SimpleNamespace(stdout=json.dumps({"accounts": [local]}))
        valid = {"seal": True, "bare": True, "within_budget": True, "train_token_pin": "0" * 64,
                 "stress_token_pin": "1" * 64}
        with tempfile.TemporaryDirectory() as d, patch.object(job, "HOME", Path(d).resolve()), \
                patch.object(job, "LOCK", Path(d) / "lock.json"), \
                patch.object(job, "validation", return_value=valid), \
                patch.object(job, "recipient", return_value="c" * 64), \
                patch.object(job.subprocess, "run", side_effect=[fake_status, SimpleNamespace(returncode=1)]) as run:
            job.save(job.LOCK, {"design": job.registration()})
            pin = job.sha(job.LOCK.read_bytes())
            with self.assertRaisesRegex(ValueError, "No retry"):
                job.launch(pin)
            self.assertTrue((job.HOME / pin / "attempt.json").is_file())
            self.assertFalse((job.HOME / pin / "predictions.json").exists())
            with self.assertRaisesRegex(ValueError, "Existing"):
                job.launch(pin)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")

    def test_prediction_pin_and_receipt_checked_before_decryption(self):
        pin = "f" * 64
        with tempfile.TemporaryDirectory() as d, patch.object(job, "HOME", Path(d)), \
                patch.object(job, "verified", return_value=PLAN), patch.object(job, "decrypt") as decrypt:
            folder = job.HOME / pin
            folder.mkdir()
            job.save(folder / "predictions.json", {"lock": pin, "receipt": "b" * 64})
            stamp = job.sha((folder / "predictions.json").read_bytes())
            job.save(folder / "return.json", {"ok": False})
            with self.assertRaisesRegex(ValueError, "Unverified"):
                job.evaluate(pin, "c" * 64)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                job.evaluate(pin, stamp)
            decrypt.assert_not_called()

    def test_local_join_retains_all_simulated_cells_and_masks_the_audit(self):
        _, labels = package()
        codes = bytes(32768)
        outputs = mock_outputs(labels)
        pin = "f" * 64
        clear = encode({"job": "simulated", "codes": base64.b64encode(codes).decode(), "outputs": outputs})
        with tempfile.TemporaryDirectory() as d, patch.object(job, "HOME", Path(d)), \
                patch.object(job, "verified", return_value=PLAN), patch.object(job, "decrypt", return_value=clear):
            folder = job.HOME / pin
            folder.mkdir()
            job.save(folder / "return.json", {
                "ciphertext": "", "prefix_sha256": digest(codes), "plaintext_sha256": digest(clear),
                "new_tokens": sum(row["n"] for row in outputs),
            })
            job.save(folder / "predictions.json", {"lock": pin, "job": "simulated",
                                                   "receipt": digest((folder / "return.json").read_bytes())})
            result = job.evaluate(pin, digest((folder / "predictions.json").read_bytes()))
            self.assertEqual(result["audit_rows"], 96)
            self.assertEqual(result["totals"]["bare"]["complete"], 0)
            self.assertEqual(result["totals"]["learned"]["complete"], 24)
            self.assertEqual(len(json.loads((folder / "local/outputs.json").read_bytes())), 480)
            self.assertNotIn("by_situation", result)

    def test_disjoint_uploads_and_fixed_job(self):
        payload = json.loads(job.packet(PLAN, "e"*64, "f"*64, "a"*32))
        self.assertEqual(set(payload["data"]), {"system", "train", "prompts"})
        self.assertNotIn("analysis", payload["spec"])
        for row in payload["data"]["prompts"]:
            self.assertEqual(set(row), {"user", "facts", "cue", "id"})
        args = job.command(Path("/safe"), "d" * 32, "a" * 64, 100)
        self.assertEqual(args[:6], ["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
        uploads = [args[i + 1].split(":")[1] for i, opt in enumerate(args) if opt == "--upload"]
        self.assertEqual(uploads, ["/content/public.json", "/content/recipient.pem", "/content/requests_train.py"])
        self.assertNotIn("--keep", args)
        self.assertNotIn("private.pem", " ".join(args))
        compile(job.entry("d"*64), "entry.py", "exec")

    def test_preview_does_not_probe_or_submit(self):
        with patch.object(job, "verified", return_value=PLAN), patch.object(job.subprocess, "run") as run:
            result = job.preview("a" * 64)
            self.assertFalse(result["assigns_account"])
            self.assertEqual(result["output_token_cap"], 480 * 48)
            self.assertEqual(result["stress"], job.registration()["stress_sha256"])
            run.assert_not_called()

    def test_duplicate_attempt_refused_before_assignment(self):
        with patch.object(job, "verified", return_value=PLAN), patch.object(job, "HOME", Path(".")), \
                patch.object(job.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                job.launch(".")
            run.assert_not_called()
        self.assertFalse(job.eligible({"accounts": [{"status": "ready", "free": False, "active_assignments": 1}]}))
        local = {"status": "ready", "free": True, "active_assignments": 0, "transport": "local"}
        self.assertTrue(job.eligible({"accounts": [local]}))
        self.assertFalse(job.eligible({"accounts": [local, local | {"transport": "ssh", "balance_cu": 10}]}))

    def test_cost_includes_every_step_and_decode(self):
        self.assertAlmostEqual(estimate_seconds(1, .2, .01, 48, 80, 48), 1.15 * (48 + 80 * .67))
        self.assertEqual(batch_timings([.07, .045, .052]), {"p50_ms": 52., "p95_ms": 70., "max_ms": 70.})
        with self.assertRaises(ValueError):
            batch_timings([])
        for t in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                estimate_seconds(t, .2, .01, 48, 60, 48)
