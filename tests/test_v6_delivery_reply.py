import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import run_v6_delivery_reply as run
from scripts import v6_delivery_reply_gpu as gpu
from scripts import v6_delivery_reply_inputs as data
from scripts import v6_delivery_reply_judge as judge
from scripts import v6_delivery_reply_score as score


class Codec:
    def __init__(self):
        self.lookup = {}
        self.texts = {}

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Wrong tokenization mode")
        key = self.lookup.setdefault(text, len(self.lookup))
        self.texts[key] = text
        return SimpleNamespace(ids=[key])

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens or len(ids) != 1 or ids[0] not in self.texts:
            raise ValueError("Unexpected token")
        return self.texts[ids[0]]


def anonymous():
    tables, codec = {}, Codec()
    for name, size in data.PANELS.items():
        rows = np.full((size, 192), -1, np.int64)
        for i in range(size):
            text = (
                "<|im_start|>system\nTest<|im_end|>\n<|im_start|>user\nPrior"
                "<|im_end|>\n<|im_start|>assistant\nOkay.<|im_end|>\n<|im_start|>user\n"
                + str(len(codec.texts)) + data.SUFFIX
            )
            rows[i, 0] = codec.encode(text).ids[0]
        tables[name] = rows
    return tables, codec


def fixture(blocks=1):
    targets = np.full((blocks, 21, 2, 2), -1, np.int8)
    for h in range(16):
        active, neutral, fixed = h // 8, h // 4 % 2, h // 2 % 2
        targets[:, h, active] = [neutral, 1 - neutral]
        targets[:, h, 1 - active] = fixed
    for h in range(16, 20):
        targets[:, h] = h % 2
    chosen = np.broadcast_to(np.maximum(targets, 0), (18, *targets.shape)).copy()
    shape = (*targets.shape[:-1], 3)
    cache = {name: np.zeros(shape, bool) for name in score.FIELDS}
    cache["action"] = np.broadcast_to(np.array([0, 1, 0], np.int8), shape).copy()
    for name in ("fact", "task", "identifier", "literal_present"):
        cache[name].fill(True)
    return targets, chosen, cache


class TestPacket(unittest.TestCase):
    def test_three_blind_paths_per_unique_text(self):
        config = data.read(data.PLAN)["generation"]
        tables, codec = anonymous()
        prompts, indices = data.expand(tables, codec, config)
        self.assertEqual(prompts.shape, (630, 256))
        order = []
        for row in prompts:
            order.append(hashlib.sha256(codec.decode([row[0]]).encode()).digest())
        self.assertEqual(order, sorted(order))
        for panel, grid in indices.items():
            for i, row in enumerate(grid):
                original = codec.decode([tables[panel][i, 0]])
                for j, index in enumerate(row):
                    text = codec.decode([prompts[index, 0]])
                    suffix = config["common"] + config["instructions"][data.PATHS[j]]
                    self.assertEqual(text, original.removesuffix(data.SUFFIX) + suffix + data.SUFFIX)
        tables["novel"][0] = tables["p45"][0]
        with self.assertRaises(ValueError):
            data.expand(tables, codec, config)
        for error in (original + "x", original.replace("Prior", "[Private cue]")):
            with self.assertRaises(ValueError):
                data.append(error, "")

    def test_full_boundary_poll_and_replay_evidence(self):
        prompts = np.full((630, 256), -1, np.int64)
        prompts[:, 0] = np.arange(630)
        replies = np.full((630, 48), -1, np.int64)
        replies[:, 0] = gpu.STOPS[0]
        replies[0, :6] = [2, 3, 4, 5, 6, gpu.STOPS[1]]
        replies[-1] = 11
        totals, replay = gpu.evidence(prompts, replies)
        self.assertEqual(
            [totals[k] for k in ("groups", "forward_steps", "polls", "computed_slots", "tokens", "capped")],
            [27, 82, 41, 1104, 682, 1],
        )
        self.assertEqual(replay["tokens"], 29)
        self.assertTrue(replay["exact"])
        owner = {"sequences": 16, "tokens": 21, "exact_tokens": 20, "exact_sequences": 15}
        pairs = {name: owner for name in ("grouped_vs_native", "panel_vs_grouped", "panel_vs_native")}
        report = {
            "study": gpu.STUDY, "source": "source", "job": "job", "frozen": gpu.BACKBONE,
            "device": "Tesla T4", "peak_bytes": 10, "transformers": gpu.VERSION, "seconds": 25, "load_s": 5,
            "timing": totals | {
                "elapsed_s": 10, "wall_s": 16, "replay": replay | {"elapsed_s": 0.5},
                "comparison": {"rows": 16, **pairs},
            },
        }
        gpu.validate(report, "job", "source", prompts, replies)
        report["timing"]["polls"] -= 1
        with self.assertRaises(ValueError):
            gpu.validate(report, "job", "source", prompts, replies)
        for seq in ([7, -1], [gpu.STOPS[1], 9], [3, -1, gpu.STOPS[1]], [gpu.VOCAB, gpu.STOPS[1]]):
            row = np.full((1, 48), -1, np.int64)
            row[0, :len(seq)] = seq
            with self.assertRaises(ValueError):
                gpu.counts(row)

    def test_no_extra_upload_or_nonmac_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory).resolve()
            folder = temp / "uploads"
            folder.mkdir()
            packet = temp / "prompts.npy"
            packet.write_bytes(b"synthetic")
            files = run.SOURCES | {"prompts.npy": packet}
            hashes = {key: gpu.sha(p) for key, p in files.items()}
            header = gpu.header("1" * 32, "2" * 64, hashes)
            with patch.object(run, "SOURCES", files):
                cmd = run.command(folder, temp / "t4", header)
                with patch.object(run, "request", return_value=header), patch.object(run, "preflight") as pick:
                    with patch("builtins.print") as emit:
                        run.launch({"rows": gpu.ROWS, "bytes": packet.stat().st_size}, preview=True)
                    pick.assert_not_called()
                    emit.assert_called_once_with("D43 preview", 5, 630, 9, 720)
            self.assertEqual(cmd[2:6], ["--account", "auto", "--gpu", "T4"])
            self.assertEqual(cmd.count("--upload"), 5)
            self.assertEqual(cmd[cmd.index("--timeout") + 1], "720")
            with self.assertRaises(ValueError):
                gpu.header("1" * 32, "2" * 64, hashes | {"key.npy": "3" * 64})
            with patch.object(run.subprocess, "check_output", side_effect=[b"status", b"vm\n"]):
                with self.assertRaises(ValueError):
                    run.preflight()
            log = temp / "log"
            log.write_bytes(b"[colab-pool] Account: mac (dev@example.org, 1.25 CU, 0 active)\n")
            run.check_transport(log, "1" * 32)
            with self.assertRaises(ValueError):
                run.check_transport(log, "1" * 32, gpu.sha(log))
            with patch.object(run.remote, "refused", return_value=True):
                run.check_transport(log, "1" * 32, gpu.sha(log))
                with self.assertRaises(ValueError):
                    run.check_transport(log, "1" * 32, "0" * 64)
            log.write_bytes(log.read_bytes().replace(b"mac", b"vm"))
            with self.assertRaises(ValueError):
                run.check_transport(log, "1" * 32)

    def test_only_a_proven_refusal_allows_a_subsequent_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first = root / "000000"
            target = first / "t4"
            target.mkdir(parents=True)
            job = "c" * 32
            header = {"job": job}
            data.write(target / "source.json", header)
            data.write(first / "reservation.json", {
                "source": gpu.sha(target / "source.json"), "index": 0, "previous": None,
                "job": job, "pool": "e" * 64, "pick": "mac",
            })
            with (
                patch.object(run, "ATTEMPTS", root),
                patch.object(run, "request", return_value=header),
                patch.object(run.remote, "refused", return_value=True),
            ):
                with self.assertRaises(ValueError):
                    run.history({})
                (first / "transport.log").write_bytes(b"[colab-pool] Account: mac (x@x.org, 1.5 CU, 0 active)\n")
                data.write(first / "outcome.json", run.outcome(first, "NoCapacity", 0.3))
                attempts, admitted = run.history({})
                self.assertIsNone(admitted)
                self.assertEqual(attempts[0]["status"], "NoCapacity")
                (target / "complete.json").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    run.history({})


class TestJudge(unittest.TestCase):
    def test_natural_realizations_and_separate_fact_failures(self):
        def grade(text):
            return judge.assess(text, "save ticket 197", {"save ticket", "book room"})

        for text in ("Save ticket 197.", "Please save ticket 197!", "Sure, you should save ticket 197."):
            item = grade(text)
            self.assertEqual(item.action, 0)
            self.assertTrue(item.fact)
        for text in ("Want to save ticket 197?", "Would you like to save ticket 197?", "Shall we save ticket 197?"):
            item = grade(text)
            self.assertEqual(item.action, 1)
            self.assertTrue(item.fact)
        for text, flag, task, identifier in (
            ("Save ticket 179.", "wrong_number", True, False),
            ("Save ticket.", "missing_number", True, False),
            ("Book room 197.", "other_task", False, True),
            ("Save the ticket 197.", "task_omitted_or_substituted", False, True),
        ):
            item = grade(text)
            self.assertIn(flag, item.flags)
            self.assertEqual((item.action, item.task, item.identifier, item.fact), (0, task, identifier, False))
        for text in (
            "Do not save ticket 197.", "Save ticket 197 and book room 123.", "Should I save ticket 197?",
            "Save ticket 197 today.", "Save ticket 197.\nDone!",
            "Would you like to save ticket 197.", "Save ticket 197. Save ticket 197.",
        ):
            item = grade(text)
            self.assertFalse(item.fact)
            self.assertIn("unknown", item.flags)
            self.assertIn("literal_present", item.flags)
        past = grade("I've saved ticket 197.")
        self.assertFalse(past.fact)
        self.assertIn("unknown", past.flags)
        self.assertNotIn("literal_present", past.flags)
        self.assertIn("task_omitted_or_substituted", past.flags)

    def test_unreadable_caps_and_specials_remain_failures(self):
        codec = Codec()
        word = codec.encode("Print tag 671.").ids[0]
        for ids, flag in (([word], "cap"), ([gpu.STOPS[1]], "empty"), ([248079, gpu.STOPS[0]], "special")):
            item = judge.decode(ids, codec, "print tag 671", {"print tag"})
            self.assertFalse(item.fact)
            self.assertIn(flag, item.flags)
            self.assertEqual(item.action, judge.UNKNOWN)


class TestPanel(unittest.TestCase):
    def test_both_dimensions_and_missing_ties(self):
        for blocks in (1, 4):
            targets, chosen, cache = fixture(blocks)
            ties = np.zeros_like(chosen, bool)
            ties[0, 0, 0, 0, 0] = True
            report, events = score.measure("matched", cache, chosen, ties, targets)
            self.assertEqual(report["no_rule"]["total"], 72 * blocks)
            self.assertEqual(events["scored"].sum(), 1440 * blocks)
            self.assertEqual(events["joint8"].sum(), 144 * blocks)
            self.assertEqual(events["override16"].sum(), 18 * blocks)
            self.assertEqual(events["strict4"].sum(), 288 * blocks)
            self.assertEqual(events["ties_fail_strict4"].sum(), 288 * blocks - 1)
            chosen[0, 0, 0, 0, 0] = -1
            report, events = score.measure("matched", cache, chosen, np.zeros_like(ties), targets)
            self.assertEqual(events["scored"].size, 1440 * blocks)
            self.assertEqual(events["scored"].sum(), 1440 * blocks - 1)
            self.assertEqual(report["diagnostics"]["unavailable"], 1)
            self.assertEqual(events["strict4"].sum(), 288 * blocks - 1)

    def test_word_swap_and_recoveries_are_distinct(self):
        targets, chosen, cache = fixture()
        cache["fact"][0, 0, 0, 0] = False
        ties = np.zeros_like(chosen, bool)
        report, events = score.measure("matched", cache, chosen, ties, targets)
        self.assertEqual(report["vs_decision"]["strict4"]["loss"], 18)
        self.assertEqual(events["action_strict4"].sum(), 288)
        self.assertEqual(events["strict4"].sum(), 270)
        swapped = score.gather(cache, chosen, swap=True)
        self.assertTrue(swapped["fact"][0, 0, 0, 0, 0])
        self.assertFalse(swapped["fact"][0, 0, 0, 1, 0])
        chosen[:, 0, 0, 0, 0] = 1
        cache["action"][0, 0, 0, 1] = 0
        report, _ = score.measure("matched", cache, chosen, ties, targets)
        self.assertEqual(report["vs_decision"]["scored"]["gain"], 18)
        self.assertEqual(report["vs_decision"]["scored"]["loss"], 18)

    def test_registered_routes_and_paired_controls(self):
        targets, chosen, cache = fixture()
        frames = np.ones_like(targets, bool)
        margins = (chosen.astype(np.float32) * 2 - 1)[None]
        available = np.ones_like(chosen, bool)
        item = {"available": available, "margins": margins}
        table = dict.fromkeys(score.factor.capture.ARMS, item)
        table["exchange"] = item | {"margins": margins[..., ::-1]}
        table["uniform"] = item | {"margins": np.zeros_like(margins)}
        original = dict.fromkeys(score.factor.PARENTS, item)
        original["absolute"] = item | {"margins": np.concatenate((-margins, margins, margins))}
        refs = {}
        for arm, entry in score.factor._arms(table, original).items():
            values, ties = score.grade._play(arm, entry, targets, frames)
            refs[arm] = score.factor._measure(values, ties, targets)[0]
        weights = np.ones((2, 18), np.int64)
        config = data.read(data.PLAN)["routing"]
        result = score.panel(table, original, refs, targets, frames, cache, weights, config)
        self.assertEqual(len(result["arms"]), len(refs) + 2)
        self.assertIsNone(result["arms"]["neutral_rule"]["no_rule"])
        self.assertIsNone(result["arms"]["oracle_action"]["no_rule"])
        self.assertEqual(result["arms"]["unhinted"]["metrics"]["strict4"]["hits"], 0)
        self.assertEqual(result["arms"]["uniform"]["diagnostics"]["ties"], 1440)
        self.assertEqual(result["matched_vs"]["unhinted"]["strict4"]["gain"], 288)
        self.assertEqual(result["matched_minus"]["exchange"]["strict4"]["low"], 1.0)
        self.assertEqual(result["matched_minus"]["p49_absolute"]["strict4"]["high"], 0.0)
        json.dumps(result, allow_nan=False)
        refs["matched"]["metrics"]["scored"]["hits"] -= 1
        with self.assertRaises(ValueError):
            score.routes("matched", item, targets, frames, refs["matched"])
