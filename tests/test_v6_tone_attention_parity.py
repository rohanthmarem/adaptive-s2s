import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_tone_attention_parity as parity


STOPS = (7, 8)


class ArrayCore:
    int32 = np.int32
    float16 = np.float16
    float32 = np.float32
    array = staticmethod(np.array)
    all = staticmethod(np.all)
    isfinite = staticmethod(np.isfinite)
    max = staticmethod(np.max)
    argmax = staticmethod(np.argmax)
    eval = staticmethod(lambda *args: None)

    @staticmethod
    def logsumexp(values):
        return np.float32(np.logaddexp.reduce(values.astype(np.float64)))


class Turn:
    def __init__(self, code):
        self.code = code
        self.inputs = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def advance(self, ids):
        if self.closed or ids.ndim != 2 or ids.dtype != np.int32:
            raise ValueError("Invalid synthetic activation")
        position = len(self.inputs)
        if not position and ids.tolist() != [[6, 5]]:
            raise ValueError("Wrong synthetic prompt")
        if position and ids.shape != (1, 1):
            raise ValueError("Expected one incremental token")
        self.inputs.append(ids[0].tolist())
        if position == 0:
            best = 3
        elif position == 1:
            best = self.code + 1
        elif position == 2:
            best = (7, 8, 4, 7)[ids.item() - 1]
        else:
            best = 5
        logits = np.full((1, 9), -1, np.float16)
        logits[0, best] = 3
        return logits


class Generator:
    vocab = 9

    def __init__(self):
        self.turns = []

    def lease(self, code):
        self.turns.append(Turn(code))
        return self.turns[-1]


def synthetic_panel():
    prompts = np.array([[6, 5, -1]], np.int64)
    targets = np.array([[[3, j + 1, 7, -1] for j in range(4)]], np.int64)
    generated = np.array([[[3, 1, 7, -1], [3, 2, 8, -1], [3, 3, 4, 5], [3, 4, 7, -1]]], np.int64)
    scores = np.zeros((1, 4, 4, 4), np.float32)
    normalizer = np.float32(math.log1p(8 * math.exp(-4)))
    scores[..., :3] = -normalizer
    for i in range(4):
        for j in range(4):
            if i != j:
                scores[0, i, j, 1] -= 4
            if j in (1, 2):
                scores[0, i, j, 2] -= 4
    return prompts, targets, scores, generated


class ParityTests(unittest.TestCase):
    def test_fixed_coverage_and_checkpoint_selection(self):
        self.assertEqual(parity.ROWS, (0, 36, 72))
        self.assertEqual(set(parity.ARMS), set(parity.job.OUTPUTS))
        self.assertEqual(parity.ARMS["final_only"], ("context", "final_only"))
        self.assertEqual(parity.ARMS["shared"], ("shared", "shared"))
        self.assertEqual(parity.ARMS["zero"], (None, "disabled"))
        self.assertEqual(parity.ARMS["shuffled"], ("shuffled", "context"))

    def test_prompt_teacher_stop_and_free_cap_use_distinct_cached_paths(self):
        generator = Generator()
        result = parity._replay(ArrayCore, generator, (36,), *synthetic_panel(), STOPS)
        self.assertEqual(result["teacher"]["tokens"], 48)
        self.assertLessEqual(result["teacher"]["max_abs"], 1e-6)
        self.assertEqual(result["first_fork"]["same_raw_sign"], 12)
        self.assertEqual(result["free"]["exact_sequences"], 4)
        self.assertEqual(result["free"]["same_end_and_position"], 4)
        self.assertEqual(result["free"]["equal_positions"], 13)
        self.assertEqual(result["free"]["first_divergences"], [])
        self.assertEqual(len(generator.turns), 20)
        self.assertTrue(all(t.closed for t in generator.turns))
        self.assertEqual(generator.turns[2].inputs, [[6, 5], [3], [3]])
        self.assertEqual(generator.turns[4].inputs, [[6, 5], [3], [1]])
        self.assertEqual(generator.turns[14].inputs, [[6, 5], [3], [3], [4]])
        json.dumps(result, allow_nan=False)

    def test_different_stop_and_early_reference_preserve_first_common_prefix(self):
        generator = Generator()
        prompts, targets, scores, generated = synthetic_panel()
        generated[0, 0, 2] = 8
        generated[0, 2] = [3, 7, -1, -1]
        generated[0, 3, 1] = 2
        result = parity._replay(
            ArrayCore, generator, (72,), prompts, targets, scores, generated, STOPS
        )["free"]
        self.assertEqual(result["exact_sequences"], 1)
        self.assertEqual(result["same_end_and_position"], 2)
        self.assertEqual(result["union_positions"], 13)
        self.assertEqual(result["equal_positions"], 8)
        first, second, third = result["first_divergences"]
        self.assertEqual((first["row"], first["code"], first["position"]), (72, 0, 2))
        self.assertEqual((first["apple_stop"], first["t4_stop"]), (0, 1))
        self.assertEqual(first["apple_logit_chosen_minus_t4_choice"], 4)
        self.assertEqual(second["position"], 1)
        self.assertIsNone(second["apple_stop"])
        self.assertEqual(second["t4_stop"], 0)
        self.assertEqual(third["position"], 1)
        self.assertFalse(third["t4_token_is_stop"])
        self.assertEqual(generator.turns[-1].inputs, [[6, 5], [3], [4]])
        self.assertEqual(len(generator.turns), 20)

    def test_fork_sign_including_exact_ties_and_signed_errors_exclude_padding(self):
        _, targets, reference, _ = synthetic_panel()
        actual = reference.copy()
        actual[0, 2, 2, 1] -= 5
        actual[0, 0, 0, 1] = actual[0, 0, 1, 1]
        actual[0, 3, 2, 2] += 1
        errors = parity._teacher_summary((36,), targets, actual, reference)
        self.assertEqual((errors["positive"], errors["negative"]), (1, 2))
        self.assertEqual(errors["exact_tokens"], 45)
        self.assertEqual(errors["first_difference"]["position"], 1)
        self.assertAlmostEqual(errors["largest_difference"]["apple_minus_t4"], -5, places=5)
        signs = parity._directions((36,), targets, actual, reference, first_fork=True)
        self.assertEqual(signs["same_raw_sign"], 6)
        self.assertTrue(any(item["apple"] == 0 for item in signs["disagreements"]))
        self.assertTrue(any(item["apple"] < 0 for item in signs["disagreements"]))
        actual[0, 0, 0, -1] = -1
        with self.assertRaises(ValueError):
            parity._teacher_summary((36,), targets, actual, reference)

    def test_full_answer_sign_uses_the_stop_and_lengths_without_thresholding(self):
        _, targets, reference, _ = synthetic_panel()
        targets[0, 0] = [3, 1, 5, 7]
        reference[0, 0, 0] = [-1, -1, -1, -1]
        reference[0, 0, 1] = [-1, -1, -1, 0]
        actual = reference.copy()
        actual[0, 0, 0, 3] = np.nextafter(np.float32(-1), np.float32(0))
        signs = parity._directions((0,), targets, actual, reference, first_fork=False)
        changed = next(x for x in signs["disagreements"] if x["code"] == 0 and x["other"] == 1)
        self.assertEqual(changed["t4"], 0)
        self.assertGreater(changed["apple"], 0)
        self.assertLess(changed["apple"], 1e-6)

    def test_hidden_permutations_restore_only_the_answer_axis(self):
        original = np.arange(2 * 4 * 3).reshape(2, 4, 3)
        logp = np.arange(2 * 4 * 4 * 3).reshape(2, 4, 4, 3)
        order = np.array([[2, 0, 3, 1], [1, 3, 0, 2]], np.int64)
        targets = np.take_along_axis(original, order[:, :, None], axis=1)
        raw = np.take_along_axis(logp, order[:, None, :, None], axis=2)
        restored, panel = parity._canonical(order, targets, {"context": raw})
        np.testing.assert_array_equal(restored, original)
        np.testing.assert_array_equal(panel["context"], logp)
        order[0, 3] = order[0, 0]
        with self.assertRaises(ValueError):
            parity._canonical(order, targets, {"context": raw})

    def test_bad_inputs_fail_without_truncating_or_inventing_a_stop(self):
        for row, kind in (
            ([2, -1, 3, -1], "prompt"),
            ([-1, -1], "free"),
            ([2, 9, 7], "target"),
            ([2, 7, 8], "free"),
            ([7, -1], "target"),
            ([3, 8, -1], "target"),
            ([1, 1, -1], "free"),
            ([1, 1, -2], "free"),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parity._sequence(np.array(row, dtype=np.int64), kind, STOPS, 9)

    def test_nonfinite_logits_abort_and_close_the_active_turn(self):
        generator = Generator()
        with patch.object(Turn, "advance", return_value=np.full((1, 9), np.nan, np.float16)):
            with self.assertRaises(FloatingPointError):
                parity._free(ArrayCore, generator, 1, [6, 5], [3, 7], STOPS, 4)
            with self.assertRaises(FloatingPointError):
                parity._teacher(ArrayCore, generator, 1, [6, 5], [3, 7])
        self.assertTrue(all(t.closed for t in generator.turns))


def encode(value):
    return json.dumps(value, sort_keys=True).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parameters():
    result = {}
    for index in (19, 23):
        for name, width, size in (("v_proj", 1024, 512), ("o_proj", 2048, 1024)):
            key = f"projections.{index}_{name}."
            result[key + "A"] = np.ones((4, width), np.float32)
            result[key + "B"] = np.zeros((size, 4), np.float32)
            result[key + "G"] = np.eye(4, dtype=np.float32)
    return result


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.out = self.root / "state.npz"
        self.run_id = "a" * 32
        self.enterContext(patch.object(parity.job, "WORK", self.root / "work"))
        self.enterContext(patch.object(parity.job, "PRED", self.root / "test_pred.json"))
        self.enterContext(patch.object(parity.job, "PLAN", self.root / "test_plan.json"))
        self.folder = parity.job.folder(self.run_id)
        self.folder.mkdir(parents=True)
        self.settings = {"training": {"seed": 11}}
        self.enterContext(patch.object(parity.job, "extract", return_value=self.settings))
        self.committed = {}
        git = SimpleNamespace(
            DEVNULL=-1, check_output=lambda args, **kw: self.committed[args[-1]]
        )
        self.enterContext(patch.object(parity, "subprocess", git))
        self.pin(parity.job.PLAN, b"{}")
        self.header = {
            "study": parity.job.STUDY,
            "design": digest(b"{}"),
            "experiment": self.settings,
        }
        for name in parity.report.ARTIFACTS:
            (self.folder / name).write_bytes(name.encode())
        self.worker = {
            "job": self.run_id,
            "study": parity.job.STUDY,
            "unchanged": True,
            "model_sha": parity.MODEL,
            "transformers": parity.job.VERSION,
            "device": "synthetic T4",
            "plan": self.header["design"],
            "training": {arm: {} for arm in parity.job.MODELS},
            "validation": {"replay": True},
        }
        self.seal()

    def pin(self, path, raw):
        path.write_bytes(raw)
        self.committed["HEAD:" + path.as_posix()] = raw

    def seal(self):
        raw = encode(self.header)
        (self.folder / "source.json").write_bytes(raw)
        self.worker["source"] = digest(raw)
        self.worker["outputs"] = {
            name: digest((self.folder / name).read_bytes()) for name in parity.report.ARTIFACTS
        }
        (self.folder / "complete.json").write_bytes(encode(self.worker))
        lock = {"worker": self.worker, "job": self.run_id, "plan": self.worker["plan"]}
        self.pin(parity.job.PRED, encode(lock))

    def test_unauthenticated_or_missing_artifacts_are_rejected_before_loading(self):
        with patch.object(parity, "_checkpoint") as load:
            with self.assertRaises(ValueError):
                parity.load_state(expected="0" * 64)
            parity.job.PRED.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "committed"):
                parity.load_state()
            self.seal()
            (self.folder / "source.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                parity.load_state()
            self.seal()
            (self.folder / "complete.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "provenance"):
                parity.load_state()
            self.seal()
            (self.folder / "zero.npz").unlink()
            with self.assertRaisesRegex(ValueError, "provenance"):
                parity.load_state()
            load.assert_not_called()

    def test_checkpoint_digest_precedes_torch_deserialization(self):
        checkpoint = self.folder / "context.pt"
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            parity.load_state()
        checkpoint.unlink()
        checkpoint.symlink_to(self.folder / "shared.pt")
        with self.assertRaises(ValueError):
            parity.load_state()

    def test_local_archive_requires_independent_pin_and_matching_arm_and_run(self):
        values = parameters()
        with patch.object(parity, "_checkpoint", return_value=values):
            record = parity.export_state("context", self.out)
            with self.assertRaises(ValueError):
                parity.export_state("context", self.out)
            with self.assertRaises(ValueError):
                parity.export_state("context", self.folder / "extra.npz")
        self.assertEqual(record["archive_sha"], digest(self.out.read_bytes()))
        options = {"archive": self.out, "archive_sha": record["archive_sha"]}
        with patch.object(parity, "_checkpoint", side_effect=AssertionError("No Torch load")):
            restored = parity.load_state(expected=record["checkpoint"], **options)
        self.assertEqual(set(restored), set(values))
        for key, array in restored.items():
            np.testing.assert_array_equal(values[key], array)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            restored["other"] = np.zeros(0)
        with self.assertRaises(ValueError):
            parity.load_state(archive=self.out)
        with self.assertRaises(ValueError):
            parity.load_state(archive_sha=record["archive_sha"])
        with self.assertRaisesRegex(ValueError, "digest"):
            parity.load_state(archive=self.out, archive_sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            parity.load_state("shared", **options)
        self.worker["other"] = 1
        self.seal()
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            parity.load_state(**options)

    def test_even_pinned_arrays_must_be_finite_complete_fp32(self):
        values = parameters()
        binding = parity._binding(parity._authority(), "context")
        key = "projections.23_o_proj.G"
        for bad in (np.ones((4, 4)), np.ones((4,), "f"), np.full((4, 4), np.inf, "f")):
            np.savez(self.out, binding=binding, **(values | {key: bad}))
            with self.assertRaises(ValueError):
                parity.load_state(archive=self.out, archive_sha=digest(self.out.read_bytes()))
        del values[key]
        np.savez(self.out, binding=binding, **values)
        with self.assertRaises(ValueError):
            parity.load_state(archive=self.out, archive_sha=digest(self.out.read_bytes()))

    def test_cpu_checkpoint_round_trip_and_reported_movement(self):
        import torch

        rng = torch.Generator(device="cpu").manual_seed(11)
        values = {}
        movement = 0
        for i in (19, 23):
            for name, width, size in (("v_proj", 1024, 512), ("o_proj", 2048, 1024)):
                key = f"projections.{i}_{name}."
                values[key + "A"] = torch.randn(4, width, generator=rng) / math.sqrt(width)
                values[key + "B"] = torch.zeros(size, 4)
                values[key + "B"][0, 0] = 1
                gain = torch.randn(4, 4, generator=rng) * 0.02
                movement += float((2 * gain.double()).square().sum())
                values[key + "G"] = -gain
        self.worker["training"]["context"]["movement"] = {"A": 0, "B": 2, "G": math.sqrt(movement)}
        torch.save(values, self.folder / "context.pt")
        self.seal()
        record = parity.export_state("context", self.out)
        restored = parity.load_state(archive=self.out, archive_sha=record["archive_sha"])
        for key, value in values.items():
            np.testing.assert_array_equal(restored[key], value.numpy())
        self.worker["training"]["context"]["movement"]["B"] = 1
        self.seal()
        with self.assertRaisesRegex(ValueError, "reported update"):
            parity.load_state()

    def test_authenticated_join_selects_signed_rows_and_rejects_changed_local_order(self):
        dev, local = self.root / "dev_tone.npz", self.root / "local_tone.npz"
        inputs, prior = self.root / "inputs.json", self.root / "prior.json"
        order = np.tile(np.array([2, 0, 3, 1], dtype=np.int64), (73, 1))
        prompts = np.arange(73, dtype=np.int64).reshape(-1, 1)
        targets = np.full((73, 4, 192), -1, np.int64)
        targets[:, :, 0] = order + 1
        targets[:, :, 1] = parity.STOPS[0]
        np.savez(dev, prompts=prompts, targets=targets)
        np.savez(local, order=order, components=np.arange(73))
        files = {
            name: {"file": path.name, "sha": digest(path.read_bytes())}
            for name, path in (("dev", dev), ("local", local))
        }
        self.pin(inputs, encode({"files": files, "cap": 192, "stops": parity.STOPS}))
        self.pin(prior, encode({"files": {str(inputs): digest(inputs.read_bytes())}}))
        scores = np.zeros((73, 4, 4, 192), np.float32)
        scores[..., 0] = -10 * np.arange(4)[None, :, None] - order[:, None, :]
        generated = np.full_like(targets, -1)
        generated[:, :, 0] = parity.STOPS[0]
        for arm in parity.ARMS:
            logp = np.zeros_like(scores) if arm == "zero" else scores
            np.savez(self.folder / (arm + ".npz"), token_logp=logp, generated=generated)
        self.header.update(files={dev.name: files["dev"]["sha"]}, hardware="toy")
        self.worker.update(hardware="toy", torch="toy", peak_bytes=1000, seconds=6)
        self.worker["validation"].update(tokens=73 * 17, times={"token_logp": 1, "generated": 1})
        for record in self.worker["training"].values():
            record["seconds"] = 1
        self.seal()
        locked = json.loads(parity.job.PRED.read_bytes())
        locked.update(baseline=digest(prior.read_bytes()), source={})
        self.pin(parity.job.PRED, encode(locked))
        baseline = SimpleNamespace(
            job=SimpleNamespace(PRED=prior),
            data=SimpleNamespace(INPUTS=inputs, path=lambda name: self.root / f"{name}_tone.npz"),
            panel=lambda pack, gold, arm, stops, vocab: 73 if arm == "zero" else 73 * 4,
        )
        with patch.object(parity.job, "EXTRA", {}), patch.object(parity.report, "SOURCES", []):
            auth = parity._authority()
            panel = parity._panel(auth, baseline)
            self.assertEqual(panel.prompts[:, 0].tolist(), [0, 36, 72])
            self.assertEqual(panel.targets[1, :, 0].tolist(), [1, 2, 3, 4])
            self.assertEqual(panel.teacher["context"][2, 3, :, 0].tolist(), [-30, -31, -32, -33])
            np.savez(local, order=order[:, ::-1], components=np.arange(73))
            with self.assertRaisesRegex(ValueError, "digest"):
                parity._panel(auth, baseline)
