import io
import tempfile
import unittest
import wave
import zipfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import policy_apptek as run
from scripts import policy_apptek_data as data
from scripts import policy_apptek_inputs as inputs


def wav(signal, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1 if signal.ndim == 1 else signal.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(signal.astype("<i2").tobytes())
    return buf.getvalue()


def paired():
    segments = tuple(data.Segment(("agent", "customer")[i % 2], i * 6400, i * 6400 + 2400, "go") for i in range(24))
    tracks = {role: np.zeros(6400 * 24, dtype="<i2") for role in ("agent", "customer")}
    for s in segments:
        tracks[s.role][s.start:s.end] = (1 + np.arange(2400, dtype="<i2")) * 2
    return segments, tracks


def synthetic_archive(root):
    samples = np.zeros((200000, 2), dtype="<i2")
    fields = {"f": ([], []), "g": ([], [])}
    for i in range(24):
        channel = (i % 2) if i < 23 else 0
        role = "gf"[channel]
        units, moves = fields[role]
        start = i * 8000
        samples[start:start + 3000, channel] = 4000 + i
        units.append(f'<tu id="u{i}" start="{start / 20000}" end="{(start + 3000) / 20000}">word</tu>')
        ref = f"q2ec1.{role}.timed-units.xml#id(u{i})"
        moves.append(f'<move label="check"><pointer href="{ref}"/></move>')
    path = root / inputs.hcrc.ARCHIVE.name
    base = "maptaskv2-2/Data/"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(base + "corpus-resources/maptask-corpus.xml", (
            '<corpus><call id="q2ec1" quad="2">'
            '<participant role="g" href="maptask-participants.xml#id(person_g)"/>'
            '<participant role="f" href="maptask-participants.xml#id(person_f)"/>'
            '</call><call id="q3ec1" quad="not-to-be-opened"/></corpus>'
        ))
        for role, (units, moves) in fields.items():
            for kind, entries in (("timed-units", units), ("moves", moves)):
                z.writestr(f"{base}{kind}/q2ec1.{role}.{kind}.xml", "<rows>" + "".join(entries) + "</rows>")
    pcm = wav(samples, 20000)
    index = data.canonical({"q2ec1": {"bytes": len(pcm), "frames": len(samples), "sha256": data.digest(pcm)}})
    (root / "dialogues").mkdir()
    (root / "dialogues/q2ec1.mix.wav").write_bytes(pcm)
    (root / "train.json").write_bytes(index)
    (root / "audio_license.html").write_bytes(b"synthetic")
    return {"index_sha256": data.digest(index), "annotation_sha256": data.digest(path.read_bytes()),
            "signal_bytes": len(pcm), "minimum": {"rows": 20, "per_class": 1, "speakers": 2, "calls": 1}}


class Signals(unittest.TestCase):
    def test_independent_train_only_reconstruction_and_wave_pin(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as clean:
            root = Path(folder).resolve()
            config = synthetic_archive(root)
            clean.enter_context(patch.object(inputs, "TRAIN_ROOT", root))
            clean.enter_context(patch.object(inputs, "TRAIN_FILES", 1))
            clean.enter_context(patch.object(inputs, "TRAIN_SPEAKERS", 2))
            clean.enter_context(patch.object(inputs, "training_names", return_value=("q2ec1",)))
            clean.enter_context(patch.dict(inputs.SOURCE_PLAN["signals"], license_sha256=data.digest(b"synthetic")))
            clean.enter_context(patch.dict(inputs.TRAIN, **config))
            summary, truth = inputs.training(Mock())
            self.assertEqual(summary["training_actions"], {"agent": 21, "self": 1, "censored": 1})
            self.assertEqual(sum(truth), 21)
            self.assertEqual(summary["coverage"]["rows"], 22)
            emit = Mock()
            self.assertEqual(inputs.training(Mock(), emit), (summary, truth))
            emit.assert_called_once()
            call, items, tracks = emit.call_args.args
            self.assertEqual((call.issue, len(items)), ("q2ec1", len(truth)))
            self.assertEqual((tracks["g"][0], tracks["f"][0]), (4000, 0))
            self.assertEqual((tracks["g"][8000], tracks["f"][8000]), (0, 4001))
            wav_path = root / "dialogues/q2ec1.mix.wav"
            blob = wav_path.read_bytes()
            wav_path.write_bytes(blob[:-1] + b"x")
            with self.assertRaises(ValueError):
                inputs.training(Mock())

    def test_exclusive_intervals_confirm_declared_channels_without_reassignment(self):
        intervals, tracks = paired()
        report = inputs.audit(intervals, tracks, 16000)
        self.assertEqual(report["windows_min"], 12)
        self.assertGreaterEqual(report["advantage_min_db"], 3.0)
        self.assertAlmostEqual(report["agreement_min"], 1.0)
        for wrong in (dict.fromkeys(tracks, tracks["agent"]), {"agent": tracks["customer"], "customer": tracks["agent"]}):
            with self.assertRaises(ValueError):
                inputs.audit(intervals, wrong, 16000)
        with self.assertRaises(ValueError):
            inputs.audit(intervals[:18], tracks, 16000)
        with self.assertRaises(ValueError):
            inputs.audit(tuple((*intervals, data.Segment("agent", 0, 24 * 6400, "go"))), tracks, 16000)

    def test_mono_split_audio_exact_format(self):
        signal = np.arange(4096, dtype="<i2")
        np.testing.assert_array_equal(signal, inputs.read_pcm(wav(signal), len(signal)))
        for bad in (wav(signal, 8000), wav(np.stack((signal, signal), 1)), wav(signal)[:-3], b""):
            with self.assertRaises(ValueError):
                inputs.read_pcm(bad, len(signal))
        with self.assertRaises(ValueError):
            inputs.read_pcm(wav(signal), len(signal) + 1600)

    def test_only_current_suffix_and_no_filter_lookahead(self):
        for rate in (16000, 20000):
            signal = np.random.default_rng(1280).integers(-16000, 16000, size=3 * rate, dtype="<i2")
            cropped = inputs.clip(signal, 0, 2 * rate, rate)
            self.assertEqual(len(cropped), 40960)
            if rate == 16000:
                self.assertEqual(cropped, signal[2 * rate - 20480:2 * rate].tobytes())
            signal[:rate // 2] = 1
            signal[2 * rate:] = 32000
            self.assertEqual(cropped, inputs.clip(signal, 0, 2 * rate, rate))
            short = inputs.clip(signal, rate, rate + rate // 4, rate)
            signal[:rate] = 0
            signal[rate + rate // 4:] = 0
            self.assertEqual(short, inputs.clip(signal, rate, rate + rate // 4, rate))
            self.assertEqual(len(short), 8000)
        with self.assertRaises(ValueError):
            inputs.clip(np.zeros(1600, dtype="<i2"), 1, 1500, 16000)

    def test_only_hcrc_train_paths_allowed(self):
        self.assertEqual(len(inputs.training_names()), 64)
        self.assertEqual({name[1] for name in inputs.training_names()}, set("2468"))
        with patch.object(inputs, "TRAIN_ROOT", Path("absent-p98-fixture")), self.assertRaises(ValueError):
            inputs.training(Mock())
        self.assertEqual(inputs.training_frames("q6ec2", 1921013, 16333713), 1921013)
        with self.assertRaises(ValueError):
            inputs.training_frames("q6ec2", 16333713, 16333713)
        with self.assertRaises(ValueError):
            inputs.training_frames("q2ec2", 1921013, 16333713)


class Execution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_no_score_second_open_even_after_interruption(self):
        with self.assertRaises(ValueError):
            run.claim_score(self.root, {"verified": False}, "bind")
        check = {"verified": True, "prediction_sha256": "a" * 64, "fit_sha256": "b" * 64, "rows": 50}
        run.claim_score(self.root, check, "bind")
        with self.assertRaises(FileExistsError):
            run.claim_score(self.root, check, "bind")
        with self.assertRaises(FileExistsError):
            run.claim_score(self.root, check, "other")

    def test_guards_are_local_and_monotonic(self):
        with self.assertRaises(ValueError):
            run.Budget(901, Mock())
        budget = run.Budget(10, Mock(side_effect=[(1, 42, 0), (1, 41, 0), (1, 42, 0)]))
        budget.check(True)
        budget.check(True)
        with self.assertRaises(RuntimeError):
            budget.check(True)
        for stop in ((1, 42, 1), (2, 42, 0), (1, 43, 0)):
            budget = run.Budget(10, Mock(side_effect=[(1, 42, 0), stop]))
            budget.check(True)
            with self.assertRaises(RuntimeError):
                budget.check(True)
        with patch.object(run.io, "peak", return_value=(4096 << 20) + 1), self.assertRaises(MemoryError):
            run.Budget(10, Mock()).check(True)

    def test_artifacts_bound_to_earlier_stage(self):
        value = {"answer": [3, 7]}
        sha = run.seal(self.root, "paired", value)
        self.assertEqual(run.read_seal(self.root, "paired", sha), value)
        self.assertEqual(run.seal(self.root, "paired", value), sha)
        with self.assertRaises(ValueError):
            run.read_seal(self.root, "paired", "c" * 64)
        with self.assertRaises(ValueError):
            run.seal(self.root, "paired", {"answer": [4]})

    def test_score_proof_requires_independent_equal_forecast_and_fit(self):
        original = {"prediction_sha256": "a" * 64, "fit_sha256": "b" * 64, "rows": 60}
        run.proof(original, dict(original, verified=True))
        for key in original:
            wrong = dict(original, verified=True)
            wrong[key] = None
            with self.assertRaises(ValueError):
                run.proof(original, wrong)
        with self.assertRaises(ValueError):
            run.proof(original, dict(original, verified=False))

    def test_invalid_held_role_does_not_become_a_customer_offer(self):
        segments, tracks = paired()
        call = data.Call("x", "en-AU", 16000, len(tracks["agent"]), {"customer": "a", "agent": "b"},
                         {"customer": 2, "agent": 1}, segments)
        got, counts = data.offers(call)
        self.assertEqual(len(got), 12)
        self.assertEqual(counts["accepted"], 12)
        self.assertTrue(all(x.role == "customer" for x in got))
        swapped = replace(call, segments=tuple(replace(s, role="agent") for s in segments))
        self.assertFalse(data.offers(swapped)[0])
