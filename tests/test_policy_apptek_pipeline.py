import hashlib
import io
import json
import tempfile
import unittest
import wave
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_apptek as run
from scripts import policy_apptek_data as data
from scripts import policy_apptek_inputs as inputs
from scripts import policy_apptek_net as net
from scripts import policy_apptek_steps as steps
from scripts import policy_hvb_views as views


class Output(io.BytesIO):
    status = 200

    def getheader(self, name, default=None):
        return default


def audio_bytes(values):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(values.tobytes())
    return stream.getvalue()


def simulated_files():
    files, splits, merged = {}, [], []
    for number in (1, 2):
        base = f"audio/fiction_{number}"
        info = {"domain": "unit", "accent": "en-AU"}
        turns = []
        for k, role in enumerate(("agent", "customer")):
            actor = {"speaker_id": f"fixture_{number}_{k}", "role": role, "gender": "female"}
            name = base + f"_channel{k + 1}.wav"
            words = ("start", "hello")[k]
            splits.append({**info, **actor, "file_name": name, "text": " ".join([words] * 12)})
            signal = np.zeros(160000, dtype="<i2")
            for i in range(k, 24, 2):
                start = i * 6400
                signal[start:start + 2400] = ((np.arange(2400) % (71 + i)) * 90 + 5 * number).astype("<i2")
                turns.append({**actor, "text": words, "start": start / 16000, "end": (start + 2400) / 16000})
            files["test/en-AU/" + name] = audio_bytes(signal)
        merged.append({**info, "duration": 10, "segments": turns, "file_name": base + ".wav"})
    for kind, rows in zip(net.KINDS, (splits, merged), strict=True):
        files[f"{kind}/en-AU/metadata.jsonl"] = b"".join(map(data.canonical, rows))
    result = {net.resolve(name): raw for name, raw in files.items()}
    for kind in net.KINDS:
        entries = []
        for name, raw in files.items():
            if name.startswith(kind + "/"):
                oid = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                entry = {"type": "file", "path": name, "size": len(raw), "oid": oid}
                if name.endswith(".wav"):
                    entry["lfs"] = {"size": len(raw), "oid": data.digest(raw)}
                entries.append(entry)
        result[net.tree(kind, "en-AU")] = data.canonical(entries)
    return result


def artificial_training(check, emit=None):
    signal = np.random.default_rng(9).integers(-8000, 8000, size=200000, dtype="<i2")
    events = tuple(data.Segment(("g", "f")[i % 2], i * 8000, i * 8000 + 3000, "start") for i in range(24))
    call = data.Call("training", "fit", 20000, len(signal), {"g": "u", "f": "v"}, {"g": 0, "f": 1}, events)
    items = data.offers(call)[0]
    labels = [i % 2 for i in range(len(items))]
    if emit:
        emit(call, items, {"g": signal, "f": signal[::-1]})
    return {"truth_sha256": data.key(labels), "examples_sha256": data.key([asdict(x) for x in items])}, labels


def listener(name, check):
    def encode(raw, monitor):
        return np.stack([np.full(views.WIDTH[name], chunk[0], dtype="<f4") for chunk in raw])
    return encode


class Pipeline(unittest.TestCase):
    def test_fake_channel_files_all_stages_and_no_early_labels(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as clean:
            root = Path(folder).resolve()
            work, receipts = root / "local", root / "public"
            work.mkdir()
            clean.enter_context(patch.object(run, "ROOT", receipts))
            clean.enter_context(patch.object(run, "WORK", work))
            clean.enter_context(patch.object(run, "Monitor", return_value=lambda: (1, 0, 0)))
            clean.enter_context(patch.object(run, "registration", return_value={"study": "P98"}))
            clean.enter_context(patch.object(run, "p95_exposure", return_value={"veto": "channel_mapping"}))
            clean.enter_context(patch.object(run.io, "committed", side_effect=lambda paths: {
                str(path): path.read_bytes() for path in paths}))
            clean.enter_context(patch.object(inputs, "training", side_effect=artificial_training))
            clean.enter_context(patch.object(views, "listener", side_effect=listener))
            clean.enter_context(patch.dict(data.HELD, accents=["en-AU"], calls=2, speakers=4, channels=4, segments=48))
            clean.enter_context(patch.dict(data.SUPPORT, scored=2, pairs=1, dyads=2, discordant_dyads=1))
            files = simulated_files()
            requests = []
            instant = [100.]
            transfer = net.Transfer

            @contextmanager
            def opener(url):
                requests.append(url)
                yield Output(files[url])

            def advance(seconds):
                instant[0] += seconds

            def fake_transfer(root, check):
                return transfer(root, check, opener=opener, clock=lambda: instant[0], sleep=advance)

            clean.enter_context(patch.object(net, "Transfer", side_effect=fake_transfer))
            with patch.object(data, "outcome", side_effect=AssertionError("premature outcome")):
                for stage in run.STAGES[:-1]:
                    if stage in run.CHUNKED:
                        partial = run.execute(stage, 90, 1)
                        self.assertTrue(partial["paused"], stage)
                        self.assertFalse(run.receipt(stage).exists())
                    done = run.execute(stage, 90)
                    self.assertFalse(done["paused"], stage)
                    self.assertFalse(done["blocked"], stage)
                    self.assertEqual(done["receipt_sha256"], data.digest(run.receipt(stage).read_bytes()))
            self.assertEqual(set(requests), set(files))
            self.assertEqual(len(requests), len(files))
            run.execute("score", 90)
            grade = json.loads(run.receipt("score").read_bytes())["result"]
            self.assertEqual(grade["offered"], 24)
            self.assertEqual(grade["outcomes"]["agent"], 22)
            self.assertEqual(grade["outcomes"]["censored"], 2)
            with self.assertRaises(FileExistsError):
                run.execute("score", 90)
            for public in receipts.glob("*.json"):
                for hidden in (b"fixture_", b"fiction_", b"hello", b"metadata.jsonl"):
                    self.assertNotIn(hidden, public.read_bytes())
            (receipts / "score.json").unlink()
            with patch.object(inputs, "census", side_effect=AssertionError("second opening")):
                with self.assertRaises(FileExistsError):
                    run.execute("score", 90)

    def test_shard_tamper_blocks_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            blocks = [views.write_block(root, side, 0, [b"\x01\x00" * 1600], False) for side in data.SIDES]
            ctx = run.Context("small", root, "fixture", {}, run.Budget(20, lambda: (1, 0, 0)), 1)
            with patch.object(views, "listener", side_effect=listener):
                self.assertTrue(steps.capture(ctx, blocks)["paused"])
                name = views.feature_path(root, "small", 0)
                name.write_bytes(name.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    steps.capture(ctx, blocks)
            self.assertFalse(views.feature_path(root, "small", 1).exists())
