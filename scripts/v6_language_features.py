import argparse
import io
import json
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import soxr

from scripts import v6_language_data as data
from scripts.v6_cache import cached, digest, save

RATE = data.SPEC["input_rate"]
ARMS = [*data.SPEC["controls"][2:], *data.SPEC["models"]]
BASE = data.ROOT.parent
V5 = Path("out/causal_prosody_v5_rank/student.pt")
TEACHER = Path("out/e2v_study/emotion2vec_base.pt")


def normalize(x, sr):
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) * RATE < 1280 * sr:
        raise ValueError("Invalid mono input")
    if sr != RATE:
        x = soxr.resample(x, sr, RATE)
    return np.ascontiguousarray(x, dtype=np.float32)


def audio(name, rows):
    with ZipFile(data.ROOT / f"{name}.zip") as z:
        return [
            normalize(*sf.read(io.BytesIO(z.read(p)), dtype="float32"))
            for p, s, y in rows
        ]


class Bank:
    def __init__(self, lengths, width):
        self.lengths = np.array(lengths, dtype=np.int64)
        if min(self.lengths) <= 0:
            raise ValueError("Empty utterance")
        self.offsets = np.r_[0, np.cumsum(self.lengths)]
        self.states = np.empty((self.offsets[-1], width), dtype=np.float16)
        self.done = np.zeros(len(self.lengths), dtype=bool)

    def add(self, ids, values):
        if (
            values.ndim != 3
            or values.shape[0] != len(ids)
            or self.states.shape[-1] != values.shape[2]
            or len(set(ids)) != len(ids)
            or self.done[ids].any()
            or self.lengths[ids].max() > values.shape[1]
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid or duplicate hidden states")
        for i, h in zip(ids, values, strict=True):
            self.states[self.offsets[i] : self.offsets[i + 1]] = h[: self.lengths[i]]
        self.done[ids] = True

    def finish(self):
        if not self.done.all() or not np.isfinite(self.states).all():
            raise ValueError("Incomplete features")
        return {"states": self.states, "lengths": self.lengths}


def energy(waves):
    x = [
        [len(w) / (3 * RATE), np.log10(max(float(w @ w) / len(w), 1e-12)) / 3]
        for w in waves
    ]
    return {
        "states": np.asarray(x, np.float16),
        "lengths": np.ones(len(x), dtype=np.int64),
    }


def teacher_states(model, waves):
    import torch
    from torch.nn.functional import layer_norm

    lengths = [1 + (len(w) - 400) // 320 for w in waves]
    result = Bank(lengths, 768)
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        groups[length].append(i)
    start = time.monotonic()
    done = 0
    for size, group in sorted(groups.items()):
        samples = 400 + (size - 1) * 320
        for first in range(0, len(group), 8):
            ids = group[first : first + 8]
            x = torch.stack(
                [
                    layer_norm(torch.from_numpy(waves[i]), waves[i].shape)[:samples]
                    for i in ids
                ]
            )
            states = model.extract_features(x)["x"]
            if states.shape[1] != size:
                raise ValueError("Teacher changed frame count")
            result.add(ids, states.float().cpu().numpy())
            done += len(ids)
            if done // 50 != (done - len(ids)) // 50:
                print("teacher", done, round(time.monotonic() - start, 2), flush=True)
    return result.finish()


def acoustics(waves):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    lengths = [len(w) // 1280 * 4 for w in waves]
    result = Bank(lengths, 42)
    for i, (w, n) in enumerate(zip(waves, lengths, strict=True)):
        frames, _, _ = extract_causal_frames(w[: n * 320])
        if len(frames) != n:
            raise ValueError("Causal frame count changed")
        result.add([i], frames[None])
    return result.finish()


def local_states(encode, frames, lengths):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    if np.any(lengths % 4) or len(frames) != lengths.sum():
        raise ValueError("Expected complete, compact 80 ms ticks")
    splits = torch.from_numpy(frames).split(lengths.tolist())
    result = None
    for group in np.array_split(
        np.argsort(lengths, kind="stable"), (len(lengths) + 15) // 16
    ):
        x = pad_sequence([splits[i] for i in group], batch_first=True).float()
        states = encode(x)
        if result is None:
            result = Bank(lengths // 4, states.shape[-1])
        if states.shape[1] * 4 != x.shape[1]:
            raise ValueError("Causal tick count changed")
        result.add(group, states.float().cpu().numpy())
    return result.finish()


def checkpoint(arm):
    if arm in ("duration_rms", "causal42"):
        return None
    if arm == "emotion2vec_base":
        return TEACHER
    if arm == "v5":
        return V5
    return BASE / "release" / arm / "encoder.pt"


def inputs(name, arm, rows):
    meta = {
        "plan": digest(data.PLAN),
        "loader": digest(Path(data.__file__)),
        "script": digest(Path(__file__)),
        "order": data.identity(rows),
        "arm": arm,
        "archive": data.SPEC["archives"][name]["sha256"],
    }
    if (path := checkpoint(arm)) is not None:
        expected = data.SPEC["models"][arm]
        if arm in ("continued", "wide"):
            meta["width_lock"] = digest(Path(data.SPEC["width_lock"]))
            expected = json.loads(
                data.PLAN.with_name(f"release_{arm}_dev.json").read_bytes()
            )["weights"]
        if expected != digest(path):
            raise ValueError("Unmatched encoder")
        meta["encoder"] = expected
    if arm not in ("duration_rms", "emotion2vec_base"):
        meta["frontend"] = digest(Path("src/adaptive_s2s/causal_prosody.py"))
        if arm not in ("causal42", "v5"):
            meta["network"] = digest(Path("src/adaptive_s2s/streaming_affect.py"))
    if arm == "emotion2vec_base":
        meta["teacher_config"] = digest(TEACHER.with_name("config.yaml"))
        meta["teacher_loader"] = digest(Path("scripts/e2v_features.py"))
    return meta


def get_path(name, arm):
    return data.ROOT / name / f"{arm}.npz"


def verify(name, arm):
    rows = data.read(name)
    path = get_path(name, arm)
    if not cached(path, inputs(name, arm, rows)):
        raise ValueError(f"Missing or stale features for {name}/{arm}")
    return path


def model_fn(arm):
    import torch

    if arm == "emotion2vec_base":
        from scripts.e2v_features import load_teacher

        return load_teacher("cpu")
    if arm == "v5":
        from adaptive_s2s.causal_prosody import load_causal_student

        return load_causal_student(V5)[0].eval().encode_ticks
    from adaptive_s2s.affect_runtime import load_model

    model = load_model(
        torch.load(checkpoint(arm), weights_only=True, map_location="cpu")
    )
    return lambda x: model.encode(x)[0]


def extract(arm, corpora):
    import torch

    torch.set_num_threads(1)
    model = None
    for name in corpora:
        started = time.monotonic()
        rows = data.read(name)
        path = get_path(name, arm)
        source = inputs(name, arm, rows)
        if cached(path, source):
            continue
        with torch.inference_mode():
            if checkpoint(arm) and model is None:
                model = model_fn(arm)
            if arm == "duration_rms":
                payload = energy(audio(name, rows))
            elif arm == "causal42":
                payload = acoustics(audio(name, rows))
            elif arm == "emotion2vec_base":
                payload = teacher_states(model, audio(name, rows))
            else:
                with np.load(verify(name, "causal42")) as raw:
                    payload = local_states(model, raw["states"], raw["lengths"])
        save(path, source, payload)
        print(
            name,
            arm,
            payload["states"].shape,
            round(time.monotonic() - started, 2),
            flush=True,
        )
        del payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--corpus", choices=list(data.SPEC["archives"]))
    args = parser.parse_args()
    extract(args.arm, [args.corpus] if args.corpus else list(data.SPEC["archives"]))
