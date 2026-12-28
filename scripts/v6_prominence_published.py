import argparse
import hashlib
import importlib.util
import io
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import v6_libri_data as data
from scripts import v6_prominence_train as trial
from scripts import v6_prominence_units as audit
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed, write_json

PLAN = trial.PLAN.with_name("prominence_published_plan.json")
SPEC = json.loads(PLAN.read_bytes())
ROOT = Path(SPEC["environment"]["assets"])
LOCK = PLAN.with_name("prominence_published_predictions.json")
PRIVATE = ROOT / "release.npz"


def assets():
    pin = SPEC["checkpoints"]
    yield ROOT / "model.pt", pin["url"], pin["digest"]
    origin = (
        pin["upstream"].replace("github.com", "raw.githubusercontent.com").replace("/tree/", "/")
    )
    for name, sha in SPEC["modules"].items():
        url = origin + "/emphases/" + name.replace("_", "/")
        yield ROOT / "reference" / name, url, sha


def retrieve(path, url, sha):
    import requests

    if path.is_file():
        if digest(path) != sha:
            raise ValueError("Stored emphasis source changed")
        return
    with requests.get(url, timeout=(5, 20), stream=True) as response:
        response.raise_for_status()
        raw = bytearray()
        for chunk in response.iter_content(65536):
            raw.extend(chunk)
            if len(raw) > 4 << 20:
                raise ValueError("Unexpected published file size")
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Unexpected published asset")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(raw)


def prepare():
    committed(PLAN)
    for path, url, sha in assets():
        retrieve(path, url, sha)
        print(path.name, sha)


def seconds(words, duration):
    audit.gaps(words, duration)
    spans = []
    spoken = []
    previous = 0.0
    for _, start, end in words:
        if start - previous > 1 / 24000:
            spans.append((previous, start))
            spoken.append(False)
        spans.append((start, end))
        spoken.append(True)
        previous = end
    if duration - previous > 1 / 24000:
        spans.append((previous, duration))
        spoken.append(False)
    return np.array(spans), np.array(spoken)


def frame_bounds(spans):
    return (spans * 16000 / 160).astype(np.int64)


def intervals(words, duration):
    spans, spoken = seconds(words, duration)
    return frame_bounds(spans), spoken


def word_sums(x, spans):
    if (
        spans.ndim != 2
        or spans.shape[1] != 2
        or not len(spans)
        or spans.dtype.kind not in "iu"
        or np.any(spans < 0)
        or np.any(spans[:, 0] > spans[:, 1])
        or np.any(spans[1:, 0] < spans[:-1, 1])
    ):
        raise ValueError("Invalid emphasis frame intervals")
    return torch.stack([x[..., left:right].sum(-1) for left, right in spans], dim=-1)


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Conv1d(80, 80, 3, padding=1)

        def block():
            layers = []
            for _ in range(6):
                layers.extend([nn.Conv1d(80, 80, 3, padding=1), nn.ReLU()])
            return nn.Sequential(*layers)

        self.frame_encoder = block()
        self.word_decoder = block()
        self.output_layer = nn.Conv1d(80, 1, 3, padding=1)

    def forward(self, x, bounds):
        if x.ndim != 3 or x.shape[:2] != (1, 80):
            raise ValueError("Expected one mel spectrogram")
        features = self.frame_encoder(self.input_layer(x))
        words = word_sums(features, bounds)
        return self.output_layer(self.word_decoder(words)).sigmoid().ravel()


def load(path):
    raw = path.read_bytes()
    pin = SPEC["checkpoints"]
    if len(raw) != pin["bytes"] or hashlib.sha256(raw).hexdigest() != pin["digest"]:
        raise ValueError("Wrong published weights")
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if any(pin[k] != ckpt[k] for k in ("epoch", "step")):
        raise ValueError("Wrong training step")
    m = Stack()
    m.load_state_dict(ckpt["model"], strict=True)
    return m.eval()


def verified_source(path):
    raw = path.read_bytes()
    if SPEC["modules"].get(path.name) != hashlib.sha256(raw).hexdigest():
        raise ValueError("Expected pinned published module")
    return raw


def reference(model):
    from importlib import import_module

    import pypar

    for dependency in ("librosa", "torchaudio", "huggingface_hub"):
        import_module(dependency)

    config = SimpleNamespace(
        CHANNELS=80,
        NUM_FEATURES=80,
        NUM_MELS=80,
        LAYERS=6,
        ENCODER_KERNEL_SIZE=3,
        DECODER_KERNEL_SIZE=3,
        ACTIVATION_FUNCTION=nn.ReLU,
        DROPOUT=None,
        DOWNSAMPLE_METHOD="sum",
        DOWNSAMPLE_LOCATION="intermediate",
        SAMPLE_RATE=16000,
        HOPSIZE=160,
        NUM_FFT=1024,
        WINDOW_SIZE=1024,
        NORMALIZE=False,
        METHOD="neural",
        LOSS="bce",
    )

    def upstream(name):
        path = ROOT / "reference" / name
        verified_source(path)
        spec = importlib.util.spec_from_file_location("published_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    with patch.dict(
        sys.modules,
        {"emphases": config, "torchutil": SimpleNamespace(), "pyfoal": SimpleNamespace()},
    ):
        config.model = SimpleNamespace(Layers=upstream("model_layers_convolution.py").Convolution)
        mel = upstream("data_preprocess_mels.py")
        core = upstream("core.py")
        config.convert = upstream("convert.py")
        config.downsample = core.downsample
        config.data = SimpleNamespace(
            preprocess=SimpleNamespace(from_audio=lambda signal, gpu: mel.from_audio(signal)[None])
        )
        original = upstream("model_core.py").Model()
    original.load_state_dict(model.state_dict(), strict=True)
    original.eval()

    class PublishedBounds(list):
        word_bounds = pypar.Alignment.word_bounds

        def __getitem__(self, index):
            value = super().__getitem__(index)
            return PublishedBounds(value) if isinstance(index, slice) else value

    def predict(x, seconds, spans):
        alignment = PublishedBounds(pypar.Word("w", [pypar.Phoneme("w", a, b)]) for a, b in seconds)
        pairs = list(core.preprocess(alignment, x, 24000))
        if len(pairs) != 1:
            raise ValueError("Expected one published evaluation window")
        inputs, bounds = pairs[0]
        if not torch.equal(bounds[0].T, torch.from_numpy(spans)):
            raise ValueError("Interval conversion changed")
        logits = original(
            inputs, torch.tensor([inputs.shape[-1]]), bounds, torch.tensor([len(spans)])
        )
        return core.postprocess(logits).ravel()

    return predict


def features():
    import librosa
    import torchaudio

    window = torch.hann_window(1024)
    mel = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=1024, n_mels=80))
    resample = torchaudio.transforms.Resample(24000, 16000)

    def run(x, n):
        pcm = F.pad(resample(x), (432, 432))[:, :n]
        padded = F.pad(pcm, (432, 432), mode="reflect")
        spec = torch.stft(
            padded[0], 1024, hop_length=160, window=window, center=False, return_complex=True
        )
        energy = spec.real.square() + spec.imag.square()
        return (mel @ torch.sqrt(energy + 1e-6)).clamp_min(1e-5).log()[None]

    return run


def identity():
    from importlib.metadata import version

    import librosa
    import torchaudio

    versions = [
        f"torch=={torch.__version__}",
        f"torchaudio=={torchaudio.__version__}",
        f"librosa=={librosa.__version__}",
        f"pypar=={version('pypar')}",
    ]
    if versions != SPEC["dependencies"]:
        raise ValueError("Unexpected reference library versions")
    if (
        committed(audit.RESULT) != SPEC["seals"]["unit_audit"]
        or committed(trial.PREDICTIONS) != SPEC["seals"]["prediction"]
        or digest(data.WORK / "samples.json") != SPEC["seals"]["audio"]
    ):
        raise ValueError("Frozen input mismatch")
    return {
        "manifest": committed(PLAN),
        "runner": committed(Path("scripts/v6_prominence_published.py")),
        "intervals": committed(Path("scripts/v6_prominence_units.py")),
        "versions": versions,
    }


def audio(stem, meta):
    raw = (data.WORK / "audio" / (stem + ".wav")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Recording changed")
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getparams()[:4] != (1, 2, 24000, meta["samples"]):
            raise ValueError("Unexpected PCM")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    return torch.from_numpy(pcm / 32768.0)[None]


@torch.inference_mode()
def capture():
    torch.set_num_threads(1)
    pins = identity()
    if PRIVATE.exists():
        raise FileExistsError("Recover existing outputs via freeze")
    model = load(ROOT / "model.pt")
    verify = reference(model)
    prep = features()
    table, groups, *_ = trial.cache.source()
    samples = json.loads((data.WORK / "samples.json").read_bytes())["rows"]
    values = {"spoken": [], "without_silence": [], "nonspeech": [], "positions": []}
    errors = []
    for stems in groups.values():
        for stem in stems:
            if table[stem]["split"] != "test":
                continue
            pcm = audio(stem, samples[stem])
            duration = pcm.shape[-1] / 24000
            bounds, spoken = seconds(table[stem]["words"], duration)
            spans = frame_bounds(bounds)
            n = int(bounds[-1, 1] * 16000 // 160) * 160
            feat = prep(pcm, n)
            scores = model(feat, spans)
            published = verify(pcm, bounds, spans)
            err = float((published - scores).abs().max())
            if not np.isfinite(err) or err > SPEC["reference"]["probability_tolerance"]:
                raise ValueError(f"Published network disagreement {err}")
            errors.append(err)
            values["spoken"].append(published[spoken].numpy())
            values["without_silence"].append(model(feat, spans[spoken]).numpy())
            values["nonspeech"].append(published[~spoken].numpy())
            values["positions"].append(spoken)
    save(
        PRIVATE,
        pins | {"turns": len(errors), "max_abs": max(errors)},
        {k: np.concatenate(v) for k, v in values.items()},
    )
    freeze()


def validate(f, words=6717, gaps=1406):
    expected = {
        "spoken": words,
        "without_silence": words,
        "nonspeech": gaps,
        "positions": words + gaps,
    }
    if (
        set(f) != set(expected)
        or any(
            f[k].shape != (n,) or not ((0 <= f[k]) & (f[k] <= 1)).all() for k, n in expected.items()
        )
        or f["positions"].dtype != bool
        or f["positions"].sum() != words
    ):
        raise ValueError("Missing release predictions")
    return expected


def freeze():
    record = json.loads(PRIVATE.with_suffix(".json").read_bytes())
    h = record["inputs"]
    if (
        h != identity() | {"turns": 364, "max_abs": h["max_abs"]}
        or not 0 <= h["max_abs"] <= 1e-5
        or not cached(PRIVATE, h)
    ):
        raise ValueError("Incomplete published reference")
    with np.load(PRIVATE) as f:
        expected = validate(f)
    write_json(LOCK, record | {"lengths": expected})
    print(digest(LOCK), h["turns"], h["max_abs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    tasks = {"capture": capture, "freeze": freeze, "prepare": prepare}
    cli.add_argument("step", choices=tasks)
    opt = cli.parse_args()
    tasks[opt.step]()
