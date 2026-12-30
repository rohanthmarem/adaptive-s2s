from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from scripts import v6_crosswave_check as check
from scripts import v6_crosswave_features as inputs
from scripts.v6_polyglot_portable_source import array_hash
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

PLAN = check.PLAN.with_name("crosswave_portable_plan.json")
SHA = "4c760b81966ff671f653befca10420b9f94b90eaea43fc766d287c3d320c281b"
REPORT = PLAN.with_name("crosswave_apple.json")
HERE = Path("scripts/v6_crosswave_apple.py")


def design():
    if pin(PLAN) != SHA:
        raise ValueError("Changed XLS-R recording protocol")
    plan = committed(PLAN)
    for path, expected in plan["pins"].items():
        if pin(Path(path)) != expected:
            raise ValueError("Changed recording dependency")
    return plan


def load():
    import torch

    from adaptive_s2s.crosswave import Stem

    torch.set_num_threads(1)
    source = check.verify(check.CHECK) / "stem.npz"
    with torch.device("meta"):
        model = Stem()
    with np.load(source, allow_pickle=False) as z:
        model.load_state_dict(
            {k: torch.from_numpy(z[k]) for k in z.files}, assign=True, strict=True
        )
    return model.eval().requires_grad_(False)


def official(stem):
    import torch
    import transformers
    from transformers import Wav2Vec2Config
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2FeatureEncoder

    if transformers.__version__ != "5.27.1":
        raise ValueError("Expected the registered Transformers version")
    config = Wav2Vec2Config(
        conv_dim=[512] * 7,
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_bias=True,
        feat_extract_norm="layer",
    )
    with torch.device("meta"):
        encoder = Wav2Vec2FeatureEncoder(config)
    state = {}
    for name, value in stem.state_dict().items():
        group, i, key = name.split(".")
        unit = {"convs": "conv", "norms": "layer_norm"}[group]
        state[f"conv_layers.{i}.{unit}.{key}"] = value
    encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.eval().requires_grad_(False)


def distance(actual, expected):
    import torch

    if (
        actual.shape != expected.shape
        or actual.ndim != 3
        or actual.shape[0] != 1
        or actual.shape[2] != 512
        or not actual.shape[1]
        or actual.shape[1] % 4
        or actual.dtype != torch.float32
        or expected.dtype != torch.float32
    ):
        raise ValueError("Inconsistent native shapes")
    error = float((actual - expected).abs().max())
    if not error <= 0.0002:
        raise ValueError(f"Apple XLS-R stem max absolute error {error}")
    return error


def stream(model, recording):
    import torch

    pieces = []
    state = None
    for block in recording.split(1280 * 16, dim=1):
        piece, state = model.features(block, state)
        if not torch.equal(state, block[:, -80:]):
            raise ValueError("Incorrect carry between waveform blocks")
        pieces.append(piece)
    return torch.cat(pieces, dim=1)


def compare(model, pcm, expected):
    import torch

    result = stream(model, pcm)
    delta = distance(result, expected)
    count = result.shape[1]
    cut = max(count // 8, 1) * 4
    changed = pcm.clone()
    changed[:, cut * 320 :] += 0.125
    prefix = stream(model, changed)[:, :cut]
    if not torch.equal(prefix, result[:, :cut]) or not torch.equal(
        result, stream(model, pcm)
    ):
        raise ValueError("Noncausal or inconsistent recording replay")
    packet = inputs.convolve([pcm[0].numpy()], np.array([count // 4]), model)
    if not np.array_equal(packet.view("u2"), result[0].half().numpy().view("u2")):
        raise ValueError("Training inputs differ at the FP16 boundary")
    return {
        "frames": count,
        "prefix": cut,
        "max_abs": delta,
        "half": array_hash(packet),
        "exact": True,
    }


def run():
    import torch
    from torch.nn.functional import pad

    from adaptive_s2s import crosswave_hf as hf

    design()
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Apple Silicon required")
    model = load()
    reference = official(model)
    spec = check.specification()["checks"]
    rows = []
    with torch.inference_mode():
        for signals, _ in hf._signals(spec):
            for pcm in signals.split(1):
                target = reference(pad(pcm, (80, 0)) * 32).transpose(1, 2)
                rows.append(compare(model, pcm, target))
    return {
        "plan": SHA,
        "worker": pin(HERE),
        "stem": committed(check.STEM)["stem"],
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "system": platform.system(),
        "machine": platform.machine(),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.check and REPORT.exists():
        raise FileExistsError(REPORT)
    value = run()
    if args.verify:
        if committed(REPORT) != value:
            raise ValueError("Apple stem replay changed")
    else:
        write_once(REPORT, value)
    print(
        "verified" if args.verify else "checked",
        [r["max_abs"] for r in value["rows"]],
        check.digest(REPORT),
    )


if __name__ == "__main__":
    main()
