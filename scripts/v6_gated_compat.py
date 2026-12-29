from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from adaptive_s2s import gated_wave as wave
from adaptive_s2s.causal_frontend import CausalSpeechStem
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

ROOT = Path("out/encoder_v6/wf")
SPEC = Path("experiments/encoder_v6/wf_plan.json")
PARITY = SPEC.with_name("wf_parity.json")
ASSET = ROOT / "base/pytorch_model.bin"


def protocol():
    plan = committed(SPEC)
    expected = json.loads(json.dumps(asdict(wave.Geometry())))
    if (
        plan["study"] != "gated_wave_16"
        or any(plan["context"][k] != v for k, v in expected.items())
        or any(sha(SPEC.with_name(k)) != v for k, v in plan["pins"].items())
    ):
        raise ValueError("Changed feature study")
    return plan


def pretrained():
    base = protocol()["base"]
    if ASSET.stat().st_size != base["bytes"] or digest(ASSET) != base["sha"]:
        raise ValueError("Unexpected checkpoint")
    return torch.load(ASSET, weights_only=True, mmap=True, map_location="cpu")


def stem(state):
    model = CausalSpeechStem()
    model.projection = nn.Identity()
    for i, (conv, norm) in enumerate(zip(model.convs, model.norms, strict=True)):
        key = f"feature_extractor.conv_layers.{i}."
        for module, label in ((conv, "conv"), (norm, "layer_norm")):
            weights = {}
            for name, t in module.state_dict().items():
                v = state.get(key + label + "." + name)
                if (
                    v is None
                    or v.shape != t.shape
                    or v.dtype != t.dtype
                    or not torch.isfinite(v).all()
                ):
                    raise ValueError("Invalid WavLM stem")
                weights[name] = v
            module.load_state_dict(weights)
    return model.requires_grad_(False).eval()


def gaps(xs, ys, limit):
    if not xs or len(xs) != len(ys):
        raise ValueError("Missing acoustic view")
    errors = []
    for x, y in zip(xs, ys, strict=True):
        if x.shape != y.shape or not x.numel():
            raise ValueError("Inconsistent layer states")
        maximum = float((x - y).abs().max())
        if not maximum <= limit:
            raise ValueError(f"Layer {len(errors)} error {maximum} above {limit}")
        errors.append(maximum)
    return errors


def reference(state, pcm, shape):
    from transformers import WavLMConfig, WavLMModel

    cfg = WavLMConfig(
        hidden_size=shape.width,
        intermediate_size=4 * shape.width,
        num_hidden_layers=shape.depth,
        num_attention_heads=shape.heads,
        do_stable_layer_norm=True,
        feat_extract_norm="layer",
        conv_bias=False,
        num_conv_pos_embeddings=shape.kernel,
        num_conv_pos_embedding_groups=shape.groups,
        num_buckets=shape.buckets,
        max_bucket_distance=shape.distance,
    )
    with torch.device("meta"):
        ref = WavLMModel(cfg)
    current = state.copy()
    prefix = "encoder.pos_conv_embed.conv."
    for i, suffix in enumerate(["weight_g", "weight_v"]):
        modern = prefix + "parametrizations.weight.original" + str(i)
        if modern in ref.state_dict():
            current[modern] = current.pop(prefix + suffix)
    ref.load_state_dict({k: current[k] for k in ref.state_dict()}, assign=True)
    ref.requires_grad_(False).eval()
    outputs = []

    def collect(module, inputs, output):
        outputs.append(output[0])

    handles = [ref.encoder.layers[k - 1].register_forward_hook(collect) for k in shape.taps]
    features = ref.feature_extractor(F.pad(pcm, (80, 0)) * 32).transpose(1, 2)
    ref.encoder(ref.feature_projection(features)[0])
    for handle in handles:
        handle.remove()
    return features, outputs


@torch.inference_mode()
def check():
    plan = protocol()
    spec = plan["checks"]
    torch.manual_seed(spec["seed"])
    cfg = wave.Geometry()
    signals = torch.randn(2, spec["frames"] * 320) * torch.tensor([[0.003], [0.075]])
    state = pretrained()
    projected, official = reference(state, signals, cfg)
    frontend = stem(state)
    features = frontend.features(signals)[0]
    stem_error = gaps([features], [projected], spec["stem_atol"])
    teacher = wave.GatedContext.from_ssl(state)
    full = gaps(teacher(projected), official, spec["teacher_atol"])
    context = wave.convert(teacher)
    target = context(features)
    count = sum(p.numel() for p in context.parameters() if p.requires_grad)
    context = wave.merge(context)
    batch = context(features)
    merged = gaps(batch, target, spec["student_atol"])
    cuts = features.clone()
    half = spec["frames"] // 2
    cuts[:, half:] = 0
    future = gaps([x[:, :half] for x in batch], [x[:, :half] for x in context(cuts)], 0)
    lengths = torch.tensor([half, spec["frames"]])
    padded = gaps(
        [x[:1, :half] for x in context(features, lengths)],
        context(features[:1, :half]),
        spec["student_atol"],
    )

    def stream():
        tail = None
        hidden = None
        blocks = []
        for tick in signals.split(1280, dim=1):
            frame, tail = frontend.features(tick, tail)
            outputs, hidden = context.step(frame, hidden)
            blocks.append(outputs)
        return [torch.cat(pieces, 1) for pieces in zip(*blocks, strict=True)]

    incremental = stream()
    stream_error = gaps(batch, incremental, spec["student_atol"])
    reset = gaps(incremental, stream(), 0)
    return {
        "plan": sha(SPEC),
        "proof": sha(Path(__file__).resolve().relative_to(Path.cwd())),
        "model": sha(Path(wave.__file__).resolve().relative_to(Path.cwd())),
        "source": plan["base"]["sha"],
        "precision": "cpu_fp32",
        "signals": list(signals.shape),
        "parameters": {
            "stem": sum(p.numel() for p in frontend.parameters()),
            "trainable": count,
            "causal_context": sum(p.numel() for p in context.parameters()),
        },
        "stem": stem_error,
        "teacher": full,
        "batch_stream": stream_error,
        "merge": merged,
        "padding": padded,
        "future": future,
        "reset": reset,
    }


def main(verify):
    result = check()
    if verify:
        if committed(PARITY) != result:
            raise ValueError("Acoustic parity changed")
    else:
        write_once(PARITY, result)
    print(result["parameters"], result["batch_stream"], digest(PARITY), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
