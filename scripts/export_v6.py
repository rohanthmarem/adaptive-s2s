import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from adaptive_s2s.acoustic_tokens import AcousticUnits, LocalEvents, ToneVocabulary
from adaptive_s2s.affect_runtime import AffectRuntime, load_model
from adaptive_s2s.speaker_change import SpeakerChange, fingerprint
from adaptive_s2s.streaming_affect import LayerState


class TickGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frames, keys, values, past):
        cache = tuple(LayerState(*row) for row in zip(keys.unbind(0), values.unbind(0), past.unbind(0), strict=True))
        hidden, update = self.model.encode(frames, cache)
        return hidden, *(torch.stack(tensors, 0) for tensors in zip(*update, strict=True))


class LayeredTickGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frames, past, *kv):
        n = self.model.cfg.layers
        state = tuple(LayerState(*triplet) for triplet in zip(kv[:n], kv[n:], past.unbind(0), strict=True))
        hidden, updates = self.model.encode(frames, state)
        keys, values, local = zip(*updates, strict=True)
        return hidden, torch.stack(local), *keys, *values


def compress_stem(weights):
    result = {}
    for k, v in weights.items():
        if v.ndim <= 1:
            result[k] = v
            continue
        scale = v.abs().amax(tuple(range(1, v.ndim)), keepdim=True).clamp_min(1e-6) / 127.0
        result[k] = ((v / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return result


def export(checkpoint, destination, layered=True, with_units=False, tone_threshold=None, speaker_change=None,
           local_events=None, tone_codes=None):
    if tone_threshold is not None and not 0 <= tone_threshold <= 1:
        raise ValueError("Tone threshold must be a probability")
    destination.mkdir(exist_ok=True, parents=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    units = AcousticUnits.load(checkpoint) if with_units else None
    if local_events is not None:
        if units is None:
            raise ValueError("Event scores require --with-units for alignment")
        probe = torch.load(local_events, map_location="cpu", weights_only=True)
        LocalEvents(probe, fingerprint(checkpoint), units)
    if tone_codes is not None:
        if units is None:
            raise ValueError("Tone codes require --with-units for alignment")
        tone = torch.load(tone_codes, map_location="cpu", weights_only=True)
        ToneVocabulary(tone, fingerprint(checkpoint), units)
    model = load_model(state)
    c = model.cfg
    hidden = torch.zeros(c.layers, 1, c.heads, 2, c.width // c.heads)
    past = torch.zeros(c.layers, 1, c.width, c.kernel - 1)
    frames = torch.zeros(1, 4, c.features)
    if layered:
        names = [f"{kind}_{layer}" for kind in ("keys", "values") for layer in range(c.layers)]
        graph = LayeredTickGraph(model)
        inputs = (frames, past, *(hidden[0].clone() for _ in names))
        input_names = ["frames", "past", *names]
        output_names = ["hidden", "new_past", *("new_" + name for name in names)]
        dynamic = {name: {2: "history"} for name in names}
        dynamic.update({"new_" + name: {2: "updated"} for name in names})
    else:
        graph = TickGraph(model)
        inputs = (frames, hidden.clone(), hidden.clone(), past)
        input_names = ["frames", "keys", "values", "past"]
        output_names = ["hidden", "new_keys", "new_values", "new_past"]
        dynamic = {"keys": {3: "history"}, "values": {3: "history"},
                   "new_keys": {3: "updated"}, "new_values": {3: "updated"}}
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "graph.onnx"
        torch.onnx.export(
            graph.eval(), inputs, str(fp), input_names=input_names, output_names=output_names,
            opset_version=18, dynamo=False, dynamic_axes=dynamic,
        )
        quantize_dynamic(fp, destination / "ticks.onnx", op_types_to_quantize=["MatMul", "Gemm"],
                         per_channel=True, weight_type=QuantType.QInt8)
    readout = {k: getattr(model, k).state_dict() for k in ("pool", "head", "listener")}
    readout.update(calibration=state["calibration"], config=state["config"])
    if tone_threshold is not None:
        readout["calibration"] = state["calibration"] | {"tone_threshold": tone_threshold}
    if layered:
        readout["layered_cache"] = True
    if "rank_fusion" in state:
        readout["rank_fusion"] = state["rank_fusion"]
    if speaker_change is not None:
        readout["speaker_change"] = SpeakerChange.bind(
            json.loads(speaker_change.read_text()), checkpoint, destination / "ticks.onnx", c.width,
        )
    if "stem" in state:
        readout["stem"] = compress_stem(state["stem"])
    if units is not None:
        sha = fingerprint(destination / "ticks.onnx")
        readout["acoustic_units"] = {
            "encoder_sha": sha, "lag": units.lag,
            "units": {"weight": units.weight.half(), "bias": units.bias.half()},
        }
        if tone_codes is not None:
            readout["acoustic_units"]["tone_codes"] = tone | {"weight": tone["weight"].half(), "encoder_sha": sha}
        if local_events is not None:
            readout["acoustic_units"]["local_events"] = probe | {"encoder": sha}
    torch.save(readout, destination / "readout.pt")


@torch.inference_mode()
def verify(checkpoint, destination):
    from e2v_features import datasets
    from train_causal_v4 import _load_audio_16k

    direct, compact = [AffectRuntime.load(p) for p in (checkpoint, destination)]
    rows = [r for r in datasets()[0] if r["split"] == "validation"]
    samples = [rows[i] for i in np.linspace(0, len(rows) - 1, 32, dtype=int)]
    errors, times, matches, full = [], [], [], []
    for row in samples:
        audio = _load_audio_16k(Path(row["path"]))
        n = len(audio) // 1280
        ref = direct.stream().complete(audio).predict(n)
        stream = compact.stream()
        for piece in audio[:n * 1280].reshape(-1, 1280):
            start = time.perf_counter_ns()
            stream.push(piece)
            times.append((time.perf_counter_ns() - start) / 1e6)
        current = stream.predict(n)
        a, b = (np.array(list(r["probs"].values())) for r in (ref, current))
        errors.append(np.max(np.abs(a - b)))
        matches.append(a.argmax() == b.argmax())
        full.append(float(np.abs(a - b).mean()))
    report = {
        "source": checkpoint.name, "development_n": len(samples),
        "argmax_agreement": float(np.mean(matches)), "worst_probability_error": float(max(errors)),
        "mean_probability_error": float(np.mean(full)),
        "ticks": len(times), "tick_ms_including_acoustics": dict(zip(("p50", "p95", "p99"),
                                                                    np.percentile(times, [50, 95, 99]).tolist(), strict=True)),
        "bytes": sum((destination / name).stat().st_size for name in ["ticks.onnx", "readout.pt"]),
    }
    print(json.dumps(report, indent=2))
    (destination / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layered", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--with-units", action="store_true")
    p.add_argument("--tone-threshold", type=float)
    p.add_argument("--speaker-change", type=Path)
    p.add_argument("--local-events", type=Path)
    p.add_argument("--tone-codes", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    export(args.checkpoint, args.out, args.layered, args.with_units, args.tone_threshold, args.speaker_change,
           args.local_events, args.tone_codes)
    verify(args.checkpoint, args.out)
