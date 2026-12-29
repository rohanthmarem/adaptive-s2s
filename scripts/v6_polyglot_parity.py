from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import polyglot as poly
from adaptive_s2s.chunk_teacher import load_adaptation
from adaptive_s2s.polyglot_mel import TICK
from scripts import v6_polyglot_gpu as trainer
from scripts import v6_polyglot_inputs as inputs
from scripts.v6_cache import digest

OUT = inputs.PLAN.with_name("polyglot_parity.json")


def native_cpu():
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    if torch.backends.mkldnn.enabled or torch.get_num_threads() != 1:
        raise RuntimeError("Expected single-thread native CPU kernels")


def gaps(expected, observed, limit):
    if not expected or len(expected) != len(observed):
        raise ValueError("Missing or additional speech taps")
    result = []
    for left, right in zip(expected, observed, strict=True):
        if (
            left.shape != right.shape
            or left.dtype != right.dtype
            or not left.numel()
            or left.ndim != 3
            or not left.is_floating_point()
        ):
            raise ValueError("Inconsistent output geometry or dtype")
        error = float((left - right).abs().amax())
        if not 0 <= error <= limit:
            raise ValueError(f"Tap {len(result) + 1} error {error} exceeds {limit}")
        result.append(error)
    return result


def spectral_reference(pcm, filters):
    audio = torch.from_numpy(pcm).double()
    data = torch.nn.functional.pad(audio, (240, 0))
    window = torch.hann_window(400, periodic=True, dtype=torch.float64)
    power = (
        torch.stft(data, 400, 160, window=window, center=False, return_complex=True).abs().square()
    )
    spectrum = (torch.from_numpy(filters.copy()).T @ power).clamp_min(1e-10).log10().T
    history = -10.0
    rows = []
    for part in spectrum.split(8):
        history = max(history, float(part.max()))
        rows.append((part.clamp_min(history - 8.0) + 4) * 0.25)
    return torch.cat(rows).float().numpy()


def signals(frontend, rule):
    rng = np.random.default_rng(rule["seed"])
    pcms = rng.normal(0, 0.05, (rule["signals"], rule["ticks"] * TICK)).astype(np.float32)
    errors = dict.fromkeys(("reference", "online", "future", "reset"), 0.0)
    examples = []
    for pcm in pcms:
        samples, _ = frontend(pcm)
        state = None
        chunks = []
        for piece in np.split(pcm, rule["ticks"]):
            value, state = frontend(piece, state)
            chunks.append(value)
        half = rule["ticks"] // 2
        suffix = pcm.copy()
        suffix[half * TICK :] = 0
        changed, _ = frontend(suffix)
        pairs = {
            "reference": (samples, spectral_reference(pcm, frontend.matrix)),
            "online": (samples, np.concatenate(chunks)),
            "future": (samples[: half * 8], changed[: half * 8]),
            "reset": (samples, frontend(pcm)[0]),
        }
        for key, (a, b) in pairs.items():
            bound = 0.0 if key in ("future", "reset") else rule["logmel_abs"]
            if a.shape != b.shape:
                raise ValueError("Unexpected mel shape")
            error = float(np.abs(a - b).max())
            if not error <= bound:
                raise ValueError(f"Frontend mismatch in {key}")
            errors[key] = max(error, errors[key])
        examples.append(samples)
    return torch.from_numpy(np.stack(examples)), errors


@torch.inference_mode()
def reference(teacher, config, x, limit):
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    g = teacher.shape
    cfg = WhisperConfig.from_dict(config)
    if teacher.causal or (
        cfg.num_mel_bins,
        cfg.d_model,
        cfg.encoder_attention_heads,
        cfg.encoder_layers,
        cfg.encoder_ffn_dim,
        cfg.max_source_positions,
    ) != (80, g.width, g.heads, g.depth, 4 * g.width, g.limit):
        raise ValueError("Unexpected pretrained Whisper architecture")
    cfg._attn_implementation = "eager"
    cfg.max_source_positions = x.size(1) // 2
    with torch.device("meta"):
        oracle = WhisperEncoder(cfg)
    state = teacher.state_dict()
    state["embed_positions.weight"] = state["embed_positions.weight"][: cfg.max_source_positions]
    oracle.load_state_dict(state, strict=True, assign=True)
    oracle.eval().requires_grad_(False)
    taps = []

    def collect(module, args, out):
        taps.append((out[0] if isinstance(out, tuple) else out).clone())

    hooks = [oracle.layers[k - 1].register_forward_hook(collect) for k in g.taps[:-1]]
    try:
        taps.append(oracle(input_features=x.transpose(1, 2)).last_hidden_state)
    finally:
        for hook in hooks:
            hook.remove()
    return gaps(taps, teacher(x), limit)


def online(model, x, blocks):
    rows = []
    state = None
    seen = 0
    for item in x.split(8 * blocks, dim=1):
        out, state = model.step(item, state)
        seen += item.shape[1] // 2
        if (
            state.frames != seen
            or len(state.cache) != model.shape.depth
            or any(k.size(2) != seen or v.size(2) != seen for k, v in state.cache)
        ):
            raise ValueError("Incorrect prefix in speech encoder cache")
        rows.append(out)
    return tuple(torch.cat(column, 1) for column in zip(*rows, strict=True))


def padded(model, x, limit):
    ticks = x.shape[1] // 8
    counts = torch.tensor([ticks if i == 0 else ticks // 2 for i in range(len(x))])
    actual = model(x, counts)
    changed = x.clone()
    changed[1:, ticks // 2 * 8 :] = 12
    gaps(actual, model(changed, counts), 0.0)
    result = [0.0] * len(actual)
    for i, n in enumerate(counts.tolist()):
        if any(row[i, n * 4 :].count_nonzero() for row in actual):
            raise ValueError("Nonzero outputs in padded suffix")
        expected = model(x[i : i + 1, : n * 8])
        values = gaps(expected, [row[i : i + 1, : n * 4] for row in actual], limit)
        result = [max(a, b) for a, b in zip(result, values, strict=True)]
    return result


def student(teacher, updates):
    model = poly.convert(teacher)
    if updates is not None:
        if any(not value.count_nonzero() for value in updates.values()):
            raise ValueError("Empty projection update")
        load_adaptation(model, updates)
    return model.eval()


@torch.inference_mode()
def compare(teacher, values, x, dtype, rule):
    if dtype not in (torch.float32, torch.float64) or len(x) < 2 or x.size(1) < 16 or x.size(1) % 8:
        raise ValueError("Expected at least two complete multi-tick reference signals")
    merge_limit = rule["atol_double"] if dtype == torch.float64 else rule["merged_float32_abs"]
    stream_limit = rule["atol_double"] if dtype == torch.float64 else rule["stream_float32_abs"]
    model = student(teacher, values).to(dtype=dtype)
    x = x.to(dtype=dtype)
    source = model(x)
    merged = poly.merge(model)
    actual = merged(x)
    report = {"merged": gaps(source, actual, merge_limit)}
    cut = x.size(1) // 16 * 8

    def head(rows):
        return [r[:, : cut // 2] for r in rows]

    other = x.clone()
    other[:, cut:] = 0
    report["future"] = gaps(head(actual), head(merged(other)), 0)
    report["prefix"] = gaps(head(actual), merged(x[:, :cut]), stream_limit)
    report["padding"] = padded(merged, x, stream_limit)
    steps = online(merged, x, 1)
    report["online"] = gaps(actual, steps, stream_limit)
    report["split"] = gaps(steps, online(merged, x, 3), stream_limit)
    report["reset"] = gaps(steps, online(merged, x, 1), 0)
    del model, merged
    clone = poly.merge(student(teacher, values).to(dtype=dtype))
    report["reload"] = gaps(actual, clone(x), 0)
    return report


def check():
    import transformers

    from scripts import run_v6_polyglot as job
    from scripts.v6_prosem import committed as sha

    plan, files = inputs.guard()
    files.update({str(p): sha(p) for p in (job.FIT, Path(__file__).relative_to(Path.cwd()))})
    values = job.parameters(job.frozen(), plan)
    settings = plan["backbone"]
    config = inputs.BASE / "config.json"
    if digest(config) != settings["files"][config.name]["sha256"]:
        raise ValueError("Changed base configuration")
    teacher = trainer.base(inputs.BASE / "model.safetensors", settings)
    frontend = inputs.frontend(inputs.BASE / inputs.MEL, settings["files"][inputs.MEL])
    rule = plan["parity"]
    torch.manual_seed(rule["seed"])
    x, front = signals(frontend, rule)
    errors = {
        "frontend": front,
        "teacher": reference(
            teacher, json.loads(config.read_bytes()), x, rule["offline_float32_abs"]
        ),
    }
    data = x.half().float()
    with torch.inference_mode():
        errors["teacher_padding"] = padded(teacher, data, rule["offline_float32_abs"])
        for name, adaptation in (("raw", None), ("adapted", values)):
            for dtype in (torch.float32, torch.float64):
                errors[f"{name}_{str(dtype).split('.')[-1]}"] = compare(
                    teacher, adaptation, data, dtype, rule
                )
    return {
        "pins": files,
        "max_errors": errors,
        "cpu_threads": torch.get_num_threads(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "signals": len(x),
        "ticks": x.size(1) // 8,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }


def main():
    from scripts.v6_nv_hold import write_once
    from scripts.v6_rav_ratings_data import committed

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    native_cpu()
    info = check()
    if args.verify:
        if info != committed(OUT):
            raise ValueError("Changed speech parity results")
    else:
        write_once(OUT, info)
    print("Verified" if args.verify else "Locked", digest(OUT), info["signals"], info["ticks"])


if __name__ == "__main__":
    main()
