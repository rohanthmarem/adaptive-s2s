from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import crosswave as wave
from . import crosswave_weights as weights

PLAN = Path("experiments/encoder_v6/crosswave_plan.json")
PLAN_SHA = "b6a16e0b38c16f75475304283c78ef79543a5ca768fb5d4db34bef5fcb90e090"


def reference_model(state, shape):
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    config = Wav2Vec2Config(
        hidden_size=shape.width,
        intermediate_size=4 * shape.width,
        num_hidden_layers=shape.depth,
        num_attention_heads=shape.heads,
        conv_dim=[shape.stem] * 7,
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_bias=True,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        num_conv_pos_embeddings=shape.kernel,
        num_conv_pos_embedding_groups=shape.groups,
        mask_time_prob=0.0,
        mask_feature_prob=0.0,
        layerdrop=0.0,
    )
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Wav2Vec2Model(config)
    targets = model.state_dict()
    position = dict(
        zip(weights.positional_keys(targets), weights.positional_keys(state), strict=True)
    )
    params = {}
    for key, target in targets.items():
        source = position.get(key, key)
        tensor = state.get(source)
        if (
            not isinstance(tensor, torch.Tensor)
            or target.shape != tensor.shape
            or tensor.dtype != torch.float32
            or tensor.device.type != "cpu"
        ):
            raise ValueError(f"Missing or invalid Transformers reference tensor {key}")
        params[key] = tensor.detach()
    model.load_state_dict(params, assign=True)
    return model.requires_grad_(False).eval()


@torch.no_grad()
def reference(model, pcm, taps, lengths=None):
    features = model.feature_extractor(F.pad(pcm, (80, 0)) * 32).transpose(1, 2)
    valid = None if lengths is None else torch.arange(features.size(1))[None] < lengths[:, None]
    outputs = []

    def capture(module, args, result):
        output = result[0] if isinstance(result, tuple) else result
        outputs.append(output if valid is None else output.masked_fill(~valid[:, :, None], 0))

    hooks = [model.encoder.layers[i - 1].register_forward_hook(capture) for i in taps]
    try:
        model.encoder(model.feature_projection(features)[0], attention_mask=valid)
    finally:
        for handle in hooks:
            handle.remove()
    if len(outputs) != len(taps):
        raise ValueError("Incomplete Transformers layer capture")
    return features, tuple(outputs)


def gaps(xs, ys, limit):
    if not xs or len(xs) != len(ys):
        raise ValueError("Missing XLS-R parity output")
    errors = []
    for x, y in zip(xs, ys, strict=True):
        if x.shape != y.shape or not x.numel() or x.dtype != y.dtype:
            raise ValueError("Mismatched XLS-R parity output")
        distance = float((x - y).abs().max())
        if not distance <= limit:
            raise ValueError(f"XLS-R tap {len(errors)} gap {distance} exceeds {limit}")
        errors.append(distance)
    return errors


def _prefix(taps, end, batch=None):
    return tuple(t[:batch, :end] for t in taps)


def _padding(model, x, lengths, tol):
    result = model(x, lengths)
    cut = int(lengths[0])
    if any(t[0, cut:].count_nonzero() for t in result):
        raise ValueError("Nonzero padded XLS-R features")
    return gaps(_prefix(result, cut, 1), model(x[:1, :cut]), tol)


def _stream(model, x, samples):
    pieces = []
    state = None
    for block in x.split(samples, 1):
        taps, state = model.step(block, state)
        pieces.append(taps)
    return tuple(torch.cat(group, 1) for group in zip(*pieces, strict=True))


def _signals(spec):
    generator = torch.Generator().manual_seed(spec["seed"])
    for count in (spec["frames"], spec["extended_frames"]):
        cut = count // 8 * 4
        pcm = torch.randn(2, count * 320, generator=generator) * torch.tensor([[0.003], [0.075]])
        pcm[0, cut * 320 - 173 : cut * 320] = 0
        pcm[1, -53:] = 0
        yield pcm, torch.tensor([cut, count])


def _stage(label, function, *args):
    try:
        return function(*args)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


@torch.no_grad()
def compare(state, shape, spec, adapter=None):
    stem = wave.Stem.from_ssl(state, shape)
    teacher = wave.Context.from_ssl(state, shape)
    official = reference_model(state, shape)
    del state
    student = wave.convert(teacher).eval()
    if adapter is not None:
        wave.load_adaptation(student, adapter)
        if any(not t.count_nonzero() for k, t in adapter.items() if k.endswith(".up.weight")):
            raise ValueError("Missing update to an XLS-R projection")
    reloaded = wave.convert(teacher).eval()
    wave.load_adaptation(reloaded, student.adaptation())
    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    signals = []
    checks = {}
    for pcm, lengths in _signals(spec):
        count = int(lengths[-1])
        report = checks[str(count)] = {}
        features, expected = reference(official, pcm, shape.taps)
        actual = stem.features(pcm)[0]
        report["stem"] = _stage("stem", gaps, (actual,), (features,), spec["stem_atol"])
        report["teacher"] = _stage(
            "teacher", gaps, teacher(features), expected, spec["teacher_atol"]
        )
        _, padded = reference(official, pcm, shape.taps, lengths)
        report["teacher_padded"] = _stage(
            "teacher padded", gaps, teacher(features, lengths), padded, spec["teacher_atol"]
        )
        report["teacher_single"] = _stage(
            "teacher independent", _padding, teacher, features, lengths, spec["teacher_atol"]
        )
        boundary = actual.half().float()
        unmerged = student(boundary)
        report["reloaded"] = _stage("adapter replay", gaps, reloaded(boundary), unmerged, 0)
        signals.append((pcm, lengths, boundary, unmerged))
    del official, reloaded, teacher
    model = wave.merge(student)
    speech = wave.Speech(stem, model)
    tol = spec["student_atol"]
    for pcm, lengths, boundary, unmerged in signals:
        count = int(lengths[-1])
        cut = int(lengths[0])
        report = checks[str(count)]
        result = model(boundary)
        report["merged"] = _stage("merge", gaps, result, unmerged, tol)
        report["single"] = _stage("student independent", _padding, model, boundary, lengths, tol)
        changed = pcm.clone()
        changed[:, cut * 320 :] = 0
        altered = model(stem.features(changed)[0].half().float())
        first = _prefix(result, cut)
        report["future"] = _stage("future", gaps, first, _prefix(altered, cut), 0)
        report["prefix"] = _stage("prefix", gaps, first, model(boundary[:, :cut]), tol)
        streamed = _stream(model, boundary, 4)
        report["cached"] = _stage("cached", gaps, result, streamed, tol)
        report["reset"] = _stage("reset", gaps, streamed, _stream(model, boundary, 4), 0)
        pcm_stream = _stream(speech, pcm, 1280)
        report["waveform"] = _stage(
            "waveform", gaps, pcm_stream, speech.context.select(result), tol
        )
        report["waveform_reset"] = _stage(
            "waveform reset", gaps, pcm_stream, _stream(speech, pcm, 1280), 0
        )
    return {
        "parameters": {
            "stem": sum(p.numel() for p in stem.parameters()),
            "causal_context": sum(p.numel() for p in model.parameters()),
            "trainable": trainable,
        },
        "checks": checks,
    }


def check(directory, adapter=None, adapter_sha=None):
    from transformers import __version__ as transformers_version

    weights.verify_file(PLAN, 8733, PLAN_SHA)
    plan = json.loads(PLAN.read_bytes())
    if (adapter is None) != (adapter_sha is None):
        raise ValueError("Supply both adapter file and committed SHA-256 or neither")
    updates = None
    if adapter is not None:
        path = Path(adapter)
        size = path.stat().st_size
        expected = 4 * plan["training"]["expected_parameters"]
        if not expected <= size <= expected + 2**20:
            raise ValueError("Unexpected XLS-R adapter byte count")
        weights.verify_file(path, size, adapter_sha)
        updates = torch.load(path, map_location="cpu", weights_only=True)
    shape = wave.Geometry()
    torch.manual_seed(plan["checks"]["seed"])
    result = compare(weights.read_checkpoint(directory), shape, plan["checks"], updates)
    counts = result["parameters"]
    if (
        counts["stem"] + counts["causal_context"]
        != plan["context"]["expected_merged_acoustic_parameters_before_anchors"]
        or counts["trainable"] != plan["training"]["expected_parameters"]
    ):
        raise ValueError("XLS-R parameter counts differ from registration")
    return {
        "plan": PLAN_SHA,
        "base": weights.FILES[weights.CHECKPOINT][1],
        "config": weights.FILES[weights.CONFIG][1],
        "adapter": adapter_sha,
        "torch": str(torch.__version__),
        "transformers": transformers_version,
        "precision": "cpu_float32_binary16_stem_boundary_for_student",
        **result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--adapter", type=Path)
    cli.add_argument("--adapter-sha")
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(check(args.directory, args.adapter, args.adapter_sha), allow_nan=False))
