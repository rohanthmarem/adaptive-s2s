import hashlib
import math

import numpy as np
import torch
from torch import nn

from inkling_duplex.reversal import STOPS, Reversal, dpo, score


STAGES = ("first", "ce", "dpo")
SEED = 296341
LR = 0.001
CLIP = 1.0
WEIGHT_DECAY = 0.01
LOSS_SCALE = 128
VOCAB = 248320


def _table(value, shape, dtype):
    if (
        isinstance(value, np.ndarray)
        and not np.ma.isMaskedArray(value)
        and value.shape == shape
        and value.dtype == (np.bool_ if dtype == torch.bool else np.int64)
    ):
        return torch.from_numpy(value.copy(order="C"))
    if (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.shape == shape
        and value.dtype == dtype
    ):
        return value.clone(memory_format=torch.contiguous_format)
    raise ValueError(f"Expected a CPU table of shape {shape} and dtype {dtype}")


def validate(prompts, replies, preference):
    prompts = _table(prompts, (640, 256), torch.long)
    replies = _table(replies, (640, 2, 64), torch.long)
    preference = _table(preference, (640,), torch.bool)
    groups = preference.view(-1, 4)
    if preference.sum() != 512 or (groups != groups[:, :1]).any():
        raise ValueError("Expected 128 preference quartets and 32 control quartets")
    for ids in (prompts, replies):
        if (
            ids.min() < -1
            or ids.max() >= VOCAB
            or ((ids[..., :-1] == -1) & (ids[..., 1:] >= 0)).any()
        ):
            raise ValueError("Expected vocabulary IDs with -1 suffixes")
    if (
        (prompts[:, 0] < 0).any()
        or (replies[:, 0, 0] < 0).any()
        or (replies[preference, 1, 0] < 0).any()
        or (replies[preference, 0] == replies[preference, 1]).all(1).any()
    ):
        raise ValueError("Missing prompt, chosen reply or distinct matched rejection")
    rows = replies[replies[..., 0] >= 0]
    lengths = (rows >= 0).sum(1)
    if (
        lengths.min() < 2
        or (rows.gather(1, lengths[:, None] - 1) != STOPS[0]).any()
        or ((rows == STOPS[0]).sum(1) != 1).any()
        or ((rows >= STOPS[1]) & (rows != STOPS[0])).any()
    ):
        raise ValueError("Expected ordinary reply tokens and one final assistant EOS")
    return prompts, replies, preference


def _digest(state):
    sha = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        sha.update(key.encode("ascii") + b"\0")
        sha.update(tensor.numpy().astype("<f4", copy=False).tobytes())
    return sha.hexdigest()


def reload(lm, states, report=None):
    records = (states,) if report is None else (states, report)
    for record in records:
        if not isinstance(record, dict) or set(record) != set(STAGES):
            raise ValueError("Expected the common CE snapshot and both branches")
    layers = {}
    for name in STAGES:
        state = states[name]
        if not isinstance(state, dict) or any(
            not isinstance(p, torch.Tensor) or p.device.type != "cpu" or p.requires_grad
            for p in state.values()
        ):
            raise ValueError("Expected detached CPU weights")
        layer = Reversal.restore(lm, state).eval().requires_grad_(False)
        if not all(torch.equal(state[k], p) for k, p in layer.export().items()):
            raise ValueError("Reversal weights changed on reload")
        if report is not None and (
            not isinstance(report[name], dict) or report[name].get("state_sha256") != _digest(state)
        ):
            raise ValueError("Reversal checkpoint does not match its stage")
        layers[name] = layer
    if report is not None:
        first = report["first"]["state_sha256"]
        if (
            report["ce"].get("start_sha256") != first
            or report["dpo"].get("start_sha256") != first
            or report["dpo"].get("reference_sha256") != first
            or report["ce"].get("order_sha256") != report["dpo"].get("order_sha256")
        ):
            raise ValueError("Unmatched reversal branches")
    return layers


def _accumulate(policy, reference, prompt, replies, stops, params, warm_start):
    if reference is not None:
        with torch.no_grad():
            anchor = score(reference, prompt, replies, stops=stops)
    result = score(policy, prompt, replies, stops=stops)
    ce = result.ce
    penalty = dpo(result, anchor) if reference is not None else ce.new_zeros(())
    terms = torch.stack((ce.detach(), penalty.detach()))
    loss = (ce + penalty) * (LOSS_SCALE / 4)
    grads = torch.autograd.grad(loss, params)
    peaks = torch.stack([g.abs().amax() for g in grads])
    active = peaks[1::2] if warm_start else peaks
    objectives = terms if reference is not None else terms[:1]
    if not (
        torch.isfinite(loss.detach())
        & (objectives > 0).all()
        & torch.isfinite(peaks).all()
        & (active > 0).all()
    ):
        raise FloatingPointError("Invalid loss or inactive reversal gradient")
    for p, grad in zip(params, grads, strict=True):
        if p.grad is None:
            p.grad = grad
        else:
            p.grad.add_(grad)
    return terms


def _step(optimizer, params):
    for p in params:
        p.grad.div_(LOSS_SCALE)
    norm = nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
    if norm <= 0:
        raise FloatingPointError("Zero quartet gradient")
    optimizer.step()
    if not torch.isfinite(torch.stack([p.detach().abs().amax() for p in params])).all():
        raise FloatingPointError("Nonfinite reversal weights after AdamW")
    return float(norm)


def _epoch(lm, tables, order, stops, initial, paired):
    prompts, replies, preference = tables
    adapter = Reversal(lm, seed=SEED) if initial is None else Reversal.restore(lm, initial)
    policy = adapter.bind(lm)
    start = _digest(adapter.export())
    if initial is not None and _digest(initial) != start:
        raise ValueError("Second epoch must start from the common snapshot")
    reference = None
    if paired:
        frozen = Reversal.restore(lm, initial).eval().requires_grad_(False)
        reference = frozen.bind(lm)
    params = tuple(p for branch in adapter.branches.values() for p in (branch.a, branch.b))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY, foreach=False)
    terms, norms = [], []
    try:
        for step, group in enumerate(order.tolist()):
            optimizer.zero_grad(set_to_none=True)
            for row in range(group * 4, group * 4 + 4):
                teacher = reference if paired and preference[row] else None
                targets = replies[row] if teacher is not None else replies[row, :1]
                terms.append(
                    _accumulate(
                        policy,
                        teacher,
                        prompts[row],
                        targets,
                        stops,
                        params,
                        warm_start=initial is None and step == 0,
                    )
                )
            norms.append(_step(optimizer, params))
    finally:
        optimizer.zero_grad(set_to_none=True)
    anchor = _digest(frozen.export()) if paired else None
    if paired and anchor != start:
        raise ValueError("Frozen CE reference changed during preference training")
    state = adapter.export()
    ce, penalty = torch.stack(terms).double().sum(0).tolist()
    pairs = int(preference.sum()) if paired else 0
    return state, {
        "steps": len(norms),
        "rows": len(terms),
        "controls": int((~preference).sum()),
        "pairs": pairs,
        "chosen_tokens": int((replies[:, 0] >= 0).sum()),
        "rejected_tokens": int((replies[preference, 1] >= 0).sum()) if paired else 0,
        "loss": (ce + penalty) / len(terms),
        "ce": ce / len(terms),
        "dpo": penalty / pairs if pairs else 0.0,
        "mean_grad_norm": math.fsum(norms) / len(norms),
        "peak_grad_norm": max(norms),
        "clipped_steps": sum(v > CLIP for v in norms),
        "order_sha256": hashlib.sha256(order.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        "start_sha256": start,
        "reference_sha256": anchor,
        "state_sha256": _digest(state),
    }


def _train(lm, tables, *, stops):
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    groups = len(tables[0]) // 4
    first, second = [torch.randperm(groups, device="cpu", generator=rng) for _ in range(2)]
    states, report = {}, {}
    for name, order in zip(STAGES, (first, second, second), strict=True):
        states[name], report[name] = _epoch(
            lm, tables, order, stops, states.get("first"), paired=name == "dpo"
        )
    return states, report


def fit(
    lm, prompts, replies, preference, *, seed=SEED, lr=LR, clip=CLIP, weight_decay=WEIGHT_DECAY
):
    if (
        type(seed) is not int
        or seed != SEED
        or any(type(v) not in (int, float) for v in (lr, clip, weight_decay))
        or (lr, clip, weight_decay) != (LR, CLIP, WEIGHT_DECAY)
    ):
        raise ValueError("Unexpected P41 training settings")
    if (
        type(lm).__name__ != "Qwen3_5ForCausalLM"
        or lm.get_input_embeddings().weight.shape != (VOCAB, 1024)
        or lm.get_input_embeddings().weight.dtype != torch.float16
        or len(lm.model.layers) != 24
        or any(lm.model.layers[i].mlp.down_proj.in_features != 3584 for i in (22, 23))
        or not torch.is_grad_enabled()
    ):
        raise ValueError("Expected frozen FP16 Qwen3.5-0.8B and enabled adapter gradients")
    return _train(lm, validate(prompts, replies, preference), stops=STOPS)
