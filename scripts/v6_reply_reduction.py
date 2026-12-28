import hashlib
import json
import math
import re
from dataclasses import dataclass

import torch
from torch.nn import functional as F

MAX_ERROR = 1e-5
STAGES = ("zero", "disabled")


def update(h, name, x):
    t = x.detach().contiguous()
    h.update(json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":")).encode())
    raw = t.reshape(-1).view(torch.uint8)
    for segment in raw.split(8 * 1024 * 1024):
        h.update(memoryview(segment.cpu().numpy()))
    return h


def hash_tensors(entries):
    h = hashlib.sha256()
    for k, t in entries:
        update(h, k, t)
    return h.hexdigest()


def model_hash(model):
    return hash_tensors(model.named_parameters())


@dataclass(frozen=True)
class Reading:
    raw: torch.Tensor
    exact: torch.Tensor
    logits: str
    losses: str
    tokens: int
    error: float


@torch.no_grad()
def trace(head, answers, pad, measure):
    if (
        answers.ndim != 2
        or answers.dtype not in (torch.long, torch.int32)
        or not len(answers)
        or len(answers) % 2
        or not answers.shape[1]
        or (answers[:, 0] == pad).any()
        or ((answers[:, :-1] == pad) & (answers[:, 1:] != pad)).any()
    ):
        raise ValueError("Expected complete paired answers with right padding")
    targets = answers[answers != pad].long()
    sizes = (answers != pad).sum(1).tolist()
    logits = hashlib.sha256()
    pieces = []
    offset = 0

    def observe(module, inputs, output):
        nonlocal offset
        if output.ndim != 2 or len(output) == 0 or offset + len(output) > len(targets):
            raise ValueError("Unexpected vocabulary rows")
        update(logits, str(offset), output)
        labels = targets[offset : offset + len(output)].to(output.device)
        pieces.append(F.cross_entropy(output.float(), labels, reduction="none").cpu())
        offset += len(output)

    handle = head.register_forward_hook(observe)
    try:
        raw = measure().detach().cpu()
    finally:
        handle.remove()
    if offset != len(targets) or raw.shape != (len(answers),) or not torch.isfinite(raw).all():
        raise ValueError("Incomplete reference scores")
    losses = torch.cat(pieces)
    signature = hash_tensors(
        [("targets", targets), ("lengths", torch.tensor(sizes)), ("loss", losses)]
    )
    exact = torch.tensor(
        [-math.fsum(part.tolist()) / len(part) for part in losses.split(sizes)], dtype=torch.float64
    )
    error = float((raw.double() - exact).abs().max())
    if not error <= MAX_ERROR:
        raise ValueError(f"Unexpected reduction error {error}")
    return Reading(raw, exact, logits.hexdigest(), signature, offset, error)


def preference(x):
    return torch.sign(x[::2] - x[1::2])


def compare(reference, other, name):
    if (
        name not in STAGES
        or reference.tokens != other.tokens
        or reference.raw.shape != other.raw.shape
    ):
        raise ValueError("Unexpected replay stage or counts")
    raw = other.raw
    gap = float((reference.raw - raw).abs().max())
    rank = int((preference(reference.raw) != preference(raw)).sum())
    check = {
        "logits_exact": reference.logits == other.logits,
        "tokens_exact": reference.losses == other.losses,
        "canonical_exact": torch.equal(reference.exact, other.exact),
        "legacy_exact": torch.equal(reference.raw, raw),
        "max_abs": gap,
        "max_reduction": max(reference.error, other.error),
        "rank_changes": rank,
        "changed": int((reference.raw != raw).sum()),
        "tokens": reference.tokens,
        "answers": len(raw),
        "logits_sha256": other.logits,
        "token_sha256": other.losses,
        "score_sha256": hash_tensors([("scores", other.exact)]),
    }
    print("replay", name, json.dumps(check, sort_keys=True), flush=True)
    if not check["logits_exact"]:
        raise ValueError(f"Frozen logits changed during {name}")
    if not check["tokens_exact"] or not check["canonical_exact"]:
        raise ValueError(f"Frozen target scores changed during {name}")
    if rank or not gap <= MAX_ERROR:
        raise ValueError(f"Unstable answer rank or reduction during {name}")
    return check


def verify(record, pairs):
    def digest(x):
        return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)

    w = record["wiring"]
    tables = w["checks"]
    if (
        set(tables) != set(STAGES)
        or not digest(w["body"])
        or record["body_after"] != w["body"]
        or not digest(w["bridge"])
        or w["exact_disable"] is not True
        or w["legacy_exact"] is not all(row["legacy_exact"] for row in tables.values())
    ):
        raise ValueError("Failed frozen weight accounting")
    first = tables["zero"]
    for row in tables.values():
        changes = row["changed"]
        if (
            type(changes) is not int
            or not 0 <= changes <= 4 * pairs
            or type(row["tokens"]) is not int
            or row["tokens"] < 4 * pairs
            or row["tokens"] != first["tokens"]
            or row["answers"] != 4 * pairs
            or row["legacy_exact"] is not (changes == 0)
            or row["rank_changes"] != 0
            or (row["max_abs"] == 0) != (changes == 0)
            or not 0 <= row["max_abs"] <= MAX_ERROR
            or not 0 <= row["max_reduction"] <= MAX_ERROR
            or any(row[k] is not True for k in ("logits_exact", "tokens_exact", "canonical_exact"))
            or any(
                not digest(row[k]) or row[k] != first[k]
                for k in ("logits_sha256", "token_sha256", "score_sha256")
            )
        ):
            raise ValueError("Failed token-level replay accounting")
