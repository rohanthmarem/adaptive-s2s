from itertools import product

import numpy as np
import torch

from inkling_duplex.tone_branch import BOUND, RESERVED, VOCAB, WIDTH, WINDOW, Sites, TrainBatch
from scripts.v6_translate_metrics import chrf

LEFT, RIGHT = np.triu_indices(4, 1)
FIELDS = {
    "hidden": (np.float16, (WIDTH,)),
    "embeddings": (np.float16, (4, WIDTH)),
    "logp": (np.float64, (4,)),
    "valid": (np.bool_, (4,)),
    "ids": (np.int64, (4,)),
    "step": (np.int64, ()),
}


def _array(name, x, dtype, shape):
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype != np.dtype(dtype)
        or x.shape != shape
        or (np.issubdtype(dtype, np.floating) and not np.isfinite(x).all())
    ):
        raise ValueError(f"Expected finite unmasked {name} with shape {shape} and dtype {dtype}")


def _ordinary(ordinary, stops):
    if (
        not isinstance(ordinary, torch.Tensor)
        or ordinary.dtype != torch.bool
        or ordinary.layout != torch.strided
        or ordinary.ndim != 1
        or not 4 <= len(ordinary) <= VOCAB
        or not isinstance(stops, list)
        or len(stops) != 2
        or any(type(i) is not int or not 0 <= i < len(ordinary) for i in stops)
        or stops[0] == stops[1]
    ):
        raise ValueError("Expected a vocabulary mask and two distinct in-range stops")
    mask = ordinary.cpu().numpy()
    if mask[stops].any() or mask[RESERVED:].any():
        raise ValueError("Reserved and stop IDs must be excluded from ordinary choices")
    return mask


def _sites(data, shape, extra, ordinary, cap):
    if not isinstance(data, dict) or data.keys() != FIELDS.keys() | extra:
        raise ValueError("Unexpected cache fields")
    for name, (dtype, tail) in FIELDS.items():
        _array(name, data[name], dtype, (*shape, *tail))

    ids, step, valid, lp = (data[k] for k in ("ids", "step", "valid", "logp"))
    active = step >= 0
    size = valid.sum(axis=-1)
    if (
        (step < -1).any() or (step >= min(WINDOW, cap)).any()
        or not np.array_equal(valid, np.arange(4) < size[..., None])
        or (size[active] < 2).any() or (size[~active] != 1).any()
    ):
        raise ValueError("Expected a live pivot with packed choices or one virtual winner")
    real = active[..., None] & valid
    if (
        (ids[~real] != -1).any() or (lp[~real] != 0).any()
        or data["hidden"][~active].any() or data["embeddings"][~real].any()
    ):
        raise ValueError("Invalid and virtual slots require exact sentinel padding")
    tokens = ids[real]
    if (
        (tokens < 0).any() or (tokens >= len(ordinary)).any() or not ordinary[tokens].all()
        or ((ids[..., LEFT] == ids[..., RIGHT]) & real[..., RIGHT]).any()
    ):
        raise ValueError("Candidate IDs must be distinct ordinary vocabulary entries")
    tied = lp[..., 1:] == lp[..., :-1]
    if (
        (lp > 0).any()
        or (lp[..., 0][active] < -np.log(len(ordinary)) - 1e-12).any()
        or ((lp[..., :1] - lp > BOUND + 1e-12) & real).any()
        or ((np.exp(lp) * real).sum(axis=-1) > 1 + 1e-12).any()
        or ((np.diff(lp, axis=-1) > 0) & real[..., 1:]).any()
        or ((np.diff(ids, axis=-1) <= 0) & tied & real[..., 1:]).any()
    ):
        raise ValueError("Invalid probability mass, window or candidate ranking")
    return active


def _content(ids, stops, vocab):
    pad = ids == -1
    stop = (ids == stops[0]) | (ids == stops[1])
    terminal = pad | stop
    if (
        (ids < -1).any() or (ids >= vocab).any() or pad[..., 0].any()
        or not np.array_equal(pad[..., 1:], terminal[..., :-1])
    ):
        raise ValueError("Expected a stop followed by padding or a full unpadded continuation")
    return (~terminal).sum(axis=-1), stop.any(axis=-1)


def _teacher(teacher, targets, stops, ordinary):
    n, _, cap = targets.shape
    shape = (n, 4, 4)
    active = _sites(teacher, shape, {"anchor", "lengths", "slot"}, ordinary, cap)
    _array("anchor", teacher["anchor"], np.float32, shape)
    _array("lengths", teacher["lengths"], np.int64, (n, 4))
    _array("slot", teacher["slot"], np.int64, shape)
    lengths, _ = _content(targets, stops, len(ordinary))
    if (
        not (lengths > 0).all() or not (targets == stops[0]).any(axis=-1).all()
        or (targets[:, LEFT] == targets[:, RIGHT]).all(axis=-1).any()
        or not np.array_equal(teacher["lengths"], lengths + 1)
        or (teacher["anchor"] > 0).any()
    ):
        raise ValueError("Expected distinct canonical targets and stop-inclusive mean logp")
    step = teacher["step"]
    if (step > lengths[:, None]).any():
        raise ValueError("Teacher pivot past the final stop")
    gold = targets[np.arange(n)[:, None, None], np.arange(4), step.clip(min=0)]
    matches = teacher["ids"] == gold[..., None]
    expected = np.where(matches.any(axis=-1), matches.argmax(axis=-1), -1)
    if not np.array_equal(teacher["slot"], expected):
        raise ValueError("Teacher slot disagrees with the target at the pivot")
    return active, lengths


def _paths(paths, n, cap, stops, ordinary):
    active = _sites(paths, (n, 4), {"generated"}, ordinary, cap)
    valid, ids, step = paths["valid"], paths["generated"], paths["step"]
    _array("generated", ids, np.int64, (n, 4, 4, cap))
    if (ids[~valid] != -1).any():
        raise ValueError("Invalid paths must contain only padding")
    lengths = np.zeros(valid.shape, dtype=np.int64)
    stopped = np.zeros_like(valid)
    lengths[valid], stopped[valid] = _content(ids[valid], stops, len(ordinary))
    before = np.arange(cap) < step[..., None, None]
    q, c, a = np.nonzero(active[..., None] & valid)
    if (
        ((ids != ids[:, :, :1]) & before & valid[..., None]).any()
        or (lengths[q, c, a] <= step[q, c]).any()
        or not np.array_equal(ids[q, c, a, step[q, c]], paths["ids"][q, c, a])
    ):
        raise ValueError("Paths must share the greedy prefix and emit their assigned action")
    return active, lengths, stopped


def _text(ids, length, decode):
    text = decode(ids[:length].tolist()) if length else ""
    if not isinstance(text, str):
        raise ValueError("Decoder must return text")
    return text.strip()


def _outcomes(targets, target_lengths, paths, lengths, decode):
    valid = paths["valid"]
    scores = np.zeros((*valid.shape, 4), dtype=np.float64)
    blank = np.zeros_like(valid)
    for q, rows in enumerate(targets):
        refs = [_text(row, target_lengths[q, j], decode) for j, row in enumerate(rows)]
        for code, action in zip(*np.nonzero(valid[q]), strict=True):
            key = q, code, action
            reply = _text(paths["generated"][key], lengths[key], decode)
            blank[key] = not reply
            if reply:
                scores[key] = [100 * chrf(reply, ref) for ref in refs]
    return scores, blank


def _rate(count, denominator):
    return count / denominator if denominator else None


def _routes(data, active):
    eligible = int(active.sum())
    result = {
        "rows": active.size,
        "eligible": eligible,
        "eligible_rate": eligible / active.size,
        "eligible_by_code": active.reshape(len(active), 4, -1).sum(axis=(0, 2)).tolist(),
        "eligible_by_step": np.bincount(data["step"][active], minlength=WINDOW).tolist(),
        "alternatives": int(data["valid"][..., 1:].sum()),
    }
    if "slot" in data:
        slot = data["slot"]
        winner, alternative = int((slot == 0).sum()), int((slot > 0).sum())
        result.update(
            winner_gold=winner,
            alternative_gold=alternative,
            outside_gold=eligible - winner - alternative,
            eligible_gold_rate=_rate(winner + alternative, eligible),
        )
    return result


def _quality(mask, blank, stopped):
    count = int(mask.sum())
    result = {"paths": count}
    for name, flag in (("blank", blank), ("capped", ~stopped), ("blank_or_capped", blank | ~stopped)):
        result[name] = int((flag & mask).sum())
        result[name + "_rate"] = _rate(result[name], count)
    return result


def _opportunity(valid, active, scores):
    panels = {
        "overall": np.ones((len(valid), 6), dtype=bool),
        "eligible_queries": np.broadcast_to(active.any(axis=1)[:, None], (len(valid), 6)),
        "eligible_pairs": active[:, LEFT] | active[:, RIGHT],
        "both_eligible_pairs": active[:, LEFT] & active[:, RIGHT],
    }
    result = {"assignments": 0}
    for name, panel in panels.items():
        result[name] = {
            "queries": int(panel.any(axis=1).sum()), "pairs": int(panel.sum()),
            "anchor_wins": 0, "oracle_wins": 0, "improved_queries": 0,
        }
    for q, mask in enumerate(valid):
        actions = np.array(list(product(*(np.flatnonzero(row) for row in mask))))
        result["assignments"] += len(actions)
        values = scores[q, np.arange(4), actions]
        preferred = values.diagonal(axis1=1, axis2=2)[..., None] - values > 1e-6
        both = preferred[:, LEFT, RIGHT] & preferred[:, RIGHT, LEFT]
        for name, panel in panels.items():
            wins = (both & panel[q]).sum(axis=1)
            anchor, best = int(wins[0]), int(wins.max())
            result[name]["anchor_wins"] += anchor
            result[name]["oracle_wins"] += best
            result[name]["improved_queries"] += int(best > anchor)
    for name in panels:
        item = result[name]
        item["gain_pairs"] = item["oracle_wins"] - item["anchor_wins"]
        item["anchor_free"] = _rate(item["anchor_wins"], item["pairs"])
        item["oracle"] = _rate(item["oracle_wins"], item["pairs"])
        item["oracle_gain"] = _rate(item["gain_pairs"], item["pairs"])
    return result


def _tensor(array):
    return torch.from_numpy(array.copy())


def _features(data):
    return Sites(*(_tensor(data[name]) for name in Sites._fields))


def build(teacher, paths, targets, decode, stops, ordinary):
    if not callable(decode) or not isinstance(targets, np.ndarray) or targets.ndim != 3:
        raise ValueError("Expected a decoder and canonical training targets")
    n, _, cap = targets.shape
    if not 1 <= n <= 271 or cap < 2:
        raise ValueError("Expected 1..271 training queries and space for content plus stop")
    _array("targets", targets, np.int64, (n, 4, cap))
    mask = _ordinary(ordinary, stops)
    teacher_active, target_lengths = _teacher(teacher, targets, stops, mask)
    active, lengths, stopped = _paths(paths, n, cap, stops, mask)
    scores, blank = _outcomes(targets, target_lengths, paths, lengths, decode)
    valid = paths["valid"]
    stats = {
        "queries": n,
        "cap": cap,
        "teacher": _routes(teacher, teacher_active),
        "rollout": _routes(paths, active),
        "quality": {
            "overall": _quality(valid, blank, stopped),
            "eligible": _quality(valid & active[..., None], blank, stopped),
            "anchor": _quality(valid & (np.arange(4) == 0), blank, stopped),
            "alternatives": _quality(valid & (np.arange(4) > 0), blank, stopped),
        },
        "opportunity": _opportunity(valid, active, scores),
    }
    batch = TrainBatch(
        _features(teacher), _tensor(teacher["anchor"]), _tensor(teacher["lengths"]),
        _tensor(teacher["slot"]), _features(paths), torch.from_numpy(scores),
    )
    return batch, stats
