import math
from contextlib import ExitStack
from time import perf_counter

from scripts import reasoning_reply_sets_data as original
from scripts.reasoning_gain_store import check, digest
from scripts.reasoning_transfer_data import VOCAB, WORDS


SLOTS = ("baseline", "direct_0", "contrast_0", "direct_1", "contrast_1")
STOPS = original.STOPS
ARMS = ("baseline", "direct", "contrast")
REPLAY = (6, 0)
EFFECT = 8


def targets(base, expressive, neutral, *, mx):
    def logp(raw):
        shifted = raw - mx.max(raw)
        return shifted - mx.log(mx.sum(mx.exp(shifted)))

    return base + mx.clip(logp(expressive) - logp(neutral), -2.0, 2.0)


def _pick(mx, logits):
    valid = mx.all(mx.isfinite(logits[0]))
    for row in logits[1:]:
        valid = valid & mx.all(mx.isfinite(row))
    if len(logits) == 3:
        values = targets(*logits, mx=mx)
        valid = valid & mx.all(mx.isfinite(values))
    else:
        values = logits[-1]
    token = mx.argmax(values, axis=-1)
    mx.eval(valid, token)
    check(valid.item(), "Nonfinite branch logits")
    return int(token.item())


def _branches(view, slot):
    base = view["base"]
    if slot == 0:
        return [base]
    check(1 <= slot <= 4, "Unknown teacher slot")
    neutral, expressive = view["pairs"][(slot - 1) // 2]
    return [base, expressive] if slot % 2 else [base, expressive, neutral]


def _generate(model, branches, cap, guard):
    mx = model.mx
    ids = []
    first = None
    start = perf_counter()
    with ExitStack() as stack:
        leases = [stack.enter_context(model.model.lease(None)) for _ in branches]
        for step in range(cap):
            guard()
            active = len(branches) if step < EFFECT else 1
            logits = []
            for i in range(active):
                prefix = branches[i] if not step else ids[-1:]
                raw = leases[i].advance(mx.array([prefix], dtype=mx.int32))
                check(raw.shape == (1, VOCAB) and raw.dtype == mx.float16, "Native full vocabulary")
                logits.append(raw.astype(mx.float32))
            token = _pick(mx, logits)
            check(0 <= token < VOCAB, "Invalid token")
            ids.append(token)
            if first is None:
                first = perf_counter() - start
            if token in STOPS:
                break
    elapsed = perf_counter() - start
    check(first is not None and 0 < first <= elapsed and math.isfinite(elapsed), "Missing token timing")
    return {
        "ids": ids, "reason": "stop" if ids[-1] in STOPS else "length",
        "first_s": first, "elapsed_s": elapsed,
    }


def decode(model, view, slot, cap, guard):
    from scripts.reasoning_gain_score import valid_answer

    def text(tokens):
        return model.vocab.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    row = _generate(model, _branches(view, slot), cap, guard)
    result = valid_answer(row, cap, text)
    visible = text(result["tokens"]) if result["tokens"] else ""
    check(isinstance(visible, str) and (result["malformed"] or visible.strip() == result["text"]), "Decoded body drift")
    return row | {
        "slot": SLOTS[slot], "text": visible, "valid": result["valid"],
        "capped": result["capped"], "malformed": result["malformed"],
    }


def exact(old, new):
    fields = ("ids", "reason", "text", "valid", "malformed", "capped")
    check(all(old[k] == new[k] for k in fields), "Teacher replay drift")


def verify(group, scene, views, native, cap):
    check(
        group["scene"] == scene and group["native"] == native and group["prompt_hash"] == digest(views)
        and len(group["views"]) == len(views) and type(group["mlx_peak_bytes"]) is int
        and group["mlx_peak_bytes"] > 0, "Changed generation inputs",
    )
    for view in group["views"]:
        check(len(view["replies"]) == len(SLOTS), "Missing condition")
        for slot, row in zip(SLOTS, view["replies"], strict=True):
            ids = row["ids"]
            check(
                row["slot"] == slot and type(row["text"]) is str and type(ids) is list and 0 < len(ids) <= cap
                and all(type(x) is int and 0 <= x < VOCAB for x in ids)
                and not any(x in STOPS for x in ids[:-1])
                and row["reason"] == ("stop" if ids[-1] in STOPS else "length")
                and (ids[-1] in STOPS or len(ids) == cap)
                and row["capped"] is (ids[-1] not in STOPS)
                and type(row["valid"]) is bool and type(row["malformed"]) is bool
                and (not row["valid"] or (not row["capped"] and not row["malformed"]
                     and any(c.isalnum() for c in row["text"])))
                and math.isfinite(row["elapsed_s"]) and 0 < row["first_s"] <= row["elapsed_s"],
                "Teacher slot drift",
            )


def _views(panel, commands):
    if not commands:
        return [panel["free"]]
    check(len(panel["commands"]) == len(WORDS), "Command direction coverage")
    return panel["commands"]


def compare(original_group, group):
    for key in ("scene", "native", "prompt_hash"):
        check(group[key] == original_group[key], "Changed replay stimulus")
    for before, current in zip(original_group["views"], group["views"], strict=True):
        for a, b in zip(before["replies"], current["replies"], strict=True):
            check(a["slot"] == b["slot"], "Changed replay condition")
            exact(a, b)


def generate(panels, indices, native, guard, commands, prior=None):
    from scripts.reasoning_gain_apple import apple

    cap = 8 if commands else 40
    results = []
    with apple(guard) as model:
        check(model.identity == native, "Frozen teacher changed")
        for scene in indices:
            if guard.left() < 20:
                break
            views = _views(panels[scene], commands)
            groups = []
            for view in views:
                order = list(range(len(SLOTS)))
                if prior is not None:
                    order.reverse()
                replies = {j: decode(model, view, j, cap, guard) for j in order}
                if prior is not None and not commands:
                    baseline = original.decode(model, view["base"], None, guard)
                    exact(replies[0], baseline)
                groups.append({"replies": [replies[j] for j in range(len(SLOTS))]})
            row = {
                "scene": scene, "native": native, "prompt_hash": digest(views), "views": groups,
                "mlx_peak_bytes": int(model.mx.get_peak_memory()),
            }
            verify(row, scene, views, native, cap)
            if prior is not None:
                compare(prior[scene], row)
            results.append(row)
    return results


def evidence(rows, panels, native, commands, prior=None):
    from scripts.reasoning_gain_score import timings

    indices = REPLAY if prior is not None else range(7)
    by_arm = {key: [] for key in ARMS}
    for group, i in zip(rows, indices, strict=True):
        verify(group, i, _views(panels[i], commands), native, 8 if commands else 40)
        if prior is not None:
            compare(prior[i], group)
        for view in group["views"]:
            for row in view["replies"]:
                by_arm[row["slot"].split("_")[0]].append(row)
    return {
        "slots": sum(map(len, by_arm.values())), "native": native, "exact_repeat": prior is not None,
        "native_baseline_checks": len(rows) if prior is not None and not commands else 0,
        "mlx_peak_bytes": max(g["mlx_peak_bytes"] for g in rows),
        "model_only": {
            arm: {k: timings([r[k] for r in replies]) for k in ("first_s", "elapsed_s")}
            for arm, replies in by_arm.items()
        },
    }
