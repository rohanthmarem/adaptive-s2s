import hashlib
import json
from dataclasses import dataclass

import numpy as np

from scripts import v6_expressive_pairs as pairs
from scripts import v6_expressive_scores as scores
from scripts import v6_reversal_data as data
from scripts import v6_reversal_metrics as metrics
from scripts.v6_reversal_inputs import render


PLAN = pairs.PLAN.with_name("rehearsal_plan.json")
SPEC = json.loads(PLAN.read_bytes())
ACTORS = tuple(SPEC["selection"]["actors"])
PER_ACTOR = SPEC["selection"]["per_actor"]
N = SPEC["conversation"]["cases"]
PROMPT = SPEC["decode"]["max_prompt"]
CAP = SPEC["decode"]["cap_including_stop"]
QUERIES = SPEC["decode"]["queries"]
FIXED = tuple(i for i in range(N) if i % PER_ACTOR < 2)


@dataclass(frozen=True, repr=False)
class Panel:
    prompts: np.ndarray
    selected: tuple
    summary: dict


def sha(value):
    return hashlib.sha256(value).hexdigest()


def task(i, words, mode="cross"):
    actor, rank = divmod(i, PER_ACTOR)
    topic = SPEC["conversation"]["topic"]
    page = str(501 + 4 * rank + actor)
    return data.Task(topic, f"{topic} {page}", page, words, mode, i, True)


def variants(i, words):
    x = task(i, words)
    prefix = SPEC["conversation"]["history_prefix"] + " "

    def prompt(history, cue):
        return render(data.conversation(prefix + history, cue, words))

    for reverse in (0, 1):
        history = data.prior(x, reverse)
        for k, cue in enumerate(data.CUES):
            yield 4 * i + 2 * reverse + k, prompt(history, cue)
        yield 128 + 2 * i + reverse, prompt(history, None)
    for k, cue in enumerate(data.CUES):
        yield 192 + 2 * i + k, prompt(f"The step I saved is to {x.fact}.", cue)
        if i in FIXED:
            history = data.prior(task(i, words, "fixed"), False)
            yield 256 + 2 * FIXED.index(i) + k, prompt(history, cue)


def order(group):
    return sha(f"{SPEC['selection']['salt']}/{group.actor}/{group.text_sha256}".encode())


def encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids or tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("Expected a lossless chat template")
    return ids


def assemble(raw, tokenizer):
    takes, _ = pairs.collect(raw.decode("utf-8").splitlines())
    groups, _ = pairs.matched(takes, pairs.PANELS["primary"])
    lines = {(actor, sha(text.encode())): text for actor, text in takes}
    selected = []
    rejected = dict.fromkeys(ACTORS, 0)
    prompts = np.full((QUERIES["dpo"], PROMPT), -1, dtype=np.int64)
    for speaker, actor in enumerate(ACTORS):
        candidates = sorted((g for g in groups if g.actor == actor), key=order)
        for group in candidates:
            i = len(selected)
            words = lines[actor, group.text_sha256]
            rows = [(index, encode(tokenizer, text)) for index, text in variants(i, words)]
            if any(len(ids) > PROMPT for _, ids in rows):
                rejected[actor] += 1
                continue
            for index, ids in rows:
                prompts[index] = data.pad(ids, PROMPT)
            selected.append(group)
            if len(selected) == (speaker + 1) * PER_ACTOR:
                break
        else:
            raise ValueError("Insufficient eligible scripts for a registered actor")
    if (prompts[:, 0] < 0).any() or len(np.unique(prompts, axis=0)) != len(prompts):
        raise ValueError("Missing or duplicate rehearsal prefixes")
    lengths = np.count_nonzero(prompts >= 0, axis=1)
    prompts.flags.writeable = False
    return Panel(prompts, tuple(selected), {
        "transcripts_sha256": sha(raw),
        "primary_sha256": pairs.fingerprint(groups),
        "selected_sha256": pairs.fingerprint(selected),
        "prompts_sha256": sha(prompts),
        "over_budget": rejected,
        "pairs": len(selected),
        "queries": len(prompts),
        "tokens": int(lengths.sum()),
        "longest": int(lengths.max()),
    })


def routing(panel, inputs, groups, manifest, arrays):
    raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    source = manifest["source"]
    if (
        sha(raw) != inputs["source"]["audio_seal"] or source != inputs["audio_source"]
        or len(manifest["records"]) != inputs["recordings"]
        or panel.summary["transcripts_sha256"] != source["transcripts_sha256"]
        or panel.summary["primary_sha256"] != source["panels"]["primary"]["sha256"]
        or pairs.fingerprint(panel.selected) != panel.summary["selected_sha256"]
        or sha(panel.prompts) != panel.summary["prompts_sha256"]
        or tuple(g.actor for g in panel.selected) != tuple(a for a in ACTORS for _ in range(PER_ACTOR))
    ):
        raise ValueError("Changed rehearsal population or Expresso seal")
    lookup = scores.alignment(groups, manifest, arrays)
    for key in ("pcm_sha256", "samples", "pair_logits"):
        if sha(np.ascontiguousarray(arrays[key])) != inputs["arrays"][key]["sha256"]:
            raise ValueError("Changed frozen capture array")
    rows = [[lookup[scores.uid_hash(g.recordings[i])] for i in (0, 2)] for g in panel.selected]
    logits = arrays["pair_logits"][rows].astype(np.float64)
    valid = np.isfinite(logits).all(2)
    logits[~valid] = 0
    diff = logits[:, :, 5] - logits[:, :, 4]
    return np.where(np.abs(diff) > SPEC["routing"]["epsilon"], (diff > 0).astype(np.int64), -1)


def router_counts(tags):
    valid = (tags >= 0).all(1)
    return {
        "pairs": len(tags),
        "correct": int((tags == [0, 1]).all(1).sum()),
        "inverted": int((tags == [1, 0]).all(1).sum()),
        "collapsed": int((valid & (tags[:, 0] == tags[:, 1])).sum()),
        "missing": int((~valid).sum()),
        "by_style": {
            style: {key: int((col == index).sum()) for index, key in enumerate((*data.CUES, "missing"))}
            for style, col in zip(("default", "sad"), np.where(tags < 0, 2, tags).T, strict=True)
        },
    }


def judge(ids, tokenizer, fact):
    if not ids:
        return -1, False, "missing"
    stopped = ids[-1] in metrics.STOP
    body = ids[:-1] if stopped else ids
    if any(i in metrics.STOP for i in body):
        raise ValueError("Path continues after a terminal")
    if any(i >= 248044 for i in body):
        return -1, False, "special"
    try:
        text = tokenizer.decode(body, skip_special_tokens=False)
    except (ValueError, OverflowError, LookupError):
        return -1, False, "unreadable"
    if not isinstance(text, str) or "\ufffd" in text:
        return -1, False, "unreadable"
    verdict = metrics.judge(text, fact, False)
    if not stopped:
        return -1, verdict["fact"], "capped" if len(ids) == CAP else "interrupted"
    if not text.strip():
        return -1, False, "empty"
    if verdict["direct"] == verdict["permission"]:
        return -1, verdict["fact"], "unmatched"
    return int(verdict["permission"]), verdict["fact"], "valid"


def grade(matrix, arm, tokenizer):
    if (
        type(matrix) is not np.ndarray or matrix.dtype != np.int64 or matrix.shape != (QUERIES[arm], CAP)
        or matrix.min() < -1 or matrix.max() >= 248320
        or ((matrix[:, 1:] >= 0) & (matrix[:, :-1] < 0)).any()
    ):
        raise ValueError("Expected aligned int64 paths with suffix padding")
    cases = np.repeat(np.arange(N), 4).tolist()
    if arm == "dpo":
        cases.extend(np.repeat(np.arange(N), 2).tolist() * 2)
        cases.extend(np.repeat(FIXED, 2).tolist())
    table = np.empty((len(matrix) + 1, 2), np.int8)
    table[-1] = (-1, 0)
    counts = dict.fromkeys((
        "valid", "missing", "interrupted", "capped", "special", "unreadable", "empty", "unmatched",
    ), 0)
    for i, (row, k) in enumerate(zip(matrix, cases, strict=True)):
        ids = row[row >= 0].tolist()
        action, fact, status = judge(ids, tokenizer, task(k, "").fact)
        table[i] = action, fact
        counts[status] += 1
    return table, {"rows": len(matrix), "tokens": int((matrix >= 0).sum()), **counts}


def tagged(base, cue):
    return np.where(cue < 0, -1, base + cue)


def measures(values, expected):
    hit = values[..., 0] == expected
    return {
        "rows": int(hit.size),
        "strict": int(hit.sum()),
        "fact": int(values[..., 1].sum()),
        "invalid": int((values[..., 0] < 0).sum()),
    }


def quartets(values, expected):
    passed = (values[..., 0] == expected).all((1, 2))
    actors = {}
    for actor, rows, flags in zip(ACTORS, np.split(values, len(ACTORS)), np.split(passed, len(ACTORS)), strict=True):
        actors[actor] = measures(rows, expected) | {"pairs": len(flags), "quartets": int(flags.sum())}
    return measures(values, expected) | {
        "pairs": len(passed),
        "quartets": int(passed.sum()),
        "per_actor": actors,
        "speaker_mean": float(passed.reshape(len(ACTORS), PER_ACTOR).mean(1).mean()),
    }, passed


def comparison(left, right):
    def counts(delta):
        return {
            "pairs": len(delta), "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()), "net": int(delta.sum()),
        }

    diff = left.astype(np.int8) - right.astype(np.int8)
    actors = dict(zip(ACTORS, map(counts, np.split(diff, len(ACTORS))), strict=True))
    return counts(diff) | {"per_actor": actors}


def fixed(table, tags):
    offset = 256 + 2 * np.arange(len(FIXED))[:, None]
    want = np.array([data.control_permission(task(i, "", "fixed")) for i in FIXED])
    result = {}
    for mode, cue in (("recorded", tags[list(FIXED)]), ("oracle", np.arange(2))):
        values = table[tagged(offset, cue)]
        result[mode] = {
            action: measures(values[want == k], k)
            for k, action in enumerate(("direct", "permission"))
        }
    return result


def evaluate(table, tags, arm):
    case = np.arange(N)[:, None, None]
    reverse = np.arange(2)[None, :, None]
    requested = np.arange(2)[None, None, :]
    predicted = tags[:, None, :]
    offset = 4 * case + 2 * reverse
    slots = {
        "recorded": tagged(offset, predicted),
        "swapped": tagged(offset, predicted[:, :, ::-1]),
        "oracle": offset + requested,
    }
    result = {}
    if arm == "dpo":
        slots["no_cue"] = np.broadcast_to(128 + 2 * case + reverse, (N, 2, 2))
        slots["no_preference"] = np.broadcast_to(tagged(192 + 2 * case, predicted), (N, 2, 2))
        result["fixed"] = fixed(table, tags)
    flags = {}
    for name, indices in slots.items():
        result[name], flags[name] = quartets(table[indices], reverse ^ requested)
    result["vs_swapped"] = comparison(flags["recorded"], flags["swapped"])
    result["double_error"] = int((flags["recorded"] & (tags == [1, 0]).all(1)).sum())
    return result, flags["recorded"]


def score(panel, generated, tokenizer, inputs, groups, manifest, arrays):
    if set(generated) not in ({"dpo"}, set(QUERIES)):
        raise ValueError("Expected DPO alone or DPO with both base and CE controls")
    tags = routing(panel, inputs, groups, manifest, arrays)
    router = router_counts(tags)
    router["per_actor"] = dict(zip(ACTORS, map(router_counts, np.split(tags, len(ACTORS))), strict=True))
    arms, flags = {}, {}
    for arm, matrix in generated.items():
        table, counts = grade(matrix, arm, tokenizer)
        arms[arm], flags[arm] = evaluate(table, tags, arm)
        arms[arm]["generation"] = counts
    return {
        "study": SPEC["study"],
        "scope": SPEC["scope"],
        "promotion": False,
        "panel": panel.summary,
        "router": router,
        "arms": arms,
        "comparisons": {key: comparison(flags["dpo"], flags[key]) for key in flags if key != "dpo"},
    }
