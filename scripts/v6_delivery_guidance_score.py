from functools import lru_cache

import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_guidance as run
from scripts import v6_delivery_metrics as metrics
from scripts import v6_delivery_pool_grid as grid
from scripts import v6_delivery_pool_score as prior
from scripts import v6_delivery_probe as probe

MAIN = run.SPEC["main"]
ARMS = (MAIN, run.SPEC["wide"], *run.SPEC["others"])
ANALYSIS = run.SPEC["analyses"]
SCREEN = ("free", "free_reverse", "changed", "complete", "words_both")
SIMPLE = ("failed", "finished", "empty", "invalid", "limited", "training_reuse")


def matched(sealed, records, choices, old, grid_ids, text, panel):
    expected = len(panel) * 2
    if (
        not expected
        or len(sealed) != len(panel)
        or any(len(x) != expected for x in (choices, old, grid_ids, text))
    ):
        raise ValueError("Unaligned output schedules")
    tone_indices = []
    for idx, (row, ids) in enumerate(zip(choices, grid_ids, strict=True)):
        if (
            set(ids) != set(probe.NAMES)
            or len(set(ids.values())) != probe.K
            or set(old[idx]) != set(probe.NAMES)
        ):
            raise ValueError("Invalid historical grid")
        if idx % 2 and (grid_ids[idx - 1] != ids or old[idx - 1] != old[idx]):
            raise ValueError("One wording must have one output per tone")
        lookup = {ids[name]: j for j, name in enumerate(probe.NAMES)}
        if set(ARMS) - row.keys() or set(row.values()) - lookup.keys():
            raise ValueError("Missing encoder condition")
        tone_indices.append({arm: lookup[row[arm]] for arm in ARMS})
    outputs = []
    for i, previous in enumerate(old):
        row = sealed[i // 2]
        if (
            row["steered"][0] != row["text"]
            or len(set(row["direct"] + row["steered"])) != probe.K * 2
        ):
            raise ValueError("Incomplete generation schedule")
        result = {"plain": text[i], "text": records[row["text"]]}
        for name in (*ARMS, "requested", "swapped"):
            if name == "requested":
                j = probe.NAMES.index(panel[i // 2][i % 2]["delivery"])
            elif name == "swapped":
                j = tone_indices[i ^ 1][MAIN]
            else:
                j = tone_indices[i][name]
            result["existing." + name] = previous[probe.NAMES[j]]
            for mode in ("steered", "direct"):
                result[mode + "." + name] = records[row[mode][j]]
        outputs.append(result)
    return outputs


def verified():
    sealed, records = run.ledger("verify")
    variants, _, choices, ids, text, panel = grid.ledger("verify")
    results = matched(sealed, records, choices, variants[0], ids, text, panel)
    return results, panel


@lru_cache(maxsize=32768)
def overlap(draft, ref):
    return metrics.chrf(draft, ref), metrics.chrf(draft, ref, True)


def unpack(row, stops, decode, training, specials):
    if row == {"failure": "interrupted"}:
        return {"failed": 1}
    ids = row["tokens"]
    stop = ids[-1] in stops
    visible = ids[:-1] if stop else ids
    invalid = bool(set(visible) & specials)
    draft = "" if invalid else decode(visible).strip()
    valid = bool(stop and draft and not invalid)
    return {
        "reply": draft if valid else "",
        "finished": int(valid),
        "limited": int(not stop),
        "invalid": int(invalid),
        "empty": int(stop and not invalid and not draft),
        "training_reuse": int(valid and draft in training),
    }


def outcomes(responses, refs, language):
    if len(responses) != 2 or len(refs) != 2:
        raise ValueError("Expected a pair")
    rows = [unpack(r, *language) for r in responses]
    counts = {key: sum(row.get(key, 0) for row in rows) for key in SIMPLE}
    record = counts | dict.fromkeys(SCREEN, 0) | {"duplicate": int(refs[0] == refs[1])}
    if counts["finished"] < 2:
        return record
    a, b = [row["reply"] for row in rows]
    record.update(complete=1, changed=int(metrics.words(a) != metrics.words(b)))
    if record["duplicate"]:
        return record
    margins = []
    lexical = []
    for i, draft in enumerate((a, b)):
        pos, lex = overlap(draft, refs[i])
        neg, alt = overlap(draft, refs[1 - i])
        margins.append(pos - neg)
        lexical.append(lex - alt)
    m = ANALYSIS["margin"]
    record.update(
        free=int(min(margins) > m),
        free_reverse=int(max(margins) < -m),
        words_both=int(min(lexical) > m),
    )
    return record


def assess(effects, summary):
    effect = effects["existing." + MAIN]["free"]
    return {
        "minimum": effect["delta"] >= ANALYSIS["threshold"],
        "positive_interval": effect["interval"][0] > 0,
        "above_exchange": effects["steered.swapped"]["free"]["interval"][0] > 0,
        "no_extra_truncation": summary["steered." + MAIN]["limited"]
        <= summary["existing." + MAIN]["limited"],
        "no_failed_requests": all(r["failed"] == 0 for r in summary.values()),
    }


def check(records, panel, language, previous, original):
    groups = [x["family_id"] for x, y in panel]
    if (
        len(set(groups)) != 22
        or len(groups) != 220
        or len(records) != 440
        or any(x["family_id"] != y["family_id"] for x, y in panel)
    ):
        raise ValueError("Incomplete panel")
    if any(set(r) != set(records[0]) for r in records):
        raise ValueError("Incomplete branch")
    results = {key: [] for key in records[0]}
    for i, pair in enumerate(panel):
        refs = [x["teacher_response"] for x in pair]
        for key, values in results.items():
            values.append(
                outcomes([row[key] for row in records[2 * i : 2 * i + 2]], refs, language)
            )
    summary = {key: metrics.summarize(rows) for key, rows in results.items()}
    replay = {f"existing.{name}": previous[name] for name in ARMS} | {
        "plain": original["text"],
        "existing.requested": original["oracle"],
    }
    if any(
        row[k] != summary[name][k]
        for name, row in replay.items()
        for k in summary[name]
        if k != "complete"
    ):
        raise ValueError("Original generation outcomes changed")
    for name in ("plain", "text"):
        if any(summary[name][k] for k in ("changed", "free", "free_reverse")):
            raise ValueError("Words-only output depended on the recording")
    for mode in ("direct", "steered", "existing"):
        for a, b in zip(results[mode + "." + MAIN], results[mode + ".swapped"], strict=True):
            if (a["free"], a["free_reverse"], a["complete"]) != (
                b["free_reverse"],
                b["free"],
                b["complete"],
            ):
                raise ValueError("Invalid exchanged decisions")
    draws = metrics.bootstrap(groups, 10000, ANALYSIS["seed"])

    def compare(left, right):
        return {
            key: metrics.contrast(
                [r[key] for r in results[left]], [r[key] for r in results[right]], groups, draws
            )
            for key in SCREEN
        }

    focus = "steered." + MAIN
    effects = {key: compare(focus, key) for key in results if key != focus}
    within = {
        name: {
            base: compare("steered." + name, base + "." + name) for base in ("direct", "existing")
        }
        for name in (*ARMS, "requested")
    }
    decision = assess(effects, summary)
    return {
        "arms": summary,
        "effects": effects,
        "within": within,
        "gate": decision,
        "pass": all(decision.values()),
        "semantic_review": False,
        "promotion": False,
        "families": len(set(groups)),
    }


def score():
    records, panel = verified()
    previous = data.read("pool_test")["arms"]
    original = data.read("test")["arms"]
    result = check(records, panel, prior.language(), previous, original)
    result["code"] = data.pins(
        [
            "scripts/v6_delivery_guidance_score.py",
            "scripts/v6_delivery_metrics.py",
            "scripts/v6_delivery_pool_score.py",
            "scripts/v6_translate_metrics.py",
        ]
    )
    result["locks"] = {
        name: data.ps.committed(data.receipt(name))
        for name in ("guidance_plan", run.LOCK, "pool_grid", "pool_test", "test")
    }
    data.seal("guidance_test", result)
    for key in (
        "plain",
        "text",
        "existing." + MAIN,
        "direct." + MAIN,
        "steered." + MAIN,
        "steered.requested",
    ):
        r = result["arms"][key]
        print(key, r["free"], r["free_reverse"], r["limited"], r["training_reuse"])
    print(result["gate"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    score()
