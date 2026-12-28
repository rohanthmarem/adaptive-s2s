from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_metrics as measures
from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_pool_grid as grid
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_score as primary
from scripts import v6_delivery_source as src

MAIN = pool.SPEC["primary"]
ARM = MAIN["arm"]
CONTROL = MAIN["control"]
PITCH = "pitch_level_clock.original"
SWAP = pool.SPEC["focus"] + ".reassigned"
MARGIN = data.PLAN["decoding"]["margin"]
METRICS = measures.BINARY + ("identified_both", "identified_reverse")


def unpack(entries, schedule, selected):
    if not selected or not selected[0]:
        raise ValueError("No assigned speech prompts")
    result = []
    for row, ids, targets in zip(entries, schedule, selected, strict=True):
        if (
            set(row) != set(ids)
            or len(set(ids.values())) != len(ids)
            or targets.keys() != selected[0].keys()
        ):
            raise ValueError("Duplicated or incomplete assignment")
        look = {ids[name]: record for name, record in row.items()}
        if any(k not in look for k in targets.values()):
            raise ValueError("Unknown prompt assignment")
        result.append({name: look[key] for name, key in targets.items()})
    return result


def family_mean(rows, groups, key):
    if not rows:
        raise ValueError("Expected grouped responses")
    totals = Counter()
    counts = Counter(groups)
    for r, g in zip(rows, groups, strict=True):
        totals[g] += r[key]
    return sum(totals[g] / n for g, n in counts.items()) / len(counts)


def decision(comparisons, summary):
    main = comparisons[CONTROL]["both"]
    checks = {
        "gain": main["delta"] >= MAIN["min_gain"],
        "interval": main["interval"][0] > MAIN["interval_low"],
        "reassigned": comparisons[SWAP]["both"]["interval"][0] > 0,
        "pitch": comparisons[PITCH]["both"]["interval"][0] > 0,
        "reversals": summary[ARM]["joint_reverse"] <= summary[CONTROL]["joint_reverse"],
    }
    return {
        "outcomes": checks,
        "passed": all(checks.values()),
        "free_rechecked": comparisons[CONTROL]["free"],
        "production": False,
        "fresh_test": False,
        "human": False,
    }


def grade(outputs, panel, baseline, context):
    if len(outputs) != len(panel) * 2 or len(outputs) != len(baseline) or not panel:
        raise ValueError("Expected two recorded prompts per pair")
    results = {key: [] for key in outputs[0]}
    tones = {key: defaultdict(Counter) for key in results}
    for i, pair in enumerate(panel):
        refs = [x["teacher_response"] for x in pair]
        ordered = sorted(refs, key=str.encode)
        prompts = outputs[2 * i : 2 * i + 2]
        if any(set(row) != set(results) for row in prompts) or len(pair) != 2:
            raise ValueError("Missing decision")
        for key, records in results.items():
            responses = [r[key] for r in prompts]
            records.append(
                measures.grade(responses, refs, baseline[2 * i : 2 * i + 2], *context, MARGIN)
            )
            for response, member in zip(responses, pair, strict=True):
                k = ordered.index(member["teacher_response"])
                decision = measures.score_row(response, k, ordered, *context, MARGIN)
                tones[key][member["delivery"]].update(
                    rows=1,
                    preferred=decision.get("hits", 0),
                    tied=decision.get("ties", 0),
                    finished=decision.get("finished", 0),
                    free=int(decision.get("free_margin", 0) > MARGIN),
                )
    return results, tones


def language():
    from transformers import AutoTokenizer

    metadata = data.read("language")
    banned = set(metadata["inputs"]["train"]["over_limit"])
    groups = src.pairs(src.read_index(), src.DATA["totals"])
    targets = {
        m["teacher_response"].strip()
        for p in groups["train"]
        for m in p
        if m["utterance_id"] not in banned
    }
    tok = AutoTokenizer.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    @lru_cache(maxsize=8192)
    def decode(ids):
        if any(x >= len(tok) for x in ids):
            raise ValueError("Unknown decoder symbol")
        return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return metadata["stops"], lambda ids: decode(tuple(ids)), targets, set(tok.all_special_ids)


def compare(records, groups):
    draws = measures.bootstrap(groups, MAIN["bootstrap"], MAIN["seed"])

    def contrast(a, b):
        return {
            k: measures.contrast(
                [r[k] for r in records[a]], [r[k] for r in records[b]], groups, draws
            )
            for k in METRICS
        }

    effects = {name: contrast(ARM, name) for name in records if name != ARM}
    sources = {}
    for name in pool.SOURCES:
        sources[name] = {
            other: contrast(name + ".pooled", name + "." + other)
            for other in ("original", "label_head", "reassigned")
        }
    return effects, sources


def score():
    old = data.read("test")
    locks = {
        name: data.ps.committed(data.receipt(name))
        for name in ["pool_grid", "test", "pool_plan", "pool_posteriors"]
    }
    files = data.pins(primary.CHECKS + ["scripts/v6_delivery_pool_score.py"])
    variants, audit, choices, ids, baseline, panel = grid.ledger("verify")
    context = language()
    groups = [first["family_id"] for first, second in panel]
    if old["families"] != len(set(groups)) or len(panel) != MAIN["denominator"]:
        raise ValueError("Changed test groups or denominator")

    def evaluate(view, index):
        matched = unpack(view, ids, choices)
        text = []
        for j, b in enumerate(baseline):
            x, y = panel[j // 2]
            if x["teacher_response"] == y["teacher_response"] and "scores" in b:
                b = b | {"scores": [b["scores"][index]] * 2}
            text.append(b)
        return grade(matched, panel, text, context)

    records, by_tone = evaluate(variants[0], 0)
    if (records, by_tone) != evaluate(variants[1], 1):
        raise ValueError("Rank or text effects depend on duplicate order")
    summaries = {k: measures.summarize(r) for k, r in records.items()}
    if summaries[CONTROL] != old["arms"]["hard_wide"]:
        raise ValueError("Failed to reproduce fixed hard delivery results")
    if any(
        row["duplicate"] and (row["both"] or row["reversed"] or row["joint"] or row["free"])
        for arm in records.values()
        for row in arm
    ):
        raise ValueError("Duplicated reply evidence")
    targets = np.array([probe.NAMES.index(m["delivery"]) for pair in panel for m in pair])
    recognition = {}
    for name, post in pool.posteriors().items():
        reconstruction = measures.recognition(targets, post)
        if (
            name.endswith(".original")
            and reconstruction != old["recognition"][name.removesuffix(".original")]
        ):
            raise ValueError("Original recognition changed")
        recognition[name] = reconstruction
        prediction = post.argmax(1).reshape(-1, 2)
        for row, actual, expected in zip(
            records[name], prediction, targets.reshape(-1, 2), strict=True
        ):
            row["identified_both"] = int(np.array_equal(actual, expected))
            row["identified_reverse"] = int(np.array_equal(actual, expected[::-1]))
    effects, within = compare(records, groups)
    family = {
        arm: {k: family_mean(rows, groups, k) for k in METRICS} for arm, rows in records.items()
    }
    result = {
        "code": files,
        "locks": locks,
        "arms": summaries,
        "recognition": recognition,
        "by_tone": by_tone,
        "family_balanced": family,
        "families": len(set(groups)),
        "effects": effects,
        "within_source": within,
        "control_replay": True,
        "audit": audit | {"slot_invariant": True},
        "gate": decision(effects, summaries),
    }
    data.seal("pool_test", result)
    for k, v in summaries.items():
        print(k, recognition[k]["hits"], v["both"], v["free"], v["joint_reverse"])
    print(result["gate"], effects[CONTROL]["both"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    score()
