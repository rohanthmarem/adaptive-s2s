import random
from collections import Counter, defaultdict
from itertools import product
from types import SimpleNamespace

from scripts import policy_delivery_common as prior
from scripts import policy_delivery_score as metrics
from scripts import policy_grid_common as grid
from scripts import policy_grid_export as export
from scripts.policy_reply_mask import fingerprint, require
from scripts.policy_reply_score import words

CODES = range(len(grid.LABELS))
BOUNDS = tuple(grid.PLAN["scoring"]["bounds"])
PAIR_EFFECTS = metrics.PAIR_EFFECTS + (
    "correct_both", "same_code", "both_usable_without_training",
    "signed_without_input_or_reply_training", "signed_without_grid_templates",
)
CLIP_EFFECTS = metrics.CLIP_EFFECTS + (
    "choice_correct", "other_fact", "limited", "usable_without_training",
    "usable_without_input_or_reply_training",
)
PAIR_STRATA = (
    "signed", "supported", "reversed", "eligible", "same_code", "same_words", "usable_clips",
    "correct_both", "both_usable", "any_fact", "overread", "signed_without_training",
    "signed_without_input_or_reply_training", "signed_without_grid_templates",
)
CLIP_STRATA = (
    "choice_correct", "usable", "fulfilled", "grounded", "any_fact", "cause", "other_fact",
    "overread", "mismatch", "unnecessary_request", "generic_substitution", "training_overlap",
    "unknown_fit", "unknown_content", "limited", "interrupted", "cleanup_request",
    "cleanup_success", "asks_repeat_or_cleanup", "vague_request", "usable_without_training",
)


def materialize(items, old, link, votes):
    data, novel = items["linkage"], items["novel"]
    cases = old["case_support"]
    previous = export.previous(link)
    original = {key: fields for key, *fields in cases["responses"]}
    require(
        set(votes) == set(grid.PHASES)
        and all(set(votes[name]) == set(novel) for name in grid.PHASES)
        and all(prior.valid_code(k, code) for k in votes for code in votes[k].values()),
        "Missing or malformed novel grades",
    )
    panel = link["pairs"]
    grades = {"wording": cases["wording"], "content": {}, "affect": {}}
    normalized, overlap, responses, cells = {}, {}, {}, []
    families = defaultdict(set)
    for meta, row in zip(panel, data["cells"], strict=True):
        result = []
        for cell in row:
            visible = cell["key"]
            key = grid.identity(meta["wording"], cell)
            state = cell | {"key": key, "display": visible, "reused": key in previous}
            result.append(state)
            if key is None:
                continue
            if state["reused"]:
                content, affect, word_hash, flags = original[visible]
                require(flags == data["overlap"][visible], "Reused reply training flags changed")
            else:
                content, affect = (votes[phase][key] for phase in grid.PHASES)
                word_hash = fingerprint(words(novel[key][1]))
                flags = data["overlap"][visible]
            grades["content"][key], grades["affect"][key] = content, affect
            normalized[key] = () if word_hash == fingerprint(()) else word_hash
            overlap[key] = flags
            if normalized[key]:
                families[word_hash].add(meta["family"])
            responses[key] = [
                visible, content, affect, word_hash, flags, data["echo"][visible], state["reused"],
            ]
        cells.append(result)
    for row in cells:
        for state in row:
            key = state["key"]
            tokens = normalized.get(key)
            state["grid_template"] = bool(tokens and len(families[tokens]) > 1)
    return SimpleNamespace(
        panel=panel, cells=cells, grades=grades, normalized=normalized,
        overlap=overlap, responses=responses, data=data,
    )


def clip(reply, selected, prompt_flags, echo):
    state = reply.status
    return reply.counts() | {
        "choice_correct": selected == reply.own,
        "reused": state["reused"],
        "novel": reply.key is not None and not state["reused"],
        "grid_template": state["grid_template"],
        "input_overlap": any(prompt_flags),
        "usable_without_training": reply.usable and not any(reply.overlap),
        "usable_without_input_or_reply_training": (
            reply.usable and not any(reply.overlap) and not any(prompt_flags)
        ),
        "echo_exact": echo[0],
        "echo_normalized": echo[1],
        "echo_run": echo[2],
        "overread_or_unsupported": reply.fits[reply.own] == "O" or reply.content[2] in "CFB",
    }


def matched(a, b, left, right, same_code):
    pair = metrics.pair(a, b)
    seen = a.key is not None and b.key is not None
    same_tokens = a.status["tokens"] is not None and a.status["tokens"] == b.status["tokens"]
    no_reply_overlap = not (left["training_overlap"] or right["training_overlap"])
    no_training = no_reply_overlap and not left["input_overlap"]
    no_template = no_training and not (left["grid_template"] or right["grid_template"])
    require(
        not same_code or (a.status == b.status and pair["signed"] == pair["broad_signed"] == 0),
        "Impossible assignment effect from identical inputs",
    )
    return pair | {
        "same_text": seen and a.status["display"] == b.status["display"],
        "same_tokens": same_tokens,
        "same_code": same_code,
        "distinct_code_same_tokens": not same_code and same_tokens,
        "correct_both": left["choice_correct"] and right["choice_correct"],
        "usable_clips": int(a.usable) + int(b.usable),
        "any_fact": left["any_fact"] or right["any_fact"],
        "overread": left["overread"] or right["overread"],
        "both_usable_without_training": no_reply_overlap and pair["both_usable"],
        "both_usable_without_input_or_reply_training": no_training and pair["both_usable"],
        "signed_without_input_or_reply_training": pair["signed"] if no_training else 0,
        "signed_without_grid_templates": pair["signed"] if no_template else 0,
    }


def assess(material, choices):
    output = [material.cells[j // 2][code] for j, code in enumerate(choices)]
    answers = list(metrics.replies(
        material.panel, output, material.normalized, material.overlap, material.grades
    ))
    singles = [
        clip(
            reply, choices[j], material.data["input_overlap"][j // 2],
            material.data["echo"].get(reply.status["display"], [False] * 3),
        )
        for j, reply in enumerate(answers)
    ]
    pairs = [
        matched(
            answers[j], answers[j + 1], singles[j], singles[j + 1], choices[j] == choices[j + 1]
        )
        for j in range(0, len(answers), 2)
    ]
    check = metrics.recount(
        material.panel, output, material.grades, material.normalized, singles, pairs
    )
    require(
        check["n"] == len(pairs) == len(material.panel)
        and check["usable"] == sum(p["usable_clips"] for p in pairs)
        and all(
            check[k] == sum(p[k] for p in pairs) for k in ("signed", "supported", "reversed")
        ),
        "Independent semantic counts differ",
    )
    return pairs, singles, check


def group(rows, names, fields):
    return metrics.grouped([{k: r[k] for k in fields} for r in rows], names)


def labels(material):
    panel = material.panel
    wordings = [material.grades["wording"][m["wording"]] for m in panel]
    styles = [k for m in panel for k in m["style"]]
    return SimpleNamespace(
        families=[x["family"] for x in panel],
        styles=styles,
        names=[grid.LABELS[k] for k in styles],
        pairs=["+".join(grid.LABELS[k] for k in sorted(p["style"])) for p in panel],
        tasks=[code[0] for code in wordings],
        missing=[code[1] for code in wordings],
        inputs=["overlap" if any(flags) else "clean" for flags in material.data["input_overlap"]],
    )


def ceiling(material, strata):
    n = len(material.panel)
    upper = [dict.fromkeys((*BOUNDS, "eligible_assignments"), 0) for _ in range(n)]
    support = [[] for _ in range(n)]
    alternatives = [[] for _ in range(2 * n)]
    grounded_words = [set() for _ in range(n)]
    constants, checks = {}, {}
    for a, b in product(CODES, repeat=2):
        pairs, clips, check = assess(material, [a, b] * n)
        checks[f"{a},{b}"] = check
        if a == b:
            for j, response in enumerate(clips):
                alternatives[j].append(response)
                if response["grounded"]:
                    key = material.cells[j // 2][a]["key"]
                    grounded_words[j // 2].add(material.normalized[key])
            constants[grid.LABELS[a]] = {
                "pairs": metrics.totals(pairs), "clips": metrics.totals(clips),
                "by_style": group(clips, strata.names, CLIP_STRATA),
            }
        for i, pair in enumerate(pairs):
            support[i].append(pair["signed"])
            upper[i]["eligible_assignments"] += pair["eligible"]
            for key in BOUNDS:
                if key.startswith("same_code_") and a != b:
                    continue
                field = key.removeprefix("same_code_")
                upper[i][key] = max(upper[i][key], int(pair[field]))
    width = len(CODES)
    reasons = []
    for row, bounds, distinct in zip(support, upper, grounded_words, strict=True):
        require(
            len(row) == width**2
            and all(row[a * width + b] == -row[b * width + a] for a, b in product(CODES, repeat=2))
            and bounds["signed"] == max(row)
            and bounds["same_code_both_usable"] <= bounds["both_usable"]
            and bounds["same_code_usable_clips"] <= bounds["usable_clips"]
            and bounds["both_usable"] == int(bounds["usable_clips"] == 2)
            and bounds["signed_without_grid_templates"]
            <= bounds["signed_without_input_or_reply_training"]
            <= bounds["signed_without_training"] <= bounds["signed"] <= bounds["both_usable"],
            "Inconsistent exhaustive semantic bounds",
        )
        if not distinct:
            reason = "no_grounded_output"
        elif len(distinct) == 1:
            reason = "only_one_grounded_wording"
        elif not bounds["eligible_assignments"]:
            reason = "unknown_foils"
        elif not bounds["signed"]:
            reason = "no_selective_support"
        else:
            reason = "support_possible"
        reasons.append(reason)
        bounds["supporting_assignments"] = row.count(1)
        bounds["usable_only_with_different_codes"] = (
            bounds["both_usable"] - bounds["same_code_both_usable"]
        )
    singles = [{
        "any_grounded": any(c["grounded"] for c in row),
        "any_usable": any(c["usable"] for c in row),
        "any_usable_attuned": any(c["usable"] and c["attuned"] for c in row),
        "any_unsupported": any(c["any_fact"] for c in row),
        "all_unsupported": all(c["any_fact"] for c in row),
    } for row in alternatives]
    require(
        all(
            bounds["usable_clips"] == sum(s["any_usable"] for s in singles[2 * i : 2 * i + 2])
            for i, bounds in enumerate(upper)
        ) and reasons.count("support_possible") == sum(r["signed"] for r in upper),
        "Single-code and exhaustive pair bounds disagree",
    )
    return upper, {
        "maxima": metrics.totals(upper),
        "by_style": metrics.grouped(singles, strata.names),
        "diagnosis": {k: reasons.count(k) for k in grid.PLAN["scoring"]["ceiling_diagnosis"]},
        "per_pair_diagnosis": reasons,
        "by_task": metrics.grouped(upper, strata.tasks),
        "by_style_pair": metrics.grouped(upper, strata.pairs),
        "by_input_overlap": metrics.grouped(upper, strata.inputs),
        "by_family": metrics.grouped(upper, strata.families),
        "constant_code": constants, "recount": checks, "assignments": n * width**2,
        "signed_order": "row_major_first_then_second_code",
        "signed_matrix": support, "per_pair": upper,
    }


def summarize(pairs, clips, check, choices, strata, upper):
    for pair, bound in zip(pairs, upper, strict=True):
        require(
            all(pair[k] <= bound[k] for k in BOUNDS if not k.startswith("same_code_"))
            and (
                not pair["same_code"] or all(
                    pair[k] <= bound["same_code_" + k] for k in ("both_usable", "usable_clips")
                )
            ),
            "Arm exceeds achievable bound",
        )
        pair.update(
            support_possible=bound["signed"],
            missed_support=bool(bound["signed"] and not pair["supported"]),
            missed_despite_correct=bool(
                bound["signed"] and pair["correct_both"] and not pair["supported"]
            ),
            missed_both_usable=bool(bound["both_usable"] and not pair["both_usable"]),
        )
    confusion = [[0] * len(CODES) for _ in CODES]
    for expected, chosen in zip(strata.styles, choices, strict=True):
        confusion[expected][chosen] += 1
    return {
        "recount": check, "pairs": metrics.totals(pairs), "clips": metrics.totals(clips),
        "requested_by_selected": confusion,
        "by_family": group(pairs, strata.families, PAIR_STRATA),
        "by_style_pair": group(pairs, strata.pairs, PAIR_STRATA),
        "by_input_overlap": group(pairs, strata.inputs, PAIR_STRATA),
        "by_task": group(pairs, strata.tasks, PAIR_STRATA),
        "by_missing": group(pairs, strata.missing, PAIR_STRATA),
        "by_style": metrics.grouped(clips, strata.names),
        "by_clip_task": group(clips, [k for k in strata.tasks for _ in range(2)], CLIP_STRATA),
        "by_origin": group(clips, [
            "prior" if c["reused"] else "novel" if c["novel"] else "missing" for c in clips
        ], CLIP_STRATA),
        "by_both_correct": group(
            pairs, ["correct" if p["correct_both"] else "wrong" for p in pairs], PAIR_STRATA
        ),
        "by_correct": group(
            clips, ["correct" if c["choice_correct"] else "wrong" for c in clips], CLIP_STRATA
        ),
    }


def movements(primary, control, chosen, reference):
    categories, changes = [], []
    for i, (a, b) in enumerate(zip(primary[0], control[0], strict=True)):
        members = slice(2 * i, 2 * i + 2)
        left, right = primary[1][members], control[1][members]

        def shift(field):
            return sum(r[field] for r in left) - sum(r[field] for r in right)

        correct = shift("choice_correct")
        if chosen[members] == reference[members]:
            category = "same_codes"
            require(
                not correct and a["signed"] == b["signed"] and not shift("usable")
                and not shift("any_fact") and not shift("overread"),
                "Changed outcomes on identical requests",
            )
        elif correct == 0:
            category = "different_codes_same_correct_count"
        else:
            category = "more_correct" if correct > 0 else "fewer_correct"
        categories.append(category)
        changes.append({
            "correct_change": correct,
            "signed_change": a["signed"] - b["signed"],
            "signed_higher": a["signed"] > b["signed"],
            "signed_lower": a["signed"] < b["signed"],
            "both_usable_change": int(a["both_usable"]) - int(b["both_usable"]),
            "usable_change": shift("usable"),
            "unsupported_change": shift("any_fact"),
            "overread_change": shift("overread"),
        })
    return metrics.grouped(changes, categories)


def contrasts(rows, families, choices, draws):
    names = sorted(set(families))
    family_index = [names.index(name) for name in families]
    clip_index = [k for k in family_index for _ in range(2)]
    rng = random.Random(grid.PLAN["scoring"]["seed"])
    samples = [rng.choices(range(len(names)), k=len(names)) for _ in range(draws)]
    primary = rows[grid.WIDE]
    results = {}
    for other in grid.ARMS[1:]:
        control = rows[other]
        results[f"{grid.WIDE}_vs_{other}"] = {
            "by_requested_accuracy_change": movements(
                primary, control, choices[grid.WIDE], choices[other]
            ),
            "pairs": metrics.contrast(primary[0], control[0], PAIR_EFFECTS, family_index, samples),
            "clips": metrics.contrast(primary[1], control[1], CLIP_EFFECTS, clip_index, samples),
        }
    influence = {}
    for name in names:
        changes = [
            a["signed"] - b["signed"]
            for a, b, family in zip(primary[0], rows[grid.HARD][0], families, strict=True)
            if family != name
        ]
        influence[name] = {"n": len(changes), "delta": sum(changes) / len(changes)}
    return results, influence


def prior_parity(material, old, link, choices, summary):
    result = {}
    for arm, previous in ((grid.HARD, "hard_wide"), ("oracle", "oracle")):
        differing = [
            j for j, k in enumerate(choices[arm])
            if export.status(material.data["cells"][j // 2][k]) != link["arms"][previous][j]
        ]
        require(arm != grid.HARD or not differing, "Original reference mismatch")
        if not differing:
            require(
                all(
                    summary[arm][unit][k] == v
                    for unit in ("pairs", "clips")
                    for k, v in old["arms"][previous][unit].items()
                ),
                "Identical reference sequence produced different grades",
            )
        result[arm] = {"matching": len(choices[arm]) - len(differing), "divergent": differing}
    return result


def inventory(material, old, receipt):
    cells = [state for row in material.cells for state in row]
    unique = material.responses
    original = {row[0] for row in old["case_support"]["responses"]}
    display = Counter(value[0] for value in unique.values())
    return {
        "grid": len(cells),
        "physical": receipt["physical"],
        "earliest_sources_sha256": receipt["sources"], "ledger_sha256": receipt["digest"],
        "inherited": receipt["counts"], "new": receipt["new"],
        "prior_failures_in_grid": receipt["previous_failures"],
        "failed_physical": receipt["failures"], "prior_reservations": old["reservations"],
        "interrupted_cells": [
            [i, k] for i, row in enumerate(material.cells)
            for k, state in enumerate(row) if state["interrupted"]
        ],
        "empty_or_interrupted": sum(c["key"] is None for c in cells),
        "limited": sum(c["limited"] for c in cells),
        "special": sum(c["special"] for c in cells),
        "marker": sum(c["marker"] for c in cells),
        "reused_cells": sum(c["reused"] for c in cells),
        "novel_cells": sum(c["key"] is not None and not c["reused"] for c in cells),
        "unique_ids": len(unique),
        "reused_ids": sum(r[-1] for r in unique.values()),
        "novel_ids": sum(not r[-1] for r in unique.values()),
        "distinct_displays": len(display),
        "multiple_ids_per_display": sum(count > 1 for count in display.values()),
        "new_tokens_matching_old_visible": sum(
            not r[-1] and r[0] in original for r in unique.values()
        ),
        "training": {"prompts": material.data["inputs"], "responses": old["training"]},
        "input_overlap": [
            sum(row[k] for row in material.data["input_overlap"]) for k in range(3)
        ],
        "response_overlap": [sum(r[4][k] for r in unique.values()) for k in range(3)],
        "user_echo": [sum(r[5][k] for r in unique.values()) for k in range(3)],
    }


def score(items, old, link, receipt, votes, draws=grid.PLAN["scoring"]["draws"]):
    export.validate_projection(items, old, link, receipt)
    material = materialize(items, old, link, votes)
    strata = labels(material)
    upper, ceiling_result = ceiling(material, strata)
    choices = {
        arm: [selected[arm] for selected in material.data["choices"]]
        for arm in grid.ARMS[:-1]
    }
    choices["oracle"] = strata.styles
    rows, summary = {}, {}
    for arm, codes in choices.items():
        pairs, clips, check = assess(material, codes)
        rows[arm] = pairs, clips
        summary[arm] = summarize(pairs, clips, check, codes, strata, upper)
    coverage = inventory(material, old, receipt)
    n = len(material.panel)
    dimensions = {
        "families": len(set(strata.families)), "pairs": n, "recordings": n * 2,
        "codes": len(CODES), "cells": coverage["grid"],
        "occurrences": sum(len(codes) for codes in choices.values()),
        "choices_per_pair": len(CODES)**2, "assignments": ceiling_result["assignments"],
    }
    require(
        dimensions == grid.PLAN["panel"]
        and coverage["novel_ids"] == len(items["novel"])
        and coverage["reused_cells"] + coverage["novel_cells"] + coverage["empty_or_interrupted"]
        == coverage["grid"],
        "Incomplete panel or exposure accounting",
    )
    parity = prior_parity(material, old, link, choices, summary)
    effects, influence = contrasts(rows, strata.families, choices, draws)
    return {
        "panel": dimensions, "coverage": coverage, "prior_parity": parity,
        "code_order": list(grid.LABELS), "arms": summary, "upper_bound": ceiling_result,
        "contrasts": effects, "primary_omit_family": influence, "draws": draws,
        "seed": grid.PLAN["scoring"]["seed"],
        "case_support": {
            "pairs": material.panel, "wording": material.grades["wording"],
            "input_overlap": material.data["input_overlap"], "cells": material.data["cells"],
            "choices": choices,
            "response_fields": [
                "visible_sha256", "content", "affect", "words_sha256", "training_flags",
                "echo_flags", "prior",
            ],
            "responses": material.responses,
            "signed": {arm: [p["signed"] for p in data[0]] for arm, data in rows.items()},
        },
    }
