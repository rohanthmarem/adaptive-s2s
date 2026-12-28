import random
from collections import Counter, defaultdict
from itertools import chain
from types import SimpleNamespace

from scripts import policy_delivery_common as prior
from scripts import policy_delivery_score as metrics
from scripts import policy_grid_common as grid
from scripts import policy_grid_score as fixed
from scripts import policy_guidance_common as study
from scripts import policy_guidance_export as export
from scripts.policy_reply_mask import fingerprint, require
from scripts.policy_reply_score import words

RULES = study.PLAN["scoring"]
PAIR_EFFECTS = metrics.PAIR_EFFECTS + (
    "eligible", "both_grounded", "unchanged_both_usable", "same_words", "invalid",
    "both_usable_without_training", "both_usable_without_input_or_reply_training",
    "signed_without_input_or_reply_training", "signed_without_grid_templates",
)
CLIP_EFFECTS = metrics.CLIP_EFFECTS + (
    "other_fact", "limited", "interrupted", "unknown_content", "unknown_fit", "grounded",
    "usable_without_training", "usable_without_input_or_reply_training",
)
CHANGES = (
    "usable", "fulfilled", "any_fact", "cause", "other_fact", "overread", "mismatch",
    "generic_substitution", "unnecessary_request", "limited", "interrupted", "training_overlap",
)


def identities(items, old, votes):
    novel, data = items["novel"], items["linkage"]
    require(
        set(votes) == set(study.PHASES)
        and all(set(votes[name]) == set(novel) for name in study.PHASES)
        and all(prior.valid_code(k, code) for k in votes for code in votes[k].values())
        and not novel.keys() & old.known.keys(),
        "Missing, duplicate, or malformed new grades",
    )
    grades = old.grades.copy()
    for ident, display in novel.items():
        key = fingerprint(display)
        grades[ident] = [
            key, votes["content"][ident], votes["affect"][ident], fingerprint(words(display[1])),
            data["overlap"][key],
        ]
    return grades


def materialize(rows, data, old, grades, historical=False):
    scores = {"wording": old.wording, "content": {}, "affect": {}}
    normalized, overlap, responses, cells = {}, {}, {}, []
    families = defaultdict(set)
    for meta, row in zip(old.panel, rows, strict=True):
        states = []
        for cell in row:
            key = grid.identity(meta["wording"], cell)
            visible = cell["key"]
            reused = key in old.grades
            if historical and key is not None:
                reused = old.report["case_support"]["responses"][key][-1]
            states.append(cell | {"key": key, "display": visible, "reused": reused})
            if key is None:
                continue
            display, content, affect, text_hash, flags = grades[key]
            require(
                display == visible and flags == data["overlap"][visible],
                "Exact grade identity or training overlap changed",
            )
            scores["content"][key], scores["affect"][key] = content, affect
            normalized[key] = () if text_hash == fingerprint(()) else text_hash
            if normalized[key]:
                families[text_hash].add(meta["family"])
            overlap[key] = flags
            responses[key] = [*grades[key], data["echo"].get(visible), reused]
        cells.append(states)
    for row in cells:
        for state in row:
            text_hash = normalized.get(state["key"])
            state["grid_template"] = bool(text_hash and len(families[text_hash]) > 1)
    return SimpleNamespace(
        cells=cells, panel=old.panel, normalized=normalized, overlap=overlap, responses=responses,
        grades=scores, data=data | {"input_overlap": old.history["input_overlap"]},
    )


def replay(old, grades):
    archive = old.report
    grid_data = old.history
    prior_grid = materialize(grid_data["cells"], grid_data, old, grades, historical=True)
    strata = fixed.labels(prior_grid)
    upper, report = fixed.ceiling(prior_grid, strata)
    cases = archive["case_support"]
    require(
        report == archive["upper_bound"] and prior_grid.responses == cases["responses"],
        "The original grid or its exhaustive bounds did not replay",
    )
    for name in grid.ARMS:
        codes = cases["choices"][name]
        pairs, clips, check = fixed.assess(prior_grid, codes)
        require(
            [r["signed"] for r in pairs] == cases["signed"][name]
            and fixed.summarize(pairs, clips, check, codes, strata, upper)
            == archive["arms"][name],
            "Different historical grid scores",
        )
    return {name: len(cases["signed"][name]) for name in grid.ARMS}


def control(name, material, old, strata):
    pairs, clips, check = fixed.assess(material, [0] * (2 * len(old.panel)))
    require(
        all(row["same_code"] and row["signed"] == row["broad_signed"] == 0 for row in pairs),
        "Wording-only output depended on assignment",
    )
    for row in pairs:
        for key in ("correct_both", "same_code", "distinct_code_same_tokens"):
            del row[key]
    for row in clips:
        del row["choice_correct"]
        if name != "text":
            for key in ("echo_exact", "echo_normalized", "echo_run"):
                del row[key]
    report = {
        "recount": check, "pairs": metrics.totals(pairs), "clips": metrics.totals(clips),
        "by_style": metrics.grouped(clips, strata.names),
        "by_task": metrics.grouped(pairs, strata.tasks),
        "by_origin": metrics.grouped(clips, [
            "prior" if r["reused"] else "novel" if r["novel"] else "missing" for r in clips
        ]),
    }
    if name != "text":
        key = "text" if name == "plain" else "uniform"
        reference = old.original["arms"][key]
        require(
            all(
                report[field][k] == v for field in ("pairs", "clips")
                for k, v in reference[field].items()
            )
            and [row["signed"] for row in pairs]
            == old.original["case_support"]["arms"][key]["signed"],
            "Historical wording-only scores did not reproduce",
        )
    return (pairs, clips), report


def exchanges(rows):
    for mode in study.MODES:
        main, swapped = (rows[f"{mode}.{k}"][0] for k in (study.MAIN, "swapped"))
        require(
            all(
                a["signed"] == -b["signed"] and a["broad_signed"] == -b["broad_signed"]
                and a["supported"] == b["reversed"] and a["reversed"] == b["supported"]
                and a["eligible"] == b["eligible"]
                for a, b in zip(main, swapped, strict=True)
            ),
            "Asymmetric within-pair exchange",
        )


def evaluate(items, old, grades):
    data = items["linkage"]
    choices = export.decisions(old)
    rows, summaries, ceilings = {}, {}, {}
    for mode in study.MODES:
        raw = old.history if mode == "existing" else data
        cells = raw["cells"] if mode == "existing" else raw["cells"][mode]
        material = materialize(cells, raw, old, grades)
        strata = fixed.labels(material)
        upper, ceilings[mode] = fixed.ceiling(material, strata)
        for selector, codes in choices.items():
            name = mode + "." + selector
            pairs, clips, check = fixed.assess(material, codes)
            rows[name] = pairs, clips
            summaries[name] = fixed.summarize(pairs, clips, check, codes, strata, upper)
    for name, source in (("text", None), ("plain", "text"), ("uniform", "uniform")):
        if source is None:
            cells = [[row[0]] for row in data["cells"]["steered"]]
            raw = data
        else:
            aliases = old.link["arms"][source]
            require(
                aliases[::2] == aliases[1::2] and len(aliases) == 2 * len(old.panel),
                "Changed wording-only aliases",
            )
            cells = [[alias] for alias in aliases[::2]]
            raw = {"overlap": old.link["overlap"], "echo": {}}
        material = materialize(cells, raw, old, grades)
        rows[name], summaries[name] = control(name, material, old, strata)
    require(
        set(rows) == set(study.ARMS)
        and all(
            summaries["text"][unit][k] == v
            for unit in ("pairs", "clips") for k, v in ceilings["steered"]["constant_code"][
                grid.LABELS[0]
            ][unit].items()
            if k in summaries["text"][unit] and "grid_template" not in k
        ),
        "Grounded text differs from the neutral short circuit",
    )
    exchanges(rows)
    return rows, summaries, ceilings, strata, choices


def provenance(row):
    return "novel" if row["novel"] else "prior" if row["reused"] else "missing"


def transitions(current, original, data, old, strata, ceilings, codes):
    effects, exposure, matches, neutral = [], [], [], []
    current_rows, old_rows = data["cells"]["steered"], old.history["cells"]
    for j, code in enumerate(codes):
        new = current_rows[j // 2][code]
        previous = old_rows[j // 2][code]
        delta = {
            k: int(current[1][j][k]) - int(original[1][j][k]) for k in CHANGES
        }
        if new["tokens"] is None or previous["tokens"] is None:
            match = "interrupted"
        elif new["tokens"] == previous["tokens"]:
            require(not any(delta.values()), "Changed clip score on identical tokens")
            match = "same_tokens"
        elif new["key"] and new["key"] == previous["key"]:
            match = "same_display_different_tokens"
        else:
            match = "changed"
        effects.append(delta)
        matches.append(match)
        neutral.append("neutral" if code == 0 else "other")
        exposure.append(f"{provenance(original[1][j])}_to_{provenance(current[1][j])}")
    result = {
        "clips": {
            name: metrics.grouped(effects, categories)
            for name, categories in (
                ("origin", exposure), ("identity", matches), ("neutral", neutral),
                ("style", strata.names), ("task", [k for k in strata.tasks for _ in range(2)]),
            )
        }
    }
    changes, origins, identical, accuracy, availability, codes_zero = [], [], [], [], [], []
    for i, (a, b) in enumerate(zip(current[0], original[0], strict=True)):
        group = slice(2 * i, 2 * i + 2)
        change = {
            f"{k}_clips": sum(clip[k] for clip in effects[group]) for k in CHANGES
        }
        for field in (*RULES["outcomes"], "supported", "reversed", "both_grounded"):
            d = int(a[field]) - int(b[field])
            change[field] = d
            change[f"{field}_higher"] = d > 0
            change[f"{field}_lower"] = d < 0
        if all(x == "same_tokens" for x in matches[group]):
            require(not any(change.values()), "Changed pair score on identical tokens")
        changes.append(change)
        origins.append("+".join(sorted(exposure[group])))
        identical.append(str(matches[group].count("same_tokens")))
        codes_zero.append(str(codes[group].count(0)))
        accuracy.append(str(sum(x["choice_correct"] for x in current[1][group])))
        availability.append("_to_".join(
            str(ceilings[mode]["per_pair"][i]["signed"]) for mode in ("existing", "steered")
        ))
    result["pairs"] = {
        name: metrics.grouped(changes, categories)
        for name, categories in (
            ("origin", origins), ("identical_tokens", identical), ("correct_codes", accuracy),
            ("neutral_codes", codes_zero), ("support_possible", availability),
            ("family", strata.families), ("task", strata.tasks), ("style_pair", strata.pairs),
            ("input", strata.inputs),
        )
    }
    return result


def comparison_pairs():
    pairs = [(study.FOCUS, other) for other in study.ARMS if other != study.FOCUS]
    pairs.extend(
        (f"steered.{name}", f"{mode}.{name}")
        for name in study.SELECTORS[1:] for mode in ("existing", "direct")
    )
    pairs.extend([("text", "plain"), ("direct." + study.MAIN, study.CONTROL)])
    return pairs


def contrasts(rows, families, draws):
    names = sorted(set(families))
    groups = [names.index(name) for name in families]
    by_clip = [index for index in groups for _ in range(2)]
    rng = random.Random(RULES["seed"])
    samples = [rng.choices(range(len(names)), k=len(names)) for _ in range(draws)]
    deltas = {}
    for left, right in comparison_pairs():
        a, b = rows[left], rows[right]
        deltas[f"{left}_vs_{right}"] = {
            "pairs": metrics.contrast(a[0], b[0], PAIR_EFFECTS, groups, samples),
            "clips": metrics.contrast(a[1], b[1], CLIP_EFFECTS, by_clip, samples),
        }
    influence = {}
    for family in names:
        keep = [i for i, name in enumerate(families) if name != family]
        influence[family] = {
            "n": len(keep),
            **{
                field: sum(
                    int(rows[study.FOCUS][0][i][field]) - int(rows[study.CONTROL][0][i][field])
                    for i in keep
                ) / len(keep)
                for field in RULES["outcomes"]
            },
        }
    return deltas, influence


def inventory(items, old, receipt, grades):
    data, novel = items["linkage"], items["novel"]
    previous_displays = {value[0] for value in old.grades.values()}
    selections = defaultdict(set)
    for arm, rows in export.selected(data, old).items():
        for i, row in enumerate(rows):
            key = grid.identity(old.panel[i // 2]["wording"], row)
            if key:
                selections[key].add(arm)
    observed, counts = {}, {}
    physical = {name: {} for name in ("direct", "steered", "text")}
    for mode in study.NEW:
        modes = Counter(prior=0, novel=0, missing=0)
        missing = []
        for i, row in enumerate(data["cells"][mode]):
            for index, state in enumerate(row):
                key = grid.identity(old.panel[i]["wording"], state)
                role = "text" if mode == "steered" and index == 0 else mode
                physical[role][state["request"]] = state["interrupted"]
                modes["cells"] += 1
                for flag in ("interrupted", "limited", "special", "marker"):
                    modes[flag] += state[flag]
                if key:
                    observed[key] = grades[key]
                    modes["novel" if key in novel else "prior"] += 1
                else:
                    modes["missing"] += 1
                if key is None or state["limited"] or state["special"] or state["marker"]:
                    missing.append([i, index])
        require(
            modes["cells"] == modes["prior"] + modes["novel"] + modes["missing"],
            "Incomplete exposure accounting",
        )
        counts[mode] = {**modes, "unusable_generation_cells": missing}
    unique = set(chain.from_iterable(physical.values()))
    displays = Counter(row[0] for row in observed.values())
    require(
        len(unique) == sum(map(len, physical.values())) == receipt["inputs"]["physical"]
        and sum(sum(group.values()) for group in physical.values()) == receipt["failures"]
        and observed.keys() - old.grades.keys() == set(novel),
        "Physical aliases, failures or new grades missing",
    )
    return {
        "grid": counts,
        "prior_reservations": old.original["reservations"],
        "prior_interrupted_cells": old.report["coverage"]["interrupted_cells"],
        "physical": len(unique), "failed_physical": receipt["failures"],
        "by_generation_mode": {
            name: {"physical": len(row), "interrupted": sum(row.values())}
            for name, row in physical.items()
        },
        "timing_p50_p95": receipt["timing_p50_p95"],
        "unique_ids": len(observed), "novel_ids": len(novel),
        "prior_ids": len(observed) - len(novel),
        "novel_ids_selected": sum(bool(selections.get(k)) for k in novel),
        "novel_ids_selected_primary": sum(study.FOCUS in selections.get(k, ()) for k in novel),
        "selected_arms_per_novel_id": dict(Counter(
            str(len(selections.get(k, ()))) for k in novel
        )),
        "distinct_displays": len(displays),
        "multiple_ids_per_display": sum(n > 1 for n in displays.values()),
        "novel_same_display_as_old": sum(grades[k][0] in previous_displays for k in novel),
        "training": old.report["coverage"]["training"],
        "input_overlap": [sum(row[k] for row in old.history["input_overlap"]) for k in range(3)],
        "response_overlap": [sum(row[4][k] for row in observed.values()) for k in range(3)],
        "user_echo": [
            sum(data["echo"][row[0]][k] for row in observed.values()) for k in range(3)
        ],
    }


def score(items, old, receipt, test, votes, draws=RULES["draws"], expected=study.PLAN["panel"]):
    export.validate_projection(items, old, receipt, test)
    grades = identities(items, old, votes)
    parity = replay(old, grades)
    rows, summaries, ceilings, strata, choices = evaluate(items, old, grades)
    data = items["linkage"]
    coverage = inventory(items, old, receipt, grades)
    panel = {
        "families": len(set(strata.families)), "pairs": len(old.panel),
        "recordings": len(strata.styles), "codes": len(grid.LABELS),
        "scheduled": sum(counts["cells"] for counts in coverage["grid"].values()),
        "per_grid": len(old.panel) * len(grid.LABELS),
        "occurrences": sum(len(row[1]) for row in rows.values()),
        "assignments_per_grid": len(old.panel) * len(grid.LABELS)**2,
    }
    require(
        panel == expected and all(
            report["assignments"] == panel["assignments_per_grid"] for report in ceilings.values()
        ) and all(r["cells"] == panel["per_grid"] for r in coverage["grid"].values()),
        "Panel coverage or exhaustive counts changed",
    )
    effects, influence = contrasts(rows, strata.families, draws)
    return {
        "panel": panel, "coverage": coverage, "prior_parity": parity,
        "code_order": list(grid.LABELS), "arms": summaries, "upper_bounds": ceilings,
        "contrasts": effects, "primary_omit_family": influence, "draws": draws,
        "seed": RULES["seed"], "promotion": False,
        "primary_changes": transitions(
            rows[study.FOCUS], rows[study.CONTROL], data, old, strata, ceilings,
            choices[study.MAIN],
        ),
        "case_support": {
            "new_cells": data["cells"], "choices": choices,
            "identity_fields": old.report["case_support"]["response_fields"][:6],
            "novel_responses": {
                k: [*grades[k], data["echo"][grades[k][0]]] for k in items["novel"]
            },
            "signed": {arm: [p["signed"] for p in r[0]] for arm, r in rows.items()},
            "both_usable": {arm: [p["both_usable"] for p in r[0]] for arm, r in rows.items()},
        },
    }
