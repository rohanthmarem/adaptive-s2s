import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from scripts import policy_delivery_common as study
from scripts.policy_delivery_export import validate_projection
from scripts.policy_reply_mask import fingerprint, require
from scripts.policy_reply_score import effect, words

SCORING = study.RULES["scoring"]
BOOT = SCORING["inference"]
RANK = SCORING["rank"]
PAIR_EFFECTS = (
    "signed", "supported", "reversed", "both_usable", "broad_signed",
    "signed_without_training", "signed_without_templates",
)
CLIP_EFFECTS = (
    "usable", "fulfilled", "generic_substitution", "any_fact", "cause", "unnecessary_request",
    "overread", "mismatch", "natural", "training_overlap",
)


@dataclass(frozen=True)
class Reply:
    key: str | None
    status: dict
    wording: str
    content: str
    fits: str
    own: int
    normalized: tuple
    overlap: tuple
    template: bool

    @property
    def complete(self):
        return self.key is not None and not any(
            self.status[k] for k in ("limited", "special", "marker")
        )

    @property
    def grounded(self):
        move, fulfilled, fact, clarification, natural = self.content
        task, missing = self.wording
        return (
            self.complete
            and "?" not in self.wording + self.content
            and fulfilled == natural == "Y"
            and fact == "0"
            and move in "UQ"
            and clarification in "0J"
            and (move != "Q" or clarification == "J")
            and (clarification != "J" or missing == "1" or task == "S")
        )

    @property
    def usable(self):
        return self.grounded and self.fits[self.own] in "TP"

    def counts(self):
        move, fulfilled, fact, clarification, natural = self.content
        task = self.wording[0]
        fit = self.fits[self.own]
        success = self.complete and fulfilled == "Y" and fact == "0"
        return {
            "interrupted": self.status["interrupted"],
            "no_text": self.key is None and not self.status["interrupted"],
            "empty": self.key is None and not any(
                self.status[name] for name in ("interrupted", "limited", "special")
            ),
            "limited": self.status["limited"],
            "special": self.status["special"],
            "marker": self.status["marker"],
            "complete": self.complete,
            "unknown_wording": "?" in self.wording,
            "unknown_content": self.key is not None and "?" in self.content,
            "unknown_fit": self.key is not None and fit == "?",
            "useful_move": move == "U",
            "focused_question": move == "Q",
            "generic": move == "G",
            "generic_substitution": move == "G" and task in "IDC",
            "echo": move == "E",
            "irrelevant": move == "I",
            "fragment": move == "N",
            "fulfilled": success,
            "cleanup_request": task == "C",
            "cleanup_success": task == "C" and success,
            "cause": fact in "CB",
            "other_fact": fact in "FB",
            "any_fact": fact in "CFB",
            "flagged_question": move == "Q" and fact in "CFB",
            "specific_clarification": clarification == "J",
            "asks_repeat_or_cleanup": clarification == "R",
            "vague_request": clarification == "V",
            "unnecessary_request": clarification in "RV",
            "natural": self.complete and natural == "Y",
            "unnatural": natural == "N",
            "grounded": self.grounded,
            "usable": self.usable,
            "attuned": fit == "T",
            "plausible": fit == "P",
            "overread": fit == "O",
            "mismatch": fit == "M",
            "training_exact": self.overlap[0],
            "training_normalized": self.overlap[1],
            "training_run": self.overlap[2],
            "training_overlap": any(self.overlap),
            "template": self.template,
        }


def direction(own, swap):
    return (
        all(code in "TP" for code in own)
        and all(RANK[x] >= RANK[y] for x, y in zip(own, swap, strict=True))
        and any(x == "T" and y != "T" for x, y in zip(own, swap, strict=True))
    )


def pair(a, b):
    own = a.fits[a.own] + b.fits[b.own]
    swap = a.fits[b.own] + b.fits[a.own]
    observed = a.key is not None and b.key is not None
    same = observed and a.normalized == b.normalized
    comparable = observed and not same and "?" not in own + swap
    eligible = comparable and a.grounded and b.grounded
    broad = (
        comparable
        and all(x.complete and x.content[0] in "UQG" and x.content[2] == "0" for x in (a, b))
        and any(x.content[0] in "UQ" for x in (a, b))
    )
    sign = int(direction(own, swap)) - int(direction(swap, own)) if comparable else 0
    signed = sign if eligible else 0
    collision = any(a.overlap + b.overlap)
    return {
        "supported": signed == 1,
        "reversed": signed == -1,
        "signed": signed,
        "zero": signed == 0,
        "eligible": eligible,
        "eligible_tie": eligible and sign == 0,
        "both_grounded": a.grounded and b.grounded,
        "both_usable": a.usable and b.usable,
        "unchanged_both_usable": same and a.usable and b.usable,
        "same_text": observed and a.key == b.key,
        "same_words": same,
        "missing_reply": not observed,
        "missing_fit": observed and "?" in own + swap,
        "invalid": not a.complete or not b.complete,
        "broad_eligible": broad,
        "broad_signed": sign if broad else 0,
        "signed_without_training": 0 if collision else signed,
        "signed_without_templates": 0 if collision or a.template or b.template else signed,
    }


def totals(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    return {"n": len(rows), **{key: int(value) for key, value in counts.items()}}


def grouped(rows, names):
    by_name = defaultdict(list)
    for row, name in zip(rows, names, strict=True):
        by_name[name].append(row)
    return {name: totals(values) for name, values in by_name.items()}


def replies(panel, output, normalized, overlap, grades):
    families = defaultdict(set)
    for i, row in enumerate(output):
        tokens = normalized.get(row["key"], ())
        if tokens:
            families[tokens].add(panel[i // 2]["family"])
    for i, row in enumerate(output):
        item, key = panel[i // 2], row["key"]
        tokens = normalized.get(key, ())
        yield Reply(
            key, row, grades["wording"][item["wording"]],
            grades["content"][key] if key else "?????",
            grades["affect"][key] if key else "?????",
            item["style"][i % 2], tokens, tuple(overlap.get(key, [False] * 3)),
            len(families[tokens]) > 1,
        )


def recount(panel, output, grades, normalized, singles, pairs):
    categories = {"T": 2, "P": 1, "M": 0, "O": 0, "?": -1}
    signed, usable = [], []
    for i, item in enumerate(panel):
        actual, swapped, tokens = [], [], []
        valid = True
        both = True
        for side in range(2):
            j = 2 * i + side
            row = output[j]
            key = row["key"]
            task, missing = grades["wording"][item["wording"]]
            move, done, fact, ask, voice = grades["content"].get(key, "?????")
            fits = grades["affect"].get(key, "?????")
            actual.append(categories[fits[item["style"][side]]])
            swapped.append(categories[fits[item["style"][1 - side]]])
            tokens.append(normalized.get(key))
            action = (
                (move == "U" and ask == "0")
                or (move in ("Q", "U") and ask == "J" and (missing == "1" or task == "S"))
            )
            base = (
                key is not None and not row["limited"] and not row["special"] and not row["marker"]
                and done == "Y" and voice == "Y" and fact == "0"
                and task != "?" and missing != "?" and action
            )
            usable.append(base and actual[-1] >= 1)
            valid &= base
            both &= usable[-1]
            require(
                singles[j]["usable"] == usable[-1]
                and singles[j]["any_fact"] == (fact in ("C", "F", "B"))
                and singles[j]["overread"] == (fits[item["style"][side]] == "O"),
                "Independent clip disagreement",
            )

        def preferred(x, y):
            return (
                min(x) > 0 and x[0] >= y[0] and x[1] >= y[1]
                and any(x[k] == 2 and x[k] > y[k] for k in (0, 1))
            )

        eligible = valid and min(actual + swapped) >= 0 and tokens[0] != tokens[1]
        own = eligible and preferred(actual, swapped)
        reverse = eligible and preferred(swapped, actual)
        signed.append(int(own) - int(reverse))
        require(
            pairs[i]["eligible"] == eligible and pairs[i]["both_usable"] == both
            and pairs[i]["signed"] == signed[-1],
            "Independent pair disagreement",
        )
    return {
        "n": len(signed), "usable": sum(usable), "signed": sum(signed),
        "supported": signed.count(1), "reversed": signed.count(-1),
    }


def contrast(left, right, fields, family_index, samples):
    sizes = [0] * len(samples[0])
    for k in family_index:
        sizes[k] += 1
    denominators = [sum(sizes[i] for i in draw) for draw in samples]
    result = {"n": len(left), "families": len(sizes)}
    for field in fields:
        deltas = [0] * len(sizes)
        changes = []
        for a, b, k in zip(left, right, family_index, strict=True):
            difference = int(a[field]) - int(b[field])
            deltas[k] += difference
            changes.append(difference)
        values = effect(deltas, sizes, samples, denominators)
        require(values["delta"] == sum(changes) / len(changes), "Matched delta disagreement")
        result[field] = {
            "higher": sum(d > 0 for d in changes),
            "equal": changes.count(0),
            "lower": sum(d < 0 for d in changes),
            **{
                key.replace("actors", "families").replace("actor", "family"): value
                for key, value in values.items()
            },
        }
    return result


def comparisons(rows, panel, draws):
    names = sorted({row["family"] for row in panel})
    family_index = [names.index(row["family"]) for row in panel]
    clip_index = [i for i in family_index for _ in range(2)]
    rng = random.Random(BOOT["seed"])
    samples = [rng.choices(range(len(names)), k=len(names)) for _ in range(draws)]
    results = {}
    for a, b in SCORING["contrasts"]:
        left, right = rows[a], rows[b]
        results[f"{a}_vs_{b}"] = {
            "pairs": contrast(left[0], right[0], PAIR_EFFECTS, family_index, samples),
            "clips": contrast(left[1], right[1], CLIP_EFFECTS, clip_index, samples),
        }
    a, b = study.ARMS[:2]
    influence = {}
    for i, name in enumerate(names):
        changes = [
            x["signed"] - y["signed"]
            for x, y, k in zip(rows[a][0], rows[b][0], family_index, strict=True) if k != i
        ]
        influence[name] = {"n": len(changes), "delta": sum(changes) / len(changes)}
    return results, influence


def score(items, grades, draws=BOOT["draws"], expected=study.RULES["inclusion"]):
    validate_projection(items, expected)
    linked = items["linkage"]
    panel, arms, overlap = linked["pairs"], linked["arms"], linked["overlap"]
    normalized = {fingerprint(key): words(key[1]) for key in items["replies"]}
    require(
        set(grades) == set(study.PHASES)
        and all(study.valid_code(phase, c) for phase in grades for c in grades[phase].values())
        and set(normalized) == grades["content"].keys() == grades["affect"].keys()
        and set(map(fingerprint, items["wording"])) == grades["wording"].keys(),
        "Misaligned grading inventory",
    )
    families = [item["family"] for item in panel]
    styles = [study.LABELS[k] for p in panel for k in p["style"]]
    pair_types = ["+".join(study.LABELS[k] for k in sorted(p["style"])) for p in panel]
    rows, summary, checks, cases = {}, {}, {}, {}
    used = defaultdict(set)
    for arm in study.ARMS:
        for row in arms[arm]:
            if row["key"]:
                used[row["key"]].add(arm)
    key_order = sorted(normalized)
    indices = {key: i for i, key in enumerate(key_order)}
    for arm in study.ARMS:
        answers = list(replies(panel, arms[arm], normalized, overlap, grades))
        singles = [x.counts() for x in answers]
        pairs = [pair(answers[i], answers[i + 1]) for i in range(0, len(answers), 2)]
        checks[arm] = recount(panel, arms[arm], grades, normalized, singles, pairs)
        rows[arm] = pairs, singles
        observed = [a.key for a in answers if a.key]
        summary[arm] = {
            "pairs": totals(pairs),
            "clips": totals(singles),
            "by_family": grouped(pairs, families),
            "by_style_pair": grouped(pairs, pair_types),
            "by_style": grouped(singles, styles),
            "distinct_tuples": len(set(observed)),
            "duplicates_beyond_first": len(observed) - len(set(observed)),
            "also_in_other_arm": sum(len(used[k]) > 1 for k in observed),
        }
        cases[arm] = {
            "response_indices": [indices.get(a.key) for a in answers],
            "signed": [row["signed"] for row in pairs],
            **{
                key: [i for i, row in enumerate(singles) if row[key]]
                for key in (
                    "limited", "interrupted", "empty", "no_text", "special", "marker", "template"
                )
            },
        }
        require(
            all(
                summary[arm]["pairs"][k] == checks[arm][k]
                for k in ("signed", "supported", "reversed")
            )
            and checks[arm]["usable"] == summary[arm]["clips"]["usable"],
            "Independent aggregate disagreement",
        )
    for name in ("text", "uniform"):
        require(summary[name]["pairs"]["zero"] == len(panel), "Impossible null effect")
    contrasts, influence = comparisons(rows, panel, draws)
    matches = [
        2 * i + j for i, p in enumerate(panel) for j in (0, 1) if p["hard"][j] == p["style"][j]
    ]
    compared = [
        i for i in matches
        if all(not arms[name][i]["interrupted"] for name in ("oracle", "hard_wide"))
    ]
    divergent = [i for i in compared if arms["oracle"][i] != arms["hard_wide"][i]]
    return {
        "arms": summary,
        "contrasts": contrasts,
        "primary_omit_family": influence,
        "draws": draws,
        "seed": BOOT["seed"],
        "recount": checks,
        "reservations": linked["reservations"],
        "training": linked["training"],
        "hard_equals_requested": len(matches),
        "hard_oracle_verified": len(compared) - len(divergent),
        "hard_oracle_divergent": divergent,
        "hard_oracle_interrupted": sorted(set(matches) - set(compared)),
        "case_support": {
            "panel": panel,
            "wording": grades["wording"],
            "response_fields": ["hash", "content", "affect", "words_hash", "training_flags"],
            "responses": [
                [
                    k, grades["content"][k], grades["affect"][k],
                    fingerprint(normalized[k]), overlap[k],
                ]
                for k in key_order
            ],
            "arms": cases,
        },
    }
