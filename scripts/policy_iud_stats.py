import argparse
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from policy_iud import EXP, check, read, save, sha
from policy_iud.options import CHOICES, checked
from policy_iud.protocol import DESIGN, SCORES, SEAL
from policy_iud_verify import OUT, PROOF, pair_event, reconstruct

VERIFIED = EXP / "intervals.json"


def distance(a, b):
    grid = np.empty((len(a) + 1, len(b) + 1), dtype=int)
    grid[0, :] = range(len(b) + 1)
    grid[:, 0] = range(len(a) + 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            grid[i + 1, j + 1] = min(1 + min(grid[i, j + 1], grid[i + 1, j]), grid[i, j] + (u != v))
    return int(grid[-1, -1])


def catalog_match(tokens, entries):
    costs = {
        key: Fraction(distance(tokens, words), max(len(tokens), len(words))) for key, words in entries.items()
        if 5 * abs(len(tokens) - len(words)) <= 2 * max(len(tokens), len(words))
    }
    if not costs or min(costs.values()) > Fraction(2, 5):
        return ""
    best = [key for key, value in costs.items() if value == min(costs.values())]
    return best[0] if len(best) == 1 else ""


def exact_p(differences):
    distribution = Counter({0: 1})
    for value in differences:
        next_dist = Counter()
        for total, n in distribution.items():
            next_dist[total - value] += n
            next_dist[total + value] += n
        distribution = next_dist
    return sum(n for total, n in distribution.items() if abs(total) >= abs(sum(differences))) / distribution.total()


def recount(table, published, seed, events, baseline):
    speaker, family = [sorted({fields[i] for fields, _, _ in table}) for i in (0, 1)]
    cube = np.zeros((len(speaker), len(family), 5))
    for ((actor, template, _), _, _), a, b in zip(table, events, baseline, strict=True):
        position = (speaker.index(actor), family.index(template))
        cube[position] += [1, a[0], a[1], a[0] - b[0], a[1] - b[1]]
    rng = np.random.default_rng(seed)
    weights = [rng.multinomial(len(keys), [1 / len(keys)] * len(keys), 10000) for keys in (speaker, family)]
    resampled = np.einsum("is,sfk,if->ik", weights[0], cube, weights[1])
    comparisons = 0
    for i, key in enumerate(("both", "order")):
        delta = published["difference"][key]
        for col, expected in ((i + 1, published["contender_ci95"][key]), (i + 3, delta["ci95"])):
            actual = np.percentile(resampled[:, col] / resampled[:, 0], [2.5, 97.5])
            if not np.allclose(actual, expected, rtol=0, atol=1e-12):
                raise ValueError("Crossed interval changed")
            comparisons += 1
        for axis, cluster in ((1, "speaker"), (0, "family")):
            differences = cube[:, :, i + 3].sum(axis)
            if exact_p(differences) != delta["sign_flip_p_" + cluster]:
                raise ValueError("Exact clustered test changed")
            comparisons += 1
    return comparisons


def verify():
    score, seal, design = read(SCORES), read(SEAL), read(DESIGN)
    check(SCORES, read(PROOF)["scores"])
    check(SEAL, score["seal"])
    check(OUT / "margins.npz", seal["margins"])
    with np.load(OUT / "margins.npz", allow_pickle=False) as data:
        ids = data["id"].tolist()
        saved = {key: data[key] for key in data.files}
    groups = reconstruct(ids)
    catalog = {key: record["words"] for key, record in checked(CHOICES).items()}
    speech = [
        re.findall("[a-z0-9]+", read(OUT / "heard" / f"{i:04}.json")["transcript"].lower()) for i in range(len(ids))
    ]
    comparison = {}
    for name in score["held"]:
        rows = groups[name]
        indices = [(index, item[2]) for item, a, b in rows for index in (a, b)]
        for i, key in indices:
            if catalog_match(speech[i], catalog) != saved["recognized__keys"][i]:
                raise ValueError("Closed-set correction differs")
        errors = [distance(speech[i], catalog[k]) for i, k in indices]
        counts = {
            "exact": errors.count(0), "word_errors": sum(errors), "words": sum(len(catalog[k]) for i, k in indices),
            "exact_pairs": sum(x == y == 0 for x, y in zip(errors[::2], errors[1::2], strict=True)),
            "identical_transcript_pairs": sum(speech[a] == speech[b] for _, a, b in rows),
            "template_correct": sum(int(saved["recognized__keys"][i] == k) for i, k in indices),
            "aligned_correct": sum(int(saved["recognized__keys"][i] == k and saved["recognized__status"][i] == "ok")
                                   for i, k in indices),
        }
        if any(value != score["held"][name]["asr"][key] for key, value in counts.items()):
            raise ValueError("Word errors or denominators changed")
        comparison[name] = len(indices)
    table = groups["blind"]
    verified, views = 0, {}
    for name, report in score["held"]["blind"]["conditions"].items():
        outcomes = []
        status = saved[name + "__status"]
        keys = saved[name + "__keys"]
        for arm in (score["contender"], score["comparator"]):
            margins = saved[name + "__" + arm]
            rows = [pair_event(margins[a], margins[b], keys[a] == k and status[a] == "ok", keys[b] == k and status[b] == "ok")
                    for (_, _, k), a, b in table]
            outcomes.append(rows)
        views[name] = outcomes[0]
        verified += recount(table, report["contender_effect"], design["estimation"]["seed"], *outcomes)
    breakdown = Counter()
    for a, b in zip(views["shared"], views["recognized"], strict=True):
        if a[0] and not b[0]:
            breakdown["lost_available" if b[3] else "lost_missing"] += 1
        elif not a[0] and b[0]:
            breakdown["gained"] += 1
        else:
            breakdown["both_correct" if a[0] else "neither_both_correct"] += 1
    return {
        "method": sha(Path(__file__)), "independent_recount": sha(PROOF),
        "closed_catalog_and_word_error_rows_verified": comparison,
        "crossed_intervals_and_exact_tests_recounted": verified,
        "primary_pair_changes_from_common_to_recognized": dict(breakdown),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "verify"))
    args = parser.parse_args()
    result = verify()
    if args.stage == "freeze":
        save(VERIFIED, result)
    if result != read(VERIFIED):
        raise ValueError("Different verification results")
    print(result)


if __name__ == "__main__":
    main()
