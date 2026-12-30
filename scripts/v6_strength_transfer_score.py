from __future__ import annotations

import xml.etree.ElementTree as ET
from itertools import product
from zipfile import ZipFile

import numpy as np

from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_replay as reference
from scripts import v6_perceived_strength_score as prior
from scripts import v6_strength_transfer_fit as fit
from scripts.v6_perceived_strength_features import EPS, LEGACY


def comparisons():
    pairs = [("gated_20", arm) for arm in fit.ARMS if arm != "gated_20"]
    pairs.extend((f"{arm}_20", "ordered") for arm in fit.BUNDLES)
    pairs.extend(
        (f"{arm}_{n}", f"{arm}_{kind}")
        for arm, n, kind in product(fit.READERS, (8, 20), fit.DESIGN["bottlenecks"])
    )
    for width in fit.DESIGN["widths"]:
        pairs.extend((f"gated_{width}", f"{arm}_{width}") for arm in ("wide", "small"))
        pairs.extend(
            (f"pair_{width}", f"{arm}_{width}") for arm in ("earlier", "acted_tail", "aligned_tail", "gated")
        )
    return tuple(dict.fromkeys(pairs))


def load_panel(path, names):
    requested = set(names)
    if not requested or len(names) != len(requested):
        raise ValueError("Non-unique rating requests")
    ratings = {}
    header = False
    with ZipFile(path) as archive:
        sheet, target = data._worksheet(archive)
        strings = [
            "".join(c.itertext()) for c in ET.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        with archive.open(target) as stream:
            for _, row in ET.iterparse(stream):
                if not row.tag.endswith("}row"):
                    continue
                cells = [c for c in row if c.get("r", "").rstrip("0123456789") == "A"]
                if len(cells) > 1:
                    raise ValueError("Repeated filename column")
                if cells:
                    value = cells[0].findtext("{*}v")
                    key = strings[int(value)] if cells[0].get("t") == "s" else value
                    if key == "Filename":
                        cols = data._columns(row, strings)
                        if header or [cols[k] for k in "PQRSTUVWXY"] != [f"R{i}" for i in range(1, 11)]:
                            raise ValueError("Missing intensity columns")
                        header = True
                    elif key in requested:
                        cols = data._columns(row, strings)
                        codes = tuple(data.rav.ordinal(cols[k], 1, 24) for k in "IJKLMNO")
                        if not header or key in ratings or tuple(map(int, key[:-4].split("-"))) != codes:
                            raise ValueError("Unmatched intensity response")
                        ratings[key] = [data.rav.ordinal(cols[k], 1, 5) for k in "PQRSTUVWXY"]
                row.clear()
    if ratings.keys() != requested or not header:
        raise ValueError("Incomplete transfer responses")
    return sheet, np.array([ratings[name] for name in names], np.int64)


def schedules():
    samples = np.array(list(product(range(5), repeat=5)), np.int64)
    weights = np.stack([(samples == i).sum(1) for i in range(5)], axis=1)
    flips = np.array(list(product((-1, 1), repeat=5)), np.int64)
    return weights, flips


def _effect(units, weights):
    return {
        "mean": float(units.sum() / 300),
        "per_actor": (units / 60).tolist(),
        "ci95": np.quantile((weights @ units) / 300, [0.025, 0.975], method="linear").tolist(),
    }


def contrast(delta, weights, flips):
    if delta.shape != (5,) or delta.dtype.kind != "i":
        raise ValueError("Expected five signed actor differences in integer half credits")
    null = flips @ delta
    observed = delta.sum()
    return _effect(delta, weights) | {
        "actor_wins": int((delta > 0).sum()),
        "actor_losses": int((delta < 0).sum()),
        "actor_ties": int((delta == 0).sum()),
        "p_two_sided": float((np.abs(null) >= abs(observed)).mean()),
        "p_positive": float((null >= observed).mean()),
    }


def assess(scores, panel):
    if (
        panel.shape != (300, 10) or panel.dtype != np.int64 or panel.min() < 1 or panel.max() > 5
        or scores.shape != (300, len(fit.ARMS)) or scores.dtype != np.float64 or not np.isfinite(scores).all()
    ):
        raise ValueError("Wrong prediction or rating panel")
    human = panel.mean(axis=1)
    human_delta = prior._difference(human)
    human_ties = human_delta == 0
    half_units = (2 * prior.agreement(scores, human)).astype(np.int64)
    weights, flips = schedules()
    arms, totals = {}, {}
    for i, arm in enumerate(fit.ARMS):
        x, credit = scores[:, i], half_units[:, i]
        delta = prior._difference(x)
        model_ties = np.abs(delta) <= EPS
        totals[arm] = credit.reshape(5, 30).sum(axis=1)
        arms[arm] = _effect(totals[arm], weights) | {
            "wins": int((credit == 2).sum()),
            "losses": int((credit == 0).sum()),
            "ties": int((credit == 1).sum()),
            "human_ties": int(human_ties.sum()),
            "model_ties": int(model_ties.sum()),
            "both_tied": int((human_ties & model_ties).sum()),
            "decided": int((credit != 1).sum()),
            "delta_pearson": prior._correlation(delta, human_delta),
            "pooled_pearson": prior._correlation(x, human),
            "pooled_spearman": prior._correlation(prior._ranks(x), prior._ranks(human)),
            "actor_centered_pearson": prior._correlation(prior._center(x), prior._center(human)),
        }
    return {
        "actor_order": list(LEGACY),
        "primary": "gated_20-minus-ordered",
        "status": "legacy_five_actor_descriptive_no_selection_or_promotion",
        "permutations": len(flips),
        "resamples": len(weights),
        "minimum_two_sided_p": 2 / len(flips),
        "human": prior._human_report(panel),
        "arms": arms,
        "contrasts": {
            f"{left}-minus-{right}": contrast(totals[left] - totals[right], weights, flips)
            for left, right in comparisons()
        },
    }


def _recount_effect(units, result):
    samples = [sum(draw) / 300 for draw in product(units, repeat=5)]
    reference._match(sum(units) / 300, result["mean"])
    reference._match([n / 60 for n in units], result["per_actor"])
    reference._match(reference._bounds(samples), result["ci95"])


def recount(scores, panel, report):
    votes = panel.sum(axis=1).tolist()
    human = [v / 10 for v in votes]
    by_arm = {}
    for j, arm in enumerate(fit.ARMS):
        expected = report["arms"][arm]
        x = scores[:, j].tolist()
        reference._check_pooled(expected, x, human)
        credits = []
        for i in range(0, 300, 2):
            decision = reference._direction(x[i] - x[i + 1])
            label = int(votes[i] > votes[i + 1]) - int(votes[i] < votes[i + 1])
            credits.append(1 + label * decision)
        if [credits.count(k) for k in range(3)] != [expected[k] for k in ("losses", "ties", "wins")]:
            raise ValueError("Independent decisions disagree")
        by_arm[arm] = [sum(credits[i:i + 30]) for i in range(0, 150, 30)]
        _recount_effect(by_arm[arm], expected)
    for left, right in comparisons():
        result = report["contrasts"][f"{left}-minus-{right}"]
        effect = [a - b for a, b in zip(by_arm[left], by_arm[right], strict=True)]
        _recount_effect(effect, result)
        null = [sum(values) for values in product(*((n, -n) for n in effect))]
        reference._match(sum(abs(v) >= abs(sum(effect)) for v in null) / 32, result["p_two_sided"])
        reference._match(sum(v >= sum(effect) for v in null) / 32, result["p_positive"])
