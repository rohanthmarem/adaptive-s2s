from collections import Counter
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    ACTIONS,
    CACHE,
    TICK,
    annotation_archive,
    atomic,
    digest,
    fingerprint,
    require,
)
from reasoning_gap_features import WIDTH, read, records_for
from reasoning_gap_model import FITS, Moments, blocks, predict, required
from reasoning_gap_reference import reference
from reasoning_gap_replay import targets

MODELS = CACHE / "models.npz"


def training_labels(rows):
    outcomes, cues = {}, {}
    totals, annotation = Counter(), Counter()
    evidence = {}
    with ZipFile(annotation_archive()) as archive:
        for row, key in rows:
            require(row.split == "train", "Only fit on training meetings")
            ref = reference(archive, row)
            x = read(row, key, "stops", "limits", "ticks")
            y = targets(ref, x["stops"], x["limits"])
            z = ref.cue_target(x["ticks"] * TICK)
            outcomes[row.meeting] = y.astype(np.float32)
            cues[row.meeting] = z[:, None].astype(np.float32)
            totals[row.team] += len(y)
            annotation.update(ref.audit)
            evidence[row.meeting] = [len(y), int(z.sum()), int(y[:, 0].sum())]
    return (
        outcomes,
        cues,
        totals,
        {
            "annotations": dict(annotation),
            "teams": len(totals),
            "meetings": len(rows),
            "triggers": sum(totals.values()),
            "cue_positive": sum(int(z.sum()) for z in cues.values()),
            "harm_at_first": sum(int(y[:, 0].sum()) for y in outcomes.values()),
            "provenance": fingerprint(evidence),
        },
    )


def crossfit(rows, totals, cues):
    folds = {team: i % 5 for i, team in enumerate(sorted(totals))}
    full = Moments.empty((WIDTH["small"],), 1)
    groups = [Moments.empty(full.widths, 1) for _ in range(5)]
    for row, key in rows:
        x = read(row, key, "small")["small"]
        label = cues[row.meeting]
        for m in (full, groups[folds[row.team]]):
            m.add((x,), label, 1 / totals[row.team])
    held = [full.fit(part) for part in groups]
    out = {}
    for row, key in rows:
        x = read(row, key, "small")["small"]
        out[row.meeting] = predict((x,), held[folds[row.team]])
    require(len(out) == len(rows), "Incomplete out-of-fold cue")
    return full.fit(), out, fingerprint(folds)


def cue_counts(prediction, target):
    high = prediction.reshape(-1) >= 0.5
    y = target.reshape(-1) > 0.5
    require(high.shape == y.shape, "Invalid acoustic cue dimensions")
    return Counter(
        scored=len(y),
        true=int(y.sum()),
        fired=int(high.sum()),
        hits=int((high & y).sum()),
        squared_error=float(((prediction.reshape(-1) - y) ** 2).sum()),
    )


def fit():
    rows = records_for("train")
    outcomes, cues, totals, evidence = training_labels(rows)
    models = {}
    models["cue"], oof, evidence["team_folds"] = crossfit(rows, totals, cues)
    evidence["cue_oof"] = dict(
        sum((cue_counts(oof[k], cues[k]) for k in oof), Counter())
    )
    for arm in FITS:
        stats = None
        for row, key in rows:
            values = read(row, key, *required(arm))
            x = blocks(values, arm, oof[row.meeting])
            if stats is None:
                stats = Moments.empty(tuple(b.shape[1] for b in x), len(ACTIONS) * 2)
            stats.add(x, outcomes[row.meeting], 1 / totals[row.team])
        require(np.isclose(stats.mass, len(totals)), "Training team weighting drift")
        models[arm] = stats.fit()
        print("trained", arm, models[arm].shape, flush=True)
        del stats
    atomic(MODELS, lambda f: np.savez(f, **models))
    evidence["weights"] = digest(MODELS)
    return models, evidence
