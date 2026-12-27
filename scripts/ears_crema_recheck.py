import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import ears_audio_overlap as audio
from scripts import ears_protocol as ep
from scripts import ears_results as results
from scripts.v6_cache import digest

RATIO = 8
THRESHOLD = 0.95
ENERGY = 0.97
SCREEN = 0.3
DETAILS = ep.WORK / "crema_subframe.json"
REPORT = ep.BASE / "crema_recheck.json"


def refine(a, b):
    from scipy.signal import resample_poly

    coarse = audio.agreement(a, b)
    if coarse["overlap"] < audio.MIN:
        return {
            "correlation": 0.0,
            "lag": 0.0,
            "query_power": 0.0,
            "ref_power": 0.0,
            "frames": 0,
        }
    offset = coarse["lag"]
    x = np.asarray(a, float) - np.mean(a)
    y = np.asarray(b, float) - np.mean(b)
    y_up = resample_poly(y, RATIO, 1)
    full = (np.dot(x, x), np.dot(y, y))
    candidates = []
    for delta in range(-RATIO, RATIO + 1):
        shift, phase = divmod(offset * RATIO + delta, RATIO)
        start = max(0, -shift)
        other = max(0, shift)
        n = min(len(a) - start, len(b) - other)
        u = x[start : start + n]
        v = y_up[phase::RATIO][other : other + n]
        energies = np.dot(u, u), np.dot(v, v)
        score = abs(np.dot(u, v)) / max(1e-10, np.sqrt(energies[0] * energies[1]))
        candidates.append(
            {
                "correlation": min(1.0, float(score)),
                "lag": offset + delta / RATIO,
                "query_power": min(1.0, float(energies[0] / max(full[0], 1e-10))),
                "ref_power": min(1.0, float(energies[1] / max(full[1], 1e-10))),
                "frames": n,
            }
        )
    return max(candidates, key=lambda r: r["correlation"])


def confirmed(row):
    return (
        row["frames"] >= audio.MIN
        and row["correlation"] >= THRESHOLD
        and min(row["ref_power"], row["query_power"]) >= ENERGY
    )


def aligned():
    prior = json.loads(audio.SIGNATURE.read_bytes())
    if (
        digest(audio.DETAILS) != prior["details"]
        or digest(Path(audio.__file__)) != prior["scorer"]
    ):
        raise ValueError("Waveform screen changed")
    bank = audio.Bank()
    rows = []
    for match, (key, wave) in zip(
        json.loads(audio.DETAILS.read_bytes()), audio.pieces(), strict=True
    ):
        if list(key) != match["piece"]:
            raise ValueError("Unexpected query")
        candidate = match["best"]
        if candidate is None or candidate["correlation"] < SCREEN:
            continue
        idx = candidate["idx"]
        ref = bank[idx]
        if (
            audio.agreement(wave, ref)["correlation"] != candidate["correlation"]
            or bank.fold(idx) != candidate["fold"]
        ):
            raise ValueError("Unable to reproduce initial screen")
        row = refine(wave, ref)
        rows.append(
            row
            | {
                "key": key,
                "fold": bank.fold(idx),
                "index": idx,
                "wave": bank.manifest[idx],
                "confirmed": confirmed(row),
            }
        )
    ep.write(DETAILS, rows)
    return rows


def statistics(checks):
    receipt = json.loads(ep.SEAL.read_bytes())
    rows = ep.inventory()
    roles = {k: list(v["sha256"]) for k, v in receipt["parts"].items()}
    latest, values = ep.verify(rows, roles)
    if latest != receipt:
        raise ValueError("Prediction integrity mismatch")
    combined = results.combine(rows, values, ep.PLAN["paired"])
    truth = results.answers(rows)
    lookup = {q.key: q for q in rows}
    observed = [x for x in checks if x["confirmed"]]
    keys = {tuple(x["key"][:2]) for x in observed}
    tasks = {lookup[k].task for k in keys}
    groups = ep.clusters(rows)

    def summary(excluded):
        affected = {g for q, g in zip(rows, groups, strict=True) if q.key in excluded}
        ids = [idx for idx, g in enumerate(groups) if g not in affected]
        return results.measure(
            [rows[i] for i in ids],
            [truth[i] for i in ids],
            {k: [v[j] for j in ids] for k, v in combined.items()},
        )

    core = {tuple(x["key"][:2]) for x in observed if x["fold"] != "test"}
    return {
        "scope": "posthoc_candidate_realignment_ignoring_padded_silence",
        "source": digest(Path(__file__)),
        "waveform_screen": digest(audio.SIGNATURE),
        "alignment": digest(DETAILS),
        "configuration": {
            "prefilter_correlation": SCREEN,
            "upsampling": RATIO,
            "minimum_aligned_samples": audio.MIN,
            "minimum_power_both": ENERGY,
            "minimum_correlation": THRESHOLD,
        },
        "screened": len(checks),
        "matched_pieces": len(observed),
        "unique_sources": len({x["index"] for x in observed}),
        "matched_questions": len(keys),
        "by_fold": dict(Counter(x["fold"] for x in observed)),
        "by_task": dict(Counter(lookup[k].task for k in keys)),
        "without_train_dev": summary(core),
        "without_detected": summary(keys),
        "without_prefilter": summary({tuple(x["key"][:2]) for x in checks}),
        "without_affected_tasks": summary({q.key for q in rows if q.task in tasks}),
        "limitations": [
            "approximate_search",
            "waveform_transformations",
            "other_corpora",
            "speaker_exposure_unknown",
        ],
    }


if __name__ == "__main__":
    source = aligned()
    value = statistics(source)
    ep.write(REPORT, value)
    print(
        value["by_fold"],
        value["by_task"],
        value["without_detected"]["primary_minus"]["baseline"],
    )
