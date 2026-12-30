from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from scripts import v6_perceived_strength as base
from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as features
from scripts import v6_perceived_strength_replay as replay
from scripts import v6_perceived_strength_score as metrics
from scripts import v6_rav_ratings_data as rav
from scripts.v6_cache import digest

PLAN = data.PLAN.with_name("paired_strength_plan.json")
REGISTERED = "38619cbcf290260888adb3b5dab470c1f8e8563840cf34c032b66e883c2451f7"
STAGES = ("predict", "score", "replay")
RECEIPTS = {
    name: PLAN.with_name(f"paired_strength_{suffix}.json")
    for name, suffix in zip(STAGES, ("predictions", "test", "replay"), strict=True)
}
SOURCES = (
    Path(__file__).relative_to(Path.cwd()),
    Path("tests/test_v6_paired_strength.py"),
)
ARTIFACT = "paired_predict"


def confirm(digests, pair):
    left = 2 * pair
    if (
        len(digests) % 2
        or pair < 0
        or left + 1 >= len(digests)
        or digests[left] != digests[left + 1]
        or len(set(digests)) != len(digests) - 1
    ):
        raise ValueError("Expected only the registered within-pair duplicate")


def archive(checks):
    items = rav.records()
    original = rav.source("Audio_Speech_Actors_01-24.zip")
    if digest(original) != checks["archive"]:
        raise ValueError("Different original RAVDESS archive")
    aligned = rav.verify_pcm(items)
    if aligned != {
        "files": checks["local_pcm_equals_archive"],
        "signature": checks["pcm_signature"],
        "samples": checks["pcm_samples"],
    }:
        raise ValueError("Different local PCM alignment")
    names = data.official_names()
    with zipfile.ZipFile(original) as z:
        audio = []
        wav = []
        for name in names:
            raw = z.read(f"Actor_{items[name]['actor']:02}/{name}")
            wav.append(hashlib.sha256(raw).digest())
            audio.append(hashlib.sha256(rav.pcm(raw)).digest())
    for group in (wav, audio):
        confirm(group, checks["within_twin_pair"])
    if len(set(audio)) != checks["unique_source_pcm"]:
        raise ValueError("Unexpected source cardinality")
    return aligned


def unique_descriptors(rows, count, pair, ticks, exclude, describe):
    if not 0 <= pair < count // 2 or count % 2:
        raise ValueError("Unpaired or out-of-bounds acoustic design")
    repeated = 2 * pair + 1

    def distinct_rows():
        previous = None
        for i, frames in enumerate(rows):
            if i == repeated:
                if (
                    previous is None
                    or frames.shape != (ticks * 4, 42)
                    or frames.dtype != previous.dtype
                    or frames.tobytes() != previous.tobytes()
                ):
                    raise ValueError("Missing or changed acoustic duplicate")
                continue
            previous = frames
            yield frames

    bank = features.extract(
        distinct_rows(), count - 1, describe=describe, exclude=exclude
    )
    indices = np.arange(count)
    indices[repeated:] -= 1
    full = features.Descriptors(bank.values[indices], bank.fingerprints[indices])
    confirm([bytes(value) for value in full.fingerprints], pair)
    return full


def distinct(scores, panel, pair):
    credits = metrics.agreement(scores, panel.astype(np.int64).sum(axis=1))
    values = np.delete(credits, pair, axis=0).mean(axis=0)
    return {
        "pairs": len(credits) - 1,
        "arms": {
            name: {"concordance": float(x), "ordered_minus_arm": float(values[0] - x)}
            for name, x in zip(features.ARMS, values, strict=True)
        },
    }


def recount_distinct(scores, panel, pair, report):
    n = len(scores) // 2 - 1
    if report["pairs"] != n or set(report["arms"]) != set(features.ARMS):
        raise ValueError("Distinct take coverage changed")
    totals = [0.0] * len(features.ARMS)
    for i in range(0, len(scores), 2):
        if i // 2 == pair:
            continue
        vote = replay._direction(int(panel[i].sum()) - int(panel[i + 1].sum()))
        for j, delta in enumerate(scores[i] - scores[i + 1]):
            totals[j] += (1 + vote * replay._direction(delta)) / 2
    for arm, total in zip(features.ARMS, totals, strict=True):
        value = report["arms"][arm]
        replay._match(total / n, value["concordance"])
        replay._match((totals[0] - total) / n, value["ordered_minus_arm"])


def predictions(fit, checks):
    alignment = archive(checks)
    weights, exclude = base._frozen_fit({"fit": fit})
    records = data.inventory()
    indices = data.transfer_indices(records)
    held = unique_descriptors(
        data.active_rows(records, indices),
        len(indices),
        checks["within_twin_pair"],
        checks["complete_ticks"],
        exclude,
        features.features,
    )
    scores = features.predict(held, weights, data.official_names())
    if len(indices) + len(exclude) - 1 != checks["unique_frames_across_sets"]:
        raise ValueError("Unexpected sequence inventory")
    return {
        "artifact": base._store(ARTIFACT, scores=scores),
        "order": data.alignment(),
        "arms": list(features.ARMS),
        "shape": list(scores.shape),
        "verified_archive": alignment,
        "descriptors": held.shift(fit["descriptors"]),
    }


def frozen(result):
    if result["order"] != data.alignment() or result["arms"] != list(features.ARMS):
        raise ValueError("Different stimulus or arm order")
    (scores,) = base._load(
        ARTIFACT,
        result["artifact"],
        {"scores": ((1440, len(features.ARMS)), np.float64)},
    )
    return scores


def score(scores, pair):
    sheet, panel = data.read_panel(data.verified(data.BOOK), data.official_names())
    return {
        "worksheet": sheet,
        "response_sha256": base._panel_hash(panel),
        "metrics": metrics.assess(scores, panel),
        "distinct": distinct(scores, panel, pair),
    }


def reproduce(prior, checks):
    scores = frozen(prior["predict"])
    fit = prior["fit"]
    weights, fingerprints = base._frozen_fit(prior)
    if archive(checks) != prior["predict"]["verified_archive"]:
        raise ValueError("Different audio inputs")
    records = data.inventory()
    indices, y = replay._cohort(records, fit["support"])
    train = features.extract(
        data.active_rows(records, indices),
        len(indices),
        describe=replay.scalar_features,
    )
    refit = replay.refit(train, y)
    if not np.array_equal(train.fingerprints, fingerprints) or not np.allclose(
        refit, weights, atol=1e-6, rtol=1e-8
    ):
        raise ValueError("Independent fit differs")
    names, target = replay._transfer(records)
    pair = checks["within_twin_pair"]
    held = unique_descriptors(
        data.active_rows(records, target),
        len(target),
        pair,
        checks["complete_ticks"],
        train.fingerprints,
        replay.scalar_features,
    )
    predicted = replay._predict(held, refit, names)
    error = replay.compare(predicted, scores)
    joined = prior["score"]
    panel = replay.responses(data.verified(data.BOOK), joined["worksheet"], names)
    if (
        base._panel_hash(panel) != joined["response_sha256"]
        or metrics.assess(scores, panel) != joined["metrics"]
    ):
        raise ValueError("Independent join or full report differs")
    replay.recount(scores, panel, names, joined["metrics"])
    recount_distinct(scores, panel, pair, joined["distinct"])
    return {
        "max_weight_error": float(abs(weights - refit).max()),
        "max_score_error": error,
        "verified_scores": int(scores.size),
        "verified_pair_directions": int(scores.size // 2),
        "ratings_verified": int(panel.size),
        "decision": joined["metrics"]["decision"],
        "independent_pair_counts_and_intervals": True,
        "distinct_pairs_verified": joined["distinct"]["pairs"],
    }


def lineage(stage):
    if base._committed(PLAN) != REGISTERED:
        raise ValueError("Follow-up design changed")
    plan = json.loads(PLAN.read_bytes())
    predecessor = plan["original"]
    stop = data.PLAN.with_name("perceived_strength_stop.json")
    if not base._committed(stop) or json.loads(stop.read_bytes()) != predecessor:
        raise ValueError("Changed P51B pre-scoring stop")
    prior, ancestry = base.previous("predict", base.signature())
    if (
        ancestry != {"fit": predecessor["fit"]}
        or prior["fit"]["support"]["clips"] != predecessor["checks"]["cremad_clips"]
    ):
        raise ValueError("Unregistered fit")
    sources = {
        "plan": REGISTERED,
        "files": {str(path): base._committed(path) for path in SOURCES},
    }
    for name in STAGES[: STAGES.index(stage)]:
        path = RECEIPTS[name]
        stamp = base._committed(path)
        row = json.loads(path.read_bytes())
        if (
            row["study"] != "P51C"
            or row["stage"] != name
            or row["sources"] != sources
            or row["ancestors"] != ancestry
        ):
            raise ValueError("Incompatible follow-up lineage")
        prior[name] = row["result"]
        ancestry[name] = stamp
    return prior, ancestry, sources, predecessor["checks"]


def run(stage):
    path = RECEIPTS[stage]
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    start = time.perf_counter()
    prior, ancestry, sources, checks = lineage(stage)
    if stage == "predict":
        result = predictions(prior["fit"], checks)
    elif stage == "score":
        result = score(frozen(prior["predict"]), checks["within_twin_pair"])
    else:
        result = reproduce(prior, checks)
    if lineage(stage)[1:] != (ancestry, sources, checks):
        raise ValueError("Changed follow-up inputs")
    rav.write_once(
        path,
        {
            "study": "P51C",
            "stage": stage,
            "sources": sources,
            "ancestors": ancestry,
            "seconds": time.perf_counter() - start,
            "result": result,
        },
    )
    print(path, digest(path), result.get("metrics", result).get("decision"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
