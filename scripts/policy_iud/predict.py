from collections import defaultdict

import numpy as np

from policy_iud import read, save, sha, stamp
from policy_iud.audio import recordings
from policy_iud.blocks import completed, package, panel, read_block
from policy_iud.capture import verify_mono
from policy_iud.options import TRAIN, checked
from policy_iud.protocol import CONDITIONS, DESIGN, LOCK, OUT, REPLAY, SEAL
from policy_iud.readback import Readout, independently_check, train_scales
from policy_iud.ridge import digest, fit, pairs, predict, tune

WEIGHTS = OUT / "readout.npz"
OOF = OUT / "crossfit.npz"
TRAJECTORY = OUT / "selection.json"
PREDICTIONS = OUT / "margins.npz"
FIXED = ("pause_after_argument", "frozen_focus_score")


def inputs(condition):
    data = defaultdict(list)
    prefix = condition + "__"
    for i, group in enumerate(panel()):
        with read_block("features", i, group) as block:
            for key in block.files:
                if key.startswith(prefix):
                    data[key[len(prefix):]].append(block[key])
    result = {key: np.concatenate(rows) for key, rows in data.items()}
    if not result or {len(x) for x in result.values()} != {len(recordings())}:
        raise ValueError("Missing or extra feature rows")
    return result


def train_view(ids, labels, data, blocks):
    train = np.array([i for i, k in enumerate(ids) if k in labels])
    keys = [ids[i] for i in train]
    table = pairs(keys, labels)
    reference = [labels[k]["word_id"] for k in keys]
    available = (data["status"][train] == "ok") & (data["keys"][train] == reference)
    subset = {key: data[key][train] for key in blocks}
    return keys, table, available, subset


def estimate(ids, labels, data, spec, arms, *, primary):
    blocks = sorted({item for selected in arms.values() for item in selected})
    keys, table, valid, subset = train_view(ids, labels, data, blocks)
    chosen, predictions, certificates = tune(subset, table, valid, arms, spec)
    result = {
        "arms": chosen, "crossed_folds": certificates, "order": keys, "eligible_train_pairs": len(table.usable(valid)),
    }
    if primary:
        for name in ("contenders", "comparators"):
            result[name[:-1]] = max(spec[name], key=lambda key: chosen[key]["utility"])
    weights = fit(subset, table.usable(valid), arms, chosen, spec["seed"], result.get("contender"))
    result["weights"] = {name: digest(x) for name, x in weights.items()}
    return result, predictions, weights


def score_inputs(data, model, coin, contender, *, lexical):
    scores = predict(data, model)
    timing = {key: value for key, value in model.items() if key.startswith("scale__")
              or key in {contender + "__timing", contender + "__edit_time"}}
    scores["component_clock"] = predict(data, timing)[contender]
    scores["component_rest"] = scores[contender] - scores["component_clock"]
    missing = {key: np.zeros((1, values.shape[1])) for key, values in data.items() if "scale__" + key in model}
    drop = predict(missing, model)[contender]
    if not np.array_equal(drop, [0.]):
        raise ValueError("Cue removal left an action preference")
    scores.update({name: data[name] for name in FIXED})
    scores.update(
        words=np.zeros(len(coin)), independent_seeded_choice=coin,
        drop_all_acoustic_input=np.full(len(coin), drop[0]),
        status=data["status"], keys=data["keys"],
    )
    if lexical is not None:
        scores.update(predict(data, lexical))
    return scores


def predict_all():
    if SEAL.exists() and not REPLAY:
        raise ValueError("Predictions have already been sealed")
    spec = read(DESIGN)
    labels = checked(TRAIN)
    ids = [r["id"] for r in recordings()]
    models = {arm: blocks for arm, blocks in spec["arms"].items() if blocks}
    estimate_spec = spec["estimation"]
    metadata = {stage: completed(stage) for stage in ("v5", "guided", "gamma", "asr", "features")}
    metadata.update(lock=sha(LOCK), mono=verify_mono(), order=stamp(ids))
    common = inputs("shared")
    selection, oof, model = estimate(ids, labels, common, estimate_spec, models, primary=True)
    coin = np.random.default_rng(estimate_spec["seed"] + 1).choice([-1., 1.], len(ids))
    results = {"id": np.asarray(ids)}
    auxiliary_weights = {}
    train_scales(selection, common, ids, labels, estimate_spec["seed"], model)
    for condition in CONDITIONS:
        data = common if condition == "shared" else inputs(condition)
        lexical = None
        if condition == "recognized":
            auxiliary, cross, lexical = estimate(
                ids, labels, data, estimate_spec, {"asr_edits": ["lexical"]}, primary=False,
            )
            selection["asr_edits_diagnostic"] = auxiliary
            train_scales(auxiliary, data, ids, labels, estimate_spec["seed"], lexical)
            oof.update(cross)
        scores = score_inputs(data, model, coin, selection["contender"], lexical=lexical)
        if lexical:
            auxiliary_weights.update(lexical)
        results.update({condition + "__" + k: x for k, x in scores.items()})
    for key in tuple(results):
        if key.endswith("__asr_edits") and key != "recognized__asr_edits":
            raise ValueError("ASR diagnostic leaked into shared-word experiments")
    selection["search"] = estimate_spec
    save(TRAJECTORY, selection)
    model.update(auxiliary_weights)
    metadata.update(
        margins=package(PREDICTIONS, **results), fit=package(WEIGHTS, **model), cv=package(OOF, **oof),
        audit=sha(TRAJECTORY), contender=selection["contender"], comparator=selection["comparator"],
        train_pairs=selection["eligible_train_pairs"], fit_order=stamp(selection["order"]),
        fold_provenance=stamp(selection["crossed_folds"]), clips=len(ids),
        train_metric={
            key: {field: value[field] for field in ("objective", "lambda", "utility")}
            for key, value in selection["arms"].items()
        },
        scales={key: digest(value) for key, value in model.items() if key.startswith("scale__")},
    )
    readout = Readout.load(WEIGHTS, metadata["fit"], metadata["contender"])
    metadata["single_record_replay"] = {
        name: independently_check(readout, inputs(name), results[name + "__" + metadata["contender"]])
        for name in CONDITIONS
    }
    save(SEAL, metadata)
    print("sealed", sha(SEAL), len(ids), metadata["contender"], metadata["comparator"], flush=True)
