import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from e2v_causal import baseline
from e2v_distill import ARMS, EPOCHS, SEEDS
from e2v_features import (
    CACHE,
    LABELS,
    REVISION,
    ROOT,
    V5,
    WEIGHTS,
    datasets,
    digest,
    read_turn,
)
from e2v_study import (
    DRAWS,
    bootstrap,
    contrast,
    directions,
    rank_hits,
    save,
    speaker_rows,
)
from train_causal_v4 import _load_audio_16k

from adaptive_s2s.causal_prosody import (
    RANKING_AXES,
    extract_causal_frames,
    extract_ranking_summary,
    load_causal_student,
)


def score_turn(model, q, frames, aux, out, ticks):
    summary, _ = extract_ranking_summary(frames, aux, model, out, q, end_tick=ticks)
    hidden = out["hidden"][:ticks]
    return model.predict_ranking_turn(hidden, summary, np.zeros(hidden.shape[1]), np.zeros_like(summary), 0)


def prefix_values(model, q, wav, ticks):
    frames, aux, _ = extract_causal_frames(wav)
    out = model.predict_events(frames)
    h = out["hidden"]
    aff = model.predict_affect_span(h, 0, ticks)
    return {
        "frames": frames[: ticks * 4],
        **{k: v[:ticks] for k, v in out.items()},
        "unit": list(model.predict_unit_span(h, 0, ticks).values()),
        "stance": list(model.predict_stance_span(h, 0, ticks).values()),
        "affect": [*aff["probs"].values(), aff["valence"], aff["arousal"]],
        "ranking": list(score_turn(model, q, frames, aux, out, ticks).values()),
    }


def check_prefix(model, q, wavs):
    maxima = {}
    for wav in wavs:
        ticks = len(wav) // 1280
        for t in (ticks // 3, 2 * ticks // 3):
            cut = t * 1280
            altered = wav.copy()
            altered[cut:] = np.random.default_rng(37).normal(0, 0.1, len(wav) - cut)
            full = prefix_values(model, q, wav, t)
            for mode, audio in [("altered", altered), ("truncated", wav[:cut])]:
                prefix = prefix_values(model, q, audio, t)
                for k in full:
                    diff = float(np.max(np.abs(np.subtract(full[k], prefix[k]))))
                    assert diff < 1e-4, (mode, k, diff)
                    if mode == "altered":
                        assert diff == 0, (k, diff)
                    maxima[f"{mode}_{k}"] = max(maxima.get(f"{mode}_{k}", 0), diff)
    return maxima


def waveform_audit(name, rows):
    with np.load(ROOT / f"{name}.npz") as teacher, np.load(ROOT / f"causal_{name}.npz") as causal:
        assert teacher["sha256"] == WEIGHTS and causal["sha256"] == digest(V5)
        np.testing.assert_array_equal(teacher["ids"], causal["ids"])
        np.testing.assert_array_equal(teacher["hashes"], causal["hashes"])
        owners = {}
        for h, row in zip(teacher["hashes"], rows, strict=True):
            assert owners.setdefault(h, row["split"]) == row["split"]
        assert np.isfinite(teacher["x"]).all() and np.isfinite(causal["x"]).all()
        return {"n": len(rows), "unique_pcm": len(owners), "batch_checks": teacher["errors"].tolist()}


def transfer(models, test, turns):
    ids = directions(test, turns)
    diffs = {}
    with np.load(ROOT / "causal_turns.npz") as f:
        hashes = f["hashes"]
    unique, inverse = np.unique(ids.ravel(), return_inverse=True)
    inputs = []
    for i in unique:
        wav = read_turn(turns[i])
        assert hashlib.sha256(wav).hexdigest() == hashes[i]
        inputs.append(extract_causal_frames(wav)[:2])
    for name, (model, q) in models.items():
        scores = []
        for frames, aux in inputs:
            out = model.predict_events(frames)
            rank = score_turn(model, q, frames, aux, out, len(out["hidden"]))
            scores.append([rank[f"{axis}_logit"] for axis in RANKING_AXES])
        both = np.asarray(scores)[inverse].reshape(len(test), 2, 2)
        diffs[name] = both[:, 0] - both[:, 1]
        print("cold", name, len(unique), flush=True)
    np.savez(ROOT / "transfer_predictions.npz", ids=[r["pair_id"] for r in test], **diffs)
    results = {}
    for j, axis in enumerate(RANKING_AXES):
        keep = np.array([r[axis] in ("A", "B") for r in test])
        rows = [r for r, use in zip(test, keep, strict=True) if use]
        y = [r[axis] for r in rows]
        hits = {k: rank_hits(y, d[keep, j]) for k, d in diffs.items()}
        for arm in ARMS:
            hits[arm] = np.mean([hits[f"{arm}_{s}"] for s in SEEDS], axis=0)
        report, draws = bootstrap(speaker_rows(rows), hits)
        for k in ("control", "v5"):
            contrast(report, draws, "distilled", k)
        results[axis] = report
    save("transfer", results)


def audit_spans(pairs):
    timelines = json.loads(Path("out/ranking_dataset/speaker_timelines.json").read_text())
    spans = {
        (key, t["turn_index"]): [t["start"], t["end"]] for key, turns in timelines.items() for t in turns
    }
    owners = {}
    for pair in pairs:
        for side, span in enumerate(pair["spans"]):
            if pair["turn_indices"] is not None:
                assert spans[pair["timeline_key"], pair["turn_indices"][side]] == span
            owners[pair["corpus"], pair["meeting"], *span] = pair
    return owners


def verify():
    clips, pairs, turns = datasets()
    test = [p for p in pairs if p["split"] == "test"]
    turn_split = audit_spans(pairs)
    packages = ["numpy", "torch", "scikit-learn", "scipy", "soxr", "soundfile", "PyYAML", "funasr"]
    study = {
        "affect": waveform_audit("affect", clips),
        "turns": waveform_audit("turns", [turn_split[k] for k in turns]),
        "v5_sha256": digest(V5),
        "label_sha256": digest(LABELS),
        "clip_manifest_sha256": digest(CACHE / "affect_meta.json"),
        "teacher_revision": REVISION,
        "teacher_sha256": WEIGHTS,
        "speaker_bootstrap_draws": DRAWS,
        "versions": {package: version(package) for package in packages},
    }
    models = {"v5": baseline()}
    state = models["v5"][0].state_dict()
    study["inference_parameters"] = sum(p.numel() for p in models["v5"][0].parameters())
    wavs = [
        _load_audio_16k(Path(next(r["path"] for r in clips if r["corpus"] == c and r["split"] == "test")))
        for c in ("cremad", "ravdess")
    ]
    for c in ("ami", "sbc"):
        p = next(p for p in test if p["corpus"] == c)
        wavs.append(read_turn((c, p["meeting"], *p["spans"][0])))
    study["checkpoints"] = {}
    for seed in SEEDS:
        initial = []
        for arm in ARMS:
            name = f"{arm}_{seed}"
            path = ROOT / f"{name}.pt"
            model, q, sha = load_causal_student(path)
            details = torch.load(path, weights_only=True, map_location="cpu")["study"]
            assert details["arm"] == arm and details["seed"] == seed and details["init"] == digest(V5)
            assert details["teacher"] == (WEIGHTS if arm == "distilled" else None)
            assert len(details["epochs"]) == EPOCHS
            best = max(details["epochs"], key=lambda e: (e["val_cremad"] + e["val_ravdess"], -e["val_ce"]))
            assert best["epoch"] == details["best_epoch"]
            initial.append(details["initial_batch_ce"])
            assert state.keys() == model.state_dict().keys()
            changed = [k for k, v in model.state_dict().items() if not torch.equal(state[k], v)]
            assert changed == details["changed"] and any(k.startswith("tick_blocks.") for k in changed)
            models[name] = model, q
            maxima = check_prefix(model, q, wavs)
            study["checkpoints"][name] = {"sha256": sha, "max_diff": maxima, "comparisons": len(wavs) * 4}
            print(name, max(maxima.values()), flush=True)
        assert abs(initial[0] - initial[1]) < 1e-5
        assert not torch.equal(*(models[f"{arm}_{seed}"][0].tick_blocks[3].conv1.weight for arm in ARMS))
    save("verification", study)
    transfer(models, test, turns)


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
