import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from e2v_features import ROOT, V4, V5, datasets, digest, read_turn
from torch.nn.utils.rnn import pad_sequence
from train_causal_v4 import _load_audio_16k, emit_causal_cues_for_indices
from train_v5_ranking import _side_tensors, predict_pair_scores, score_predictions

from adaptive_s2s.causal_prosody import extract_causal_frames, load_causal_student

REFERENCE = Path("experiments/ranking/v5_ranking_metrics.json")
CALIBRATION = Path("out/v5_next/v4.json")
PAIR_CACHE = Path("out/ranking_dataset/v4_features_cache.pt")


def baseline():
    ref = json.loads(REFERENCE.read_text())
    model, q, sha = load_causal_student(V5)
    assert sha == ref["checkpoint_sha256"]
    v4, _, v4_sha = load_causal_student(V4)
    assert v4_sha == ref["metadata"]["frozen_v4_fingerprint"]
    weights = model.state_dict()
    assert all(torch.equal(w, weights[k]) for k, w in v4.state_dict().items())
    return model, q


def pool(states, valid):
    return (states * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)


@torch.inference_mode()
def encode(model, keys, read, name, output=ROOT):
    rows, hashes, lengths, vectors, logits = [], [], [], [], []
    for start in range(0, len(keys), 48):
        batch = []
        for key in keys[start : start + 48]:
            wav = read(key)
            hashes.append(hashlib.sha256(wav).hexdigest())
            frames = torch.from_numpy(extract_causal_frames(wav)[0])
            batch.append(frames[: len(frames) // 4 * 4])
            lengths.append(len(frames) // 4)
        x = pad_sequence(batch, batch_first=True)
        h = model.downsample(model.frame_blocks(model.frame_in(x.transpose(1, 2))))
        stem = model.tick_blocks[:2](h)
        hidden = model.tick_blocks[2:](stem).transpose(1, 2)
        sizes = lengths[start:]
        mask = torch.arange(hidden.shape[1])[None] < torch.tensor(sizes)[:, None]
        vectors.append(pool(hidden, mask))
        logits.append(model.affect_head.forward_spans(hidden, mask)[0])
        rows.extend(s[:, :n].clone() for s, n in zip(stem, sizes, strict=True))
        if start % 960 == 0:
            print(name, start, flush=True)
    stem = pad_sequence([s.T for s in rows], batch_first=True).transpose(1, 2)
    np.savez(
        output / f"causal_{name}.npz",
        stem=stem.numpy(),
        lengths=lengths,
        ids=[json.dumps(k) for k in keys],
        hashes=hashes,
        sha256=digest(V5),
        x=torch.cat(vectors).numpy(),
        logits=torch.cat(logits).numpy(),
    )


def causal_data(name, keys, include_stem=False):
    with np.load(ROOT / f"causal_{name}.npz") as f, np.load(ROOT / f"{name}.npz") as teacher:
        assert f["sha256"] == digest(V5)
        assert np.array_equal(f["ids"], [json.dumps(k) for k in keys])
        assert np.array_equal(f["hashes"], teacher["hashes"])
        if include_stem:
            stem = torch.from_numpy(f["stem"])
            mask = torch.arange(stem.shape[-1])[None] < torch.from_numpy(f["lengths"])[:, None]
            return stem, mask
        return f["x"], f["logits"]


def replay_rank(model, pairs):
    cache = torch.load(PAIR_CACHE, map_location="cpu", weights_only=False)
    assert cache["v4_fingerprint"] == digest(V4)
    saved = {r["pair_id"]: r for r in cache["records"]}
    assert saved.keys() == {r["pair_id"] for r in pairs}
    test = []
    for pair in pairs:
        record = saved[pair["pair_id"]]
        assert all(record[k] == pair[k] for k in ("corpus", "meeting", "speaker", "split", "spans"))
        if pair["split"] == "test":
            test.append(record | pair)
    a, b = predict_pair_scores(model, _side_tensors(test, "a"), _side_tensors(test, "b"))
    scores = score_predictions(test, a - b)
    expected = json.loads(REFERENCE.read_text())["comparisons"]["all_test"]["v5_audio_with_baseline"]
    print("v5", scores, flush=True)
    assert scores == expected
    np.savez(ROOT / "v5_rank.npz", ids=[r["pair_id"] for r in test], diff=a - b)


def replay_affect(model, q, clips):
    ref = json.loads(CALIBRATION.read_text())
    assert ref["sha"] == digest(V4)
    calibrated = replace(q, affect_temperature=ref["temperature"], affect_logit_bias=tuple(ref["bias"]))
    test = [i for i, r in enumerate(clips) if r["split"] == "test"]
    for name, quantiles in [("default", q), ("fitted", calibrated)]:
        pred = emit_causal_cues_for_indices(model, quantiles, clips, test, name)
        (ROOT / f"v5_{name}.json").write_text(
            json.dumps([{k: r[k] for k in ("id", "pred_tone", "evidence")} for r in pred])
        )
        for corpus in ("ravdess", "cremad"):
            subset = [r for r in pred if r["corpus"] == corpus and agreed(r)]
            hits = sum(r["pred_tone"] == r["label"] for r in subset)
            print(name, corpus, len(subset), hits, flush=True)
            assert hits == ref[name][corpus]["correct"]


def agreed(r):
    return r["modal_human_label"] == r["label"] and r["human_agree_acted"] >= 0.5


if __name__ == "__main__":
    torch.set_num_threads(1)
    clips, pairs, turns = datasets()
    model, q = baseline()
    replay_rank(model, pairs)
    encode(model, [r["path"] for r in clips], lambda k: _load_audio_16k(Path(k)), "affect")
    encode(model, turns, read_turn, "turns")
    replay_affect(model, q, clips)
