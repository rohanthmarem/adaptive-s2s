from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from adaptive_s2s.causal_prosody import (
    V4_CAUSAL_MODEL,
    RANKING_AXES,
    RANKING_SUMMARY_DIM,
    RANKING_SUMMARY_NAMES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    extract_causal_frames,
    extract_ranking_summary,
    get_speaker_ranking_baseline,
    load_causal_student,
    update_speaker_ranking_baseline,
)
from adaptive_s2s.delivery_model import RATE, STEPS

AMI_ROOT = Path("data/conversation")
SBC_ROOT = Path("data/conversation/sbc")
ES_CORPUS_ROOT = Path("out/v5_next/Corpus_Globalv1")
MAX_TICKS = 84
FILLER_TOKENS = {"um", "uh", "er", "erm", "mm", "hmm", "uh-huh", "mm-hmm"}


def _load_slice(corpus: str, meeting: str, start: float, end: float) -> np.ndarray:
    wav_path = (
        AMI_ROOT / "audio" / f"{meeting}.Mix-Headset.wav"
        if corpus == "ami"
        else SBC_ROOT / "audio" / f"{meeting}.wav"
    )
    with sf.SoundFile(wav_path) as f:
        f.seek(round(start * f.samplerate))
        x = f.read(round((end - start) * f.samplerate), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def _pad_ticks(h: np.ndarray, max_ticks: int = MAX_TICKS) -> tuple[np.ndarray, np.ndarray]:
    t = min(len(h), max_ticks)
    out = np.zeros((max_ticks, h.shape[1]), dtype=np.float16)
    mask = np.zeros(max_ticks, dtype=np.bool_)
    if t > 0:
        out[:t] = h[-t:].astype(np.float16)
        mask[:t] = True
    return out, mask


def extract_or_load_pair_cache(
    rankings_path: Path,
    timelines_path: Path,
    v4_path: Path,
    cache_path: Path,
) -> dict:
    if cache_path.is_file():
        payload = torch.load(cache_path, weights_only=False, map_location="cpu")
        rankings = json.loads(rankings_path.read_text())
        by_id = {p["pair_id"]: p for p in rankings["pairs"]}
        for rec in payload["records"]:
            src = by_id.get(rec["pair_id"])
            if src is not None:
                rec["hesitation"] = src["hesitation"]
                rec["urgency"] = src["urgency"]
        return payload

    rankings = json.loads(rankings_path.read_text())
    timelines = json.loads(timelines_path.read_text())
    student, quantiles, v4_fp = load_causal_student(v4_path)
    student.eval()

    needed_keys = {p["timeline_key"] for p in rankings["pairs"]}
    turn_cache: dict[tuple[str, int], dict] = {}

    prior_states = {}
    ad_hoc_keys = {p["timeline_key"] for p in rankings["pairs"] if p.get("turn_indices") is None}
    for key in sorted(needed_keys):
        turns = timelines.get(key)
        if not turns:
            continue
        corpus, meeting, _speaker = key.split(":", 2)
        state = CausalAcousticState()
        for t in turns:
            x = _load_slice(corpus, meeting, float(t["start"]), float(t["end"]))
            if len(x) < STEPS * 320:
                continue
            frames, aux, _ = extract_causal_frames(x, state.clone())
            if len(frames) < STEPS:
                continue
            pred = student.predict_events(frames)
            hidden = pred["hidden"]
            summary, mean_tick = extract_ranking_summary(frames, aux, student, pred, quantiles)
            h_base, u_base, has_hist = get_speaker_ranking_baseline(state, tick_dim=hidden.shape[1])

            an_cold = CausalProsodyAnalyzer(student=student, quantiles=quantiles)
            words = [(w[0], float(w[1]), float(w[2])) for w in t.get("words", [])] if t.get("words") else None
            tp_cold = an_cold.analyze(x, t.get("text", ""), words)

            an_hist = CausalProsodyAnalyzer(student=student, quantiles=quantiles)
            an_hist.state = state
            tp_hist = an_hist.analyze(x, t.get("text", ""), words)

            h_pad, mask = _pad_ticks(hidden)
            turn_cache[(key, int(t["turn_index"]))] = {
                "h": h_pad,
                "mask": mask,
                "summary": summary.astype(np.float32),
                "h_base": h_base.astype(np.float32),
                "u_base": u_base.astype(np.float32),
                "has_hist": float(has_hist),
                "v4_hes_cold": float(tp_cold.hesitation_score),
                "v4_act_cold": float(tp_cold.activation_score),
                "v4_hes_hist": float(tp_hist.hesitation_score),
                "v4_act_hist": float(tp_hist.activation_score),
                "v4_arousal": float(summary[55]),
                "v4_disfl": float(summary[45]),
                "v4_filler_max": float(summary[34]),
            }
            if tp_hist.spans and tp_hist.spans[-1].evidence == "good":
                update_speaker_ranking_baseline(state, mean_tick, summary)
            if key in ad_hoc_keys:
                prior_states[(key, int(t["turn_index"]))] = state.clone()

    def _extract_ad_hoc(corpus: str, meeting: str, key: str, start: float, end: float) -> dict:
        turns = timelines.get(key, [])
        state = CausalAcousticState()
        for t in turns:
            if float(t["end"]) >= start - 0.1:
                break
            state = prior_states.get((key, int(t["turn_index"])), state)
        x = _load_slice(corpus, meeting, start, end)
        frames, aux, _ = extract_causal_frames(x, state.clone())
        pred = student.predict_events(frames)
        hidden = pred["hidden"]
        summary, _ = extract_ranking_summary(frames, aux, student, pred, quantiles)
        h_base, u_base, has_hist = get_speaker_ranking_baseline(state, tick_dim=hidden.shape[1])
        an_cold = CausalProsodyAnalyzer(student=student, quantiles=quantiles)
        tp_cold = an_cold.analyze(x, "speech clip", None)
        an_hist = CausalProsodyAnalyzer(student=student, quantiles=quantiles)
        an_hist.state = state.clone()
        tp_hist = an_hist.analyze(x, "speech clip", None)
        h_pad, mask = _pad_ticks(hidden)
        return {
            "h": h_pad,
            "mask": mask,
            "summary": summary.astype(np.float32),
            "h_base": h_base.astype(np.float32),
            "u_base": u_base.astype(np.float32),
            "has_hist": float(has_hist),
            "v4_hes_cold": float(tp_cold.hesitation_score),
            "v4_act_cold": float(tp_cold.activation_score),
            "v4_hes_hist": float(tp_hist.hesitation_score),
            "v4_act_hist": float(tp_hist.activation_score),
            "v4_arousal": float(summary[55]),
            "v4_disfl": float(summary[45]),
            "v4_filler_max": float(summary[34]),
        }

    records = []
    for p in rankings["pairs"]:
        key = p["timeline_key"]
        t_idx = p.get("turn_indices")
        sides = []
        for slot in (0, 1):
            if t_idx is not None and (key, int(t_idx[slot])) in turn_cache:
                sides.append(turn_cache[(key, int(t_idx[slot]))])
            else:
                s, e = float(p["spans"][slot][0]), float(p["spans"][slot][1])
                sides.append(_extract_ad_hoc(p["corpus"], p["meeting"], key, s, e))
        records.append(
            {
                "pair_id": p["pair_id"],
                "corpus": p["corpus"],
                "split": p["split"],
                "meeting": p["meeting"],
                "speaker": p["speaker"],
                "spans": p["spans"],
                "texts": p.get("texts"),
                "sbc_labels": p.get("sbc_labels"),
                "source_batch": p.get("source_batch", "scaled"),
                "hesitation": p["hesitation"],
                "urgency": p["urgency"],
                "a": sides[0],
                "b": sides[1],
            }
        )

    payload = {"v4_fingerprint": v4_fp, "records": records}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


def _side_tensors(records: list[dict], side: str, use_history: bool = True) -> dict[str, torch.Tensor]:
    h = torch.from_numpy(np.stack([r[side]["h"].astype(np.float32) for r in records]))
    mask = torch.from_numpy(np.stack([r[side]["mask"] for r in records]))
    summary = torch.from_numpy(np.stack([r[side]["summary"] for r in records]))
    if use_history:
        h_base = torch.from_numpy(np.stack([r[side]["h_base"] for r in records]))
        u_base = torch.from_numpy(np.stack([r[side]["u_base"] for r in records]))
        has_hist = torch.tensor([[r[side]["has_hist"]] for r in records], dtype=torch.float32)
    else:
        h_base = torch.zeros((len(records), h.shape[-1]), dtype=torch.float32)
        u_base = torch.zeros((len(records), summary.shape[-1]), dtype=torch.float32)
        has_hist = torch.zeros((len(records), 1), dtype=torch.float32)
    return {
        "h": h,
        "mask": mask,
        "summary": summary,
        "h_base": h_base,
        "u_base": u_base,
        "has_hist": has_hist,
    }


def _turn_vec184(side_dict: dict) -> np.ndarray:
    h = side_dict["h"].astype(np.float32)[side_dict["mask"]]
    return np.concatenate([side_dict["summary"], h.mean(axis=0)]).astype(np.float32)


def _base_vec184(side_dict: dict) -> np.ndarray:
    return np.concatenate([side_dict["u_base"], side_dict["h_base"]]).astype(np.float32)


def _fit_convex_axis_weight(
    x_a: np.ndarray,
    x_b: np.ndarray,
    labels: list[str],
    l2_reg: float,
    tie_weight: float,
) -> np.ndarray:
    diff = x_a - x_b
    y_vals, w_vals, keep = [], [], []
    for i, lbl in enumerate(labels):
        if lbl == "A":
            keep.append(i)
            y_vals.append(1.0)
            w_vals.append(1.0)
        elif lbl == "B":
            keep.append(i)
            y_vals.append(0.0)
            w_vals.append(1.0)
        elif lbl == "tie" and tie_weight > 0.0:
            keep.append(i)
            y_vals.append(0.5)
            w_vals.append(tie_weight)
    D = torch.from_numpy(diff[keep].astype(np.float32))
    Y = torch.tensor(y_vals, dtype=torch.float32)
    W = torch.tensor(w_vals, dtype=torch.float32)
    D_sym = torch.cat([D, -D], dim=0)
    Y_sym = torch.cat([Y, 1.0 - Y], dim=0)
    W_sym = torch.cat([W, W], dim=0)
    w_sum = W_sym.sum().clamp_min(1.0)

    theta = torch.zeros(D.shape[1], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=120, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = D_sym @ theta
        loss = (F.binary_cross_entropy_with_logits(logits, Y_sym, reduction="none") * W_sym).sum() / w_sum
        loss = loss + 0.5 * l2_reg * (theta * theta).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return theta.detach().cpu().numpy().astype(np.float32)


def train_convex_ranking_head(
    v4_path: Path,
    train_records: list[dict],
    val_records: list[dict],
    *,
    use_history: bool = True,
    shuffle_labels: bool = False,
    seed: int = 42,
    fixed_tuning: dict | None = None,
) -> tuple[CausalProsodyStudent, dict]:
    base_obj = torch.load(v4_path, weights_only=True, map_location="cpu")
    model = CausalProsodyStudent(
        in_features=int(base_obj.get("in_features", 42)),
        frame_dim=int(base_obj.get("frame_dim", 96)),
        tick_dim=int(base_obj.get("tick_dim", 128)),
        teacher_dim=int(base_obj.get("teacher_dim", 768)),
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
        with_ranking_head=True,
        ranking_summary_dim=RANKING_SUMMARY_DIM,
    )
    missing, unexpected = model.load_state_dict(base_obj["weights"], strict=False)
    if unexpected or any(not m.startswith("ranking_head.") for m in missing):
        raise RuntimeError(f"Unexpected v4 weight mismatch: missing={missing}, unexpected={unexpected}")
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("ranking_head.")

    tr_recs = copy.deepcopy(train_records)
    if shuffle_labels:
        rng = random.Random(seed + 999)
        for ax in RANKING_AXES:
            vals = [r[ax] for r in tr_recs]
            rng.shuffle(vals)
            for r, v in zip(tr_recs, vals, strict=True):
                r[ax] = v

    Xa_tr = np.stack([_turn_vec184(r["a"]) for r in tr_recs])
    Xb_tr = np.stack([_turn_vec184(r["b"]) for r in tr_recs])
    all_tr = np.concatenate([Xa_tr, Xb_tr], axis=0)
    feat_mean = all_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(all_tr.std(axis=0), 1e-3).astype(np.float32)

    norm = lambda x: np.clip((x - feat_mean) / feat_std, -5.0, 5.0).astype(np.float32)
    Na_tr, Nb_tr = norm(Xa_tr), norm(Xb_tr)
    Na_va = norm(np.stack([_turn_vec184(r["a"]) for r in val_records]))
    Nb_va = norm(np.stack([_turn_vec184(r["b"]) for r in val_records]))
    Ba_va = norm(np.stack([_base_vec184(r["a"]) for r in val_records]))
    Bb_va = norm(np.stack([_base_vec184(r["b"]) for r in val_records]))
    ha_va = np.array([r["a"]["has_hist"] for r in val_records], dtype=np.float32)
    hb_va = np.array([r["b"]["has_hist"] for r in val_records], dtype=np.float32)

    weights = np.zeros((2, Na_tr.shape[1]), dtype=np.float32)
    gammas = [0.0, 0.0]
    tuning = {}

    gamma_grid = (0.0, 0.2, 0.35, 0.5) if use_history else (0.0,)
    l2_grid = (0.005, 0.02, 0.05, 0.12, 0.25, 0.5, 1.0)
    tie_grid = (0.0, 0.15)

    for k, ax in enumerate(RANKING_AXES):
        tr_lbls = [r[ax] for r in tr_recs]
        va_idx = [i for i, r in enumerate(val_records) if r[ax] in ("A", "B")]
        y_va = np.array([1 if val_records[i][ax] == "A" else 0 for i in va_idx])
        if fixed_tuning is not None:
            cfg = fixed_tuning[ax]
            w_k = _fit_convex_axis_weight(
                Na_tr, Nb_tr, tr_lbls, l2_reg=float(cfg["l2_reg"]), tie_weight=float(cfg["tie_weight"])
            )
            g = float(cfg["baseline_gamma"]) if use_history else 0.0
            sa = Na_va[va_idx] @ w_k
            sb = Nb_va[va_idx] @ w_k
            ba = Ba_va[va_idx] @ w_k
            bb = Bb_va[va_idx] @ w_k
            diff = (sa - g * ha_va[va_idx] * ba) - (sb - g * hb_va[va_idx] * bb)
            auc = float(roc_auc_score(y_va, diff)) if len(set(y_va)) == 2 else 0.5
            acc = float(((diff > 0) == y_va).mean())
            best = (auc, acc, float(cfg["l2_reg"]), float(cfg["tie_weight"]), g, w_k)
        else:
            best = (-1.0, 0.0, 0.1, 0.0, 0.0, None)
            for l2 in l2_grid:
                for tw in tie_grid:
                    w_k = _fit_convex_axis_weight(Na_tr, Nb_tr, tr_lbls, l2_reg=l2, tie_weight=tw)
                    sa = Na_va[va_idx] @ w_k
                    sb = Nb_va[va_idx] @ w_k
                    ba = Ba_va[va_idx] @ w_k
                    bb = Bb_va[va_idx] @ w_k
                    for g in gamma_grid:
                        diff = (sa - g * ha_va[va_idx] * ba) - (sb - g * hb_va[va_idx] * bb)
                        auc = float(roc_auc_score(y_va, diff)) if len(set(y_va)) == 2 else 0.5
                        acc = float(((diff > 0) == y_va).mean())
                        if auc > best[0]:
                            best = (auc, acc, l2, tw, g, w_k)
        weights[k] = best[5]
        gammas[k] = best[4]
        tuning[ax] = {
            "val_auc": round(best[0], 4),
            "val_acc": round(best[1], 4),
            "l2_reg": best[2],
            "tie_weight": best[3],
            "baseline_gamma": best[4],
        }

    biases = np.zeros(2, dtype=np.float32)
    calibrated_thresholds = {}
    for k, ax in enumerate(RANKING_AXES):
        w_k = weights[k]
        g = gammas[k]
        raw_a = Na_va @ w_k - g * ha_va * (Ba_va @ w_k)
        raw_b = Nb_va @ w_k - g * hb_va * (Bb_va @ w_k)
        all_va_scores = np.concatenate([raw_a, raw_b])
        med = float(np.median(all_va_scores))
        biases[k] = -med
        centered_a = 1.0 / (1.0 + np.exp(-(raw_a + biases[k])))
        centered_b = 1.0 / (1.0 + np.exp(-(raw_b + biases[k])))
        all_probs = np.concatenate([centered_a, centered_b])
        pos_probs, neg_probs = [], []
        for i, r in enumerate(val_records):
            v = r[ax]
            if v == "A":
                pos_probs.append(float(centered_a[i]))
                neg_probs.append(float(centered_b[i]))
            elif v == "B":
                pos_probs.append(float(centered_b[i]))
                neg_probs.append(float(centered_a[i]))
        best_thr, best_f1 = 0.58, -1.0
        for q_pct in (70, 74, 78, 82, 85):
            thr = max(0.58, float(np.percentile(all_probs, q_pct)))
            tp = sum(p >= thr for p in pos_probs)
            fp = sum(p >= thr for p in neg_probs)
            fn = len(pos_probs) - tp
            f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        calibrated_thresholds[f"ranking_{ax}_high_thr"] = round(float(best_thr), 4)
        tuning[ax]["val_median_bias"] = round(float(biases[k]), 4)
        tuning[ax]["val_high_thr"] = round(float(best_thr), 4)
        tuning[ax]["val_high_fire_rate"] = round(float((all_probs >= best_thr).mean()), 4)

    assert model.ranking_head is not None
    model.ranking_head.set_feature_stats(feat_mean, feat_std)
    model.ranking_head.set_baseline_gamma(gammas)
    with torch.no_grad():
        model.ranking_head.proj.weight.copy_(torch.from_numpy(weights))
        model.ranking_head.proj.bias.copy_(torch.from_numpy(biases))
    model.eval()

    for k, v in base_obj["weights"].items():
        if not torch.equal(model.state_dict()[k], v):
            raise RuntimeError(f"Frozen v4 parameter mutated: {k}")

    top_features = {}
    feat_names = list(RANKING_SUMMARY_NAMES) + [f"v4_tick_{i}" for i in range(128)]
    for k, ax in enumerate(RANKING_AXES):
        w = weights[k]
        order = np.argsort(w)
        top_features[ax] = {
            "top_positive": [(feat_names[int(i)], round(float(w[int(i)]), 4)) for i in order[-8:][::-1]],
            "top_negative": [(feat_names[int(i)], round(float(w[int(i)]), 4)) for i in order[:8]],
        }

    return model, {"tuning": tuning, "top_features": top_features, "calibrated_thresholds": calibrated_thresholds}


@torch.inference_mode()
def predict_pair_scores(
    model: CausalProsodyStudent,
    side_a: dict[str, torch.Tensor],
    side_b: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    head = model.ranking_head
    assert head is not None
    head.eval()
    sa = head.forward_turns(
        side_a["h"],
        side_a["mask"],
        side_a["summary"],
        side_a["h_base"],
        side_a["u_base"],
        side_a["has_hist"],
    )
    sb = head.forward_turns(
        side_b["h"],
        side_b["mask"],
        side_b["summary"],
        side_b["h_base"],
        side_b["u_base"],
        side_b["has_hist"],
    )
    return sa.cpu().numpy(), sb.cpu().numpy()


def score_predictions(records: list[dict], diff_scores: np.ndarray) -> dict:
    out = {}
    for k, ax in enumerate(RANKING_AXES):
        y_true, scores = [], []
        hits = 0.0
        for r, d in zip(records, diff_scores[:, k], strict=True):
            v = r[ax]
            if v not in ("A", "B"):
                continue
            yt = 1 if v == "A" else 0
            y_true.append(yt)
            scores.append(float(d))
            if abs(float(d)) < 1e-12:
                hits += 0.5
            elif (d > 0 and yt == 1) or (d < 0 and yt == 0):
                hits += 1.0
        n = len(y_true)
        acc = hits / n if n else None
        auc = float(roc_auc_score(y_true, scores)) if n >= 2 and len(set(y_true)) == 2 else None
        out[ax] = {
            "n": n,
            "acc": None if acc is None else round(acc, 4),
            "auc": None if auc is None else round(auc, 4),
        }
    return out


def speaker_cluster_bootstrap(
    records: list[dict],
    diff_new: np.ndarray,
    diff_base: np.ndarray,
    axis_idx: int,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    ax = RANKING_AXES[axis_idx]
    by_spk: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r, dn, db in zip(records, diff_new[:, axis_idx], diff_base[:, axis_idx], strict=True):
        v = r[ax]
        if v not in ("A", "B"):
            continue
        yt = 1 if v == "A" else 0
        hn = 0.5 if abs(float(dn)) < 1e-12 else float((dn > 0) == (yt == 1))
        hb = 0.5 if abs(float(db)) < 1e-12 else float((db > 0) == (yt == 1))
        by_spk[f"{r['corpus']}:{r['speaker']}"].append((hn, hb))
    speakers = sorted(by_spk.keys())
    if not speakers:
        return {"n": 0, "n_speakers": 0}
    new_hits = np.array([sum(x[0] for x in by_spk[s]) for s in speakers], dtype=np.float64)
    base_hits = np.array([sum(x[1] for x in by_spk[s]) for s in speakers], dtype=np.float64)
    counts = np.array([len(by_spk[s]) for s in speakers], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(speakers), size=(n_boot, len(speakers)))
    tot = counts[idx].sum(axis=1)
    acc_new_b = new_hits[idx].sum(axis=1) / tot
    acc_base_b = base_hits[idx].sum(axis=1) / tot
    delta_b = acc_new_b - acc_base_b
    return {
        "n": int(counts.sum()),
        "n_speakers": len(speakers),
        "new_acc": round(float(new_hits.sum() / counts.sum()), 4),
        "base_acc": round(float(base_hits.sum() / counts.sum()), 4),
        "delta_acc": round(float((new_hits.sum() - base_hits.sum()) / counts.sum()), 4),
        "delta_ci95": [round(float(x), 4) for x in np.quantile(delta_b, [0.025, 0.975])],
        "new_ci95": [round(float(x), 4) for x in np.quantile(acc_new_b, [0.025, 0.975])],
        "base_ci95": [round(float(x), 4) for x in np.quantile(acc_base_b, [0.025, 0.975])],
    }


def _v4_baseline_diffs(records: list[dict], mode: str = "runtime_cold") -> np.ndarray:
    diffs = np.zeros((len(records), 2), dtype=np.float32)
    for i, r in enumerate(records):
        if mode == "runtime_cold":
            diffs[i, 0] = r["a"]["v4_hes_cold"] - r["b"]["v4_hes_cold"]
            diffs[i, 1] = r["a"]["v4_act_cold"] - r["b"]["v4_act_cold"]
        elif mode == "runtime_hist":
            diffs[i, 0] = r["a"]["v4_hes_hist"] - r["b"]["v4_hes_hist"]
            diffs[i, 1] = r["a"]["v4_act_hist"] - r["b"]["v4_act_hist"]
        elif mode == "best_v4_subhead":
            diffs[i, 0] = r["a"]["v4_filler_max"] - r["b"]["v4_filler_max"]
            diffs[i, 1] = r["a"]["v4_arousal"] - r["b"]["v4_arousal"]
    return diffs


def fit_transcript_only_baseline(
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict]:
    tr_text = [r for r in train_records if r.get("texts")]
    va_text = [r for r in val_records if r.get("texts")]
    corpus_docs = [t for r in tr_text for t in r["texts"]]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, token_pattern=r"(?u)\b\w+\b")
    vec.fit(corpus_docs)

    hedges = FILLER_TOKENS | {"like", "well", "sort", "kind", "maybe", "guess", "probably"}

    def _lex_feats(text: str, dur: float) -> np.ndarray:
        toks = text.lower().split()
        n = len(toks)
        n_fill = sum(1 for w in toks if w.strip(".,?!") in hedges)
        n_rep = sum(1 for i in range(1, n) if toks[i] == toks[i - 1])
        wps = n / max(dur, 0.2)
        return np.array([n, n_fill, n_fill / max(1, n), n_rep, wps], dtype=np.float32)

    def _pair_X(recs: list[dict]) -> np.ndarray:
        ta = [r["texts"][0] if r.get("texts") else "" for r in recs]
        tb = [r["texts"][1] if r.get("texts") else "" for r in recs]
        xa = vec.transform(ta).toarray()
        xb = vec.transform(tb).toarray()
        la = np.stack([_lex_feats(ta[i], r["spans"][0][1] - r["spans"][0][0]) for i, r in enumerate(recs)])
        lb = np.stack([_lex_feats(tb[i], r["spans"][1][1] - r["spans"][1][0]) for i, r in enumerate(recs)])
        return np.concatenate([xa - xb, la - lb], axis=1)

    X_tr = _pair_X(tr_text)
    X_va = _pair_X(va_text)
    X_te = _pair_X(test_records)

    diffs_va = np.zeros((len(va_text), 2), dtype=np.float32)
    diffs_te = np.zeros((len(test_records), 2), dtype=np.float32)
    best_cs = {}
    for k, ax in enumerate(RANKING_AXES):
        tr_idx = [i for i, r in enumerate(tr_text) if r[ax] in ("A", "B")]
        va_idx = [i for i, r in enumerate(va_text) if r[ax] in ("A", "B")]
        y_tr = np.array([1 if tr_text[i][ax] == "A" else 0 for i in tr_idx])
        y_va = np.array([1 if va_text[i][ax] == "A" else 0 for i in va_idx])
        X_tr_k = np.concatenate([X_tr[tr_idx], -X_tr[tr_idx]], axis=0)
        y_tr_k = np.concatenate([y_tr, 1 - y_tr], axis=0)
        best_c, best_auc, best_clf = 1.0, -1.0, None
        for c in (0.05, 0.2, 1.0, 4.0):
            clf = LogisticRegression(C=c, max_iter=1000, fit_intercept=False)
            clf.fit(X_tr_k, y_tr_k)
            p_va = clf.decision_function(X_va[va_idx])
            auc = float(roc_auc_score(y_va, p_va)) if len(set(y_va)) == 2 else 0.5
            if auc > best_auc:
                best_auc, best_c, best_clf = auc, c, clf
        best_cs[ax] = {"C": best_c, "val_auc": round(best_auc, 4)}
        diffs_va[:, k] = best_clf.decision_function(X_va)
        diffs_te[:, k] = best_clf.decision_function(X_te)

    return diffs_va, diffs_te, best_cs


@torch.inference_mode()
def evaluate_human_sbc_transfer(model: CausalProsodyStudent, test_records: list[dict]) -> dict:
    sbc_test = [r for r in test_records if r["corpus"] == "sbc" and r.get("sbc_labels")]
    if not sbc_test:
        return {}
    cues = ("laugh", "filler", "inhale", "lengthening", "cutoff", "appeal")
    sa = _side_tensors(sbc_test, "a", use_history=True)
    sb = _side_tensors(sbc_test, "b", use_history=True)
    pa, pb = predict_pair_scores(model, sa, sb)
    v5_hes = np.concatenate([pa[:, 0], pb[:, 0]])
    v4_hes = np.array([r["a"]["v4_hes_hist"] for r in sbc_test] + [r["b"]["v4_hes_hist"] for r in sbc_test])
    v4_cold = np.array([r["a"]["v4_hes_cold"] for r in sbc_test] + [r["b"]["v4_hes_cold"] for r in sbc_test])
    labels = np.array([r["sbc_labels"][0] for r in sbc_test] + [r["sbc_labels"][1] for r in sbc_test])
    any_hes = (labels[:, 1:6].sum(axis=1) > 0).astype(np.int32)
    res = {"n_clips": len(v5_hes), "n_speakers": len({r["speaker"] for r in sbc_test})}
    for name, y in [("any_hes_cue", any_hes), *[(cues[i], labels[:, i]) for i in range(1, 6)]]:
        if 0 < y.sum() < len(y):
            res[name] = {
                "pos": int(y.sum()),
                "v4_hist_auc": round(float(roc_auc_score(y, v4_hes)), 4),
                "v4_cold_auc": round(float(roc_auc_score(y, v4_cold)), 4),
                "v5_auc": round(float(roc_auc_score(y, v5_hes)), 4),
                "v4_hist_ap": round(float(average_precision_score(y, v4_hes)), 4),
                "v5_ap": round(float(average_precision_score(y, v5_hes)), 4),
            }
    return res


@torch.inference_mode()
def evaluate_escorpus_pe_transfer(model: CausalProsodyStudent, quantiles) -> dict:
    if not ES_CORPUS_ROOT.is_dir():
        return {}
    wavs = sorted(ES_CORPUS_ROOT.glob("Audio*/*.wav"))
    if not wavs:
        return {}
    pat = re.compile(r"Audio(\d+)_\d+-(\d+)-(\d+)-(\d+)\.wav$")
    rows = []
    for w in wavs:
        m = pat.search(w.name)
        if not m:
            continue
        src_id, val, aro = int(m[1]), int(m[2]), int(m[3])
        x, sr = sf.read(w, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != RATE:
            x = soxr.resample(x, sr, RATE).astype(np.float32)
        if len(x) < STEPS * 320:
            continue
        frames, aux, _ = extract_causal_frames(x, CausalAcousticState())
        if len(frames) < STEPS:
            continue
        pred = model.predict_events(frames)
        hidden = pred["hidden"]
        summary, _ = extract_ranking_summary(frames, aux, model, pred, quantiles)
        r_out = model.predict_ranking_turn(
            hidden,
            summary,
            np.zeros(hidden.shape[1], dtype=np.float32),
            np.zeros(RANKING_SUMMARY_DIM, dtype=np.float32),
            0.0,
        )
        an_v4 = CausalProsodyAnalyzer(student=model, quantiles=quantiles)
        an_v4.student = None
        rows.append(
            {
                "source": src_id,
                "valence": val,
                "arousal": aro,
                "v5_urgency": r_out["urgency_logit"],
                "v5_hesitation": r_out["hesitation_logit"],
                "v4_arousal": float(summary[55]),
            }
        )
    if not rows:
        return {}
    sources = np.array([r["source"] for r in rows])
    y_aro = np.array([r["arousal"] for r in rows], dtype=np.float64)
    s_v5 = np.array([r["v5_urgency"] for r in rows], dtype=np.float64)
    s_v4 = np.array([r["v4_arousal"] for r in rows], dtype=np.float64)

    def _demean(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        for src in np.unique(sources):
            mask = sources == src
            out[mask] -= out[mask].mean()
        return out

    y_dm, v5_dm, v4_dm = _demean(y_aro), _demean(s_v5), _demean(s_v4)
    uniq_src = np.unique(sources)
    rng = np.random.default_rng(42)
    boot_d = []
    for _ in range(4000):
        pick = rng.choice(uniq_src, size=len(uniq_src), replace=True)
        idx = np.concatenate([np.flatnonzero(sources == s) for s in pick])
        r5 = spearmanr(y_dm[idx], v5_dm[idx]).statistic
        r4 = spearmanr(y_dm[idx], v4_dm[idx]).statistic
        if np.isfinite(r5) and np.isfinite(r4):
            boot_d.append(r5 - r4)
    return {
        "n_clips": len(rows),
        "n_sources": int(len(uniq_src)),
        "overall_arousal_spearman": {
            "v5_urgency": round(float(spearmanr(y_aro, s_v5).statistic), 4),
            "v4_arousal": round(float(spearmanr(y_aro, s_v4).statistic), 4),
        },
        "within_source_arousal_spearman": {
            "v5_urgency": round(float(spearmanr(y_dm, v5_dm).statistic), 4),
            "v4_arousal": round(float(spearmanr(y_dm, v4_dm).statistic), 4),
            "delta_ci95": [round(float(x), 4) for x in np.quantile(boot_d, [0.025, 0.975])],
        },
    }


def evaluate_neon_consensus_subset(
    test_records: list[dict],
    diff_v5: np.ndarray,
    diff_v4: np.ndarray,
    diff_text: np.ndarray,
    audit_path: Path,
) -> dict:
    if not audit_path.is_file():
        return {}
    audit = json.loads(audit_path.read_text())
    audit_by_id = {p["pair_id"]: p for p in audit["pairs"]}
    out = {}
    for k, ax in enumerate(RANKING_AXES):
        idx = []
        for i, r in enumerate(test_records):
            a = audit_by_id.get(r["pair_id"])
            if a is None:
                continue
            la, ln = a["astra"][ax], a["neon"][ax]
            if la in ("A", "B") and la == ln:
                idx.append(i)
        if not idx:
            continue
        sub = [test_records[i] for i in idx]
        out[ax] = {
            "n_consensus": len(sub),
            "v5_audio": score_predictions(sub, diff_v5[idx])[ax],
            "v4_runtime": score_predictions(sub, diff_v4[idx])[ax],
            "transcript_only": score_predictions(sub, diff_text[idx])[ax],
        }
    return out


def save_v5_checkpoint(
    model: CausalProsodyStudent,
    v4_path: Path,
    out_path: Path,
    metadata: dict,
    extra_quantiles: dict | None = None,
) -> str:
    base_obj = torch.load(v4_path, weights_only=True, map_location="cpu")
    q_dict = dict(base_obj.get("quantiles", {}))
    if extra_quantiles:
        q_dict.update(extra_quantiles)
    ckpt = {
        "version": "causal_prosody_v5_rank",
        "in_features": int(base_obj.get("in_features", 42)),
        "frame_dim": int(base_obj.get("frame_dim", 96)),
        "tick_dim": int(base_obj.get("tick_dim", 128)),
        "teacher_dim": int(base_obj.get("teacher_dim", 768)),
        "with_unit_head": True,
        "with_stance_head": True,
        "with_overlap_head": True,
        "with_affect_head": True,
        "with_ranking_head": True,
        "ranking_summary_dim": RANKING_SUMMARY_DIM,
        "quantiles": q_dict,
        "ranking_metadata": metadata,
        "weights": model.state_dict(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def run_all(args: argparse.Namespace) -> dict:
    payload = extract_or_load_pair_cache(args.rankings, args.timelines, args.v4, args.cache)
    records = payload["records"]
    train_all = [r for r in records if r["split"] == "train"]
    val_all = [r for r in records if r["split"] == "validation"]
    test_all = [r for r in records if r["split"] == "test"]

    train_spks = {(r["corpus"], r["speaker"]) for r in train_all}
    val_spks = {(r["corpus"], r["speaker"]) for r in val_all}
    test_spks = {(r["corpus"], r["speaker"]) for r in test_all}
    assert not (train_spks & val_spks)
    assert not (train_spks & test_spks)
    assert not (val_spks & test_spks)

    time_order_check = {}
    for ax in RANKING_AXES:
        ok = tot = 0
        for r in test_all:
            if r[ax] not in ("A", "B"):
                continue
            tot += 1
            later = "A" if r["spans"][0][0] > r["spans"][1][0] else "B"
            if later == r[ax]:
                ok += 1
        time_order_check[ax] = {"later_matches_winner": ok, "total": tot, "rate": round(ok / max(1, tot), 4)}

    model_v5, v5_info = train_convex_ranking_head(args.v4, train_all, val_all, use_history=True, shuffle_labels=False)
    model_cold, cold_info = train_convex_ranking_head(args.v4, train_all, val_all, use_history=False, shuffle_labels=False)
    model_shuf, _ = train_convex_ranking_head(
        args.v4, train_all, val_all, use_history=True, shuffle_labels=True, seed=42, fixed_tuning=v5_info["tuning"]
    )

    ami_train = [r for r in train_all if r["corpus"] == "ami"]
    ami_val = [r for r in val_all if r["corpus"] == "ami"]
    sbc_train = [r for r in train_all if r["corpus"] == "sbc"]
    sbc_val = [r for r in val_all if r["corpus"] == "sbc"]
    ami_only_m, _ = train_convex_ranking_head(args.v4, ami_train, ami_val, use_history=True)
    sbc_only_m, _ = train_convex_ranking_head(args.v4, sbc_train, sbc_val, use_history=True)

    va_a = _side_tensors(val_all, "a", use_history=True)
    va_b = _side_tensors(val_all, "b", use_history=True)
    te_a = _side_tensors(test_all, "a", use_history=True)
    te_b = _side_tensors(test_all, "b", use_history=True)
    te_a_cold = _side_tensors(test_all, "a", use_history=False)
    te_b_cold = _side_tensors(test_all, "b", use_history=False)

    v5_va_a, v5_va_b = predict_pair_scores(model_v5, va_a, va_b)
    v5_va_diff = v5_va_a - v5_va_b
    v5_te_a, v5_te_b = predict_pair_scores(model_v5, te_a, te_b)
    v5_te_diff = v5_te_a - v5_te_b

    cold_a, cold_b = predict_pair_scores(model_cold, te_a_cold, te_b_cold)
    cold_diff = cold_a - cold_b

    shuf_a, shuf_b = predict_pair_scores(model_shuf, te_a, te_b)
    shuf_diff = shuf_a - shuf_b

    ao_a, ao_b = predict_pair_scores(ami_only_m, te_a, te_b)
    ao_diff = ao_a - ao_b
    so_a, so_b = predict_pair_scores(sbc_only_m, te_a, te_b)
    so_diff = so_a - so_b

    text_va_diff, text_te_diff, text_meta = fit_transcript_only_baseline(train_all, val_all, test_all)

    fusion_te_diff = np.zeros_like(v5_te_diff)
    fusion_weights = {}
    for k, ax in enumerate(RANKING_AXES):
        va_idx = [i for i, r in enumerate(val_all) if r[ax] in ("A", "B")]
        y_va = np.array([1 if val_all[i][ax] == "A" else 0 for i in va_idx])
        s_aud_va = v5_va_diff[va_idx, k] / max(1e-6, float(np.std(v5_va_diff[va_idx, k])))
        s_txt_va = text_va_diff[va_idx, k] / max(1e-6, float(np.std(text_va_diff[va_idx, k])))
        s_aud_te = v5_te_diff[:, k] / max(1e-6, float(np.std(v5_va_diff[va_idx, k])))
        s_txt_te = text_te_diff[:, k] / max(1e-6, float(np.std(text_va_diff[va_idx, k])))
        best_a, best_auc = 0.5, -1.0
        for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            auc = float(roc_auc_score(y_va, alpha * s_aud_va + (1.0 - alpha) * s_txt_va))
            if auc > best_auc:
                best_auc, best_a = auc, alpha
        fusion_weights[ax] = {"audio_weight": best_a, "val_auc": round(best_auc, 4)}
        fusion_te_diff[:, k] = best_a * s_aud_te + (1.0 - best_a) * s_txt_te

    v4_cold = _v4_baseline_diffs(test_all, "runtime_cold")
    v4_hist = _v4_baseline_diffs(test_all, "runtime_hist")
    v4_sub = _v4_baseline_diffs(test_all, "best_v4_subhead")

    def _subset_slice(subset_corpus: str | None) -> tuple[list[dict], np.ndarray]:
        if subset_corpus is None:
            return test_all, np.arange(len(test_all))
        idx = np.array([i for i, r in enumerate(test_all) if r["corpus"] == subset_corpus], dtype=np.int64)
        return [test_all[int(i)] for i in idx], idx

    comparisons = {}
    for label, corp in (("all_test", None), ("ami_test", "ami"), ("sbc_test", "sbc")):
        recs_sub, idx = _subset_slice(corp)
        comparisons[label] = {
            "v5_audio_with_baseline": score_predictions(recs_sub, v5_te_diff[idx]),
            "v5_audio_cold_ablation": score_predictions(recs_sub, cold_diff[idx]),
            "v4_runtime_hist": score_predictions(recs_sub, v4_hist[idx]),
            "v4_runtime_cold": score_predictions(recs_sub, v4_cold[idx]),
            "v4_best_subhead": score_predictions(recs_sub, v4_sub[idx]),
            "transcript_only": score_predictions(recs_sub, text_te_diff[idx]),
            "v5_plus_transcript": score_predictions(recs_sub, fusion_te_diff[idx]),
            "shuffled_control": score_predictions(recs_sub, shuf_diff[idx]),
            "cross_corpus_ami_only": score_predictions(recs_sub, ao_diff[idx]),
            "cross_corpus_sbc_only": score_predictions(recs_sub, so_diff[idx]),
            "bootstrap_v5_vs_v4_runtime": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], v4_hist[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_v5_vs_v4_cold": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], v4_cold[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_v5_vs_v4_subhead": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], v4_sub[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_v5_vs_transcript": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], text_te_diff[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_fusion_vs_transcript": {
                ax: speaker_cluster_bootstrap(recs_sub, fusion_te_diff[idx], text_te_diff[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_v5_vs_shuffled": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], shuf_diff[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_baseline_vs_cold": {
                ax: speaker_cluster_bootstrap(recs_sub, v5_te_diff[idx], cold_diff[idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
        }

    def _has_filler(text: str) -> bool:
        return any(w.strip(".,?!") in FILLER_TOKENS for w in text.lower().split())

    no_filler_idx = np.array(
        [i for i, r in enumerate(test_all) if r.get("texts") and not _has_filler(r["texts"][0]) and not _has_filler(r["texts"][1])],
        dtype=np.int64,
    )
    no_filler_check = {}
    if len(no_filler_idx) >= 20:
        sub_nf = [test_all[int(i)] for i in no_filler_idx]
        no_filler_check = {
            "n_pairs": len(sub_nf),
            "v5_audio": score_predictions(sub_nf, v5_te_diff[no_filler_idx]),
            "v4_runtime": score_predictions(sub_nf, v4_hist[no_filler_idx]),
            "transcript_only": score_predictions(sub_nf, text_te_diff[no_filler_idx]),
            "v5_plus_transcript": score_predictions(sub_nf, fusion_te_diff[no_filler_idx]),
            "bootstrap_v5_vs_v4": {
                ax: speaker_cluster_bootstrap(sub_nf, v5_te_diff[no_filler_idx], v4_hist[no_filler_idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
            "bootstrap_v5_vs_transcript": {
                ax: speaker_cluster_bootstrap(sub_nf, v5_te_diff[no_filler_idx], text_te_diff[no_filler_idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
        }

    both_hist_idx = np.array(
        [i for i, r in enumerate(test_all) if r["a"]["has_hist"] >= 0.99 and r["b"]["has_hist"] >= 0.99],
        dtype=np.int64,
    )
    same_history_check = {}
    if len(both_hist_idx) >= 20:
        sub_h = [test_all[int(i)] for i in both_hist_idx]
        same_history_check = {
            "n_pairs": len(sub_h),
            "v5_audio": score_predictions(sub_h, v5_te_diff[both_hist_idx]),
            "v4_runtime_hist": score_predictions(sub_h, v4_hist[both_hist_idx]),
            "bootstrap_vs_v4": {
                ax: speaker_cluster_bootstrap(sub_h, v5_te_diff[both_hist_idx], v4_hist[both_hist_idx], k)
                for k, ax in enumerate(RANKING_AXES)
            },
        }

    _, quantiles, _ = load_causal_student(args.v4)
    sbc_human = evaluate_human_sbc_transfer(model_v5, test_all)
    es_human = evaluate_escorpus_pe_transfer(model_v5, quantiles)
    neon_consensus = evaluate_neon_consensus_subset(
        test_all,
        v5_te_diff,
        v4_hist,
        text_te_diff,
        Path("experiments/ranking/cross_teacher_audit_test60.json"),
    )

    meta = {
        "teacher_model": "gpt-6.3-astra",
        "label_type": "audio_pseudo_label",
        "head_type": "convex_l2_linear_with_past_only_speaker_baseline",
        "trainable_params": sum(p.numel() for p in model_v5.ranking_head.parameters()),
        "tuning": v5_info["tuning"],
        "n_train_pairs": len(train_all),
        "n_val_pairs": len(val_all),
        "n_test_pairs": len(test_all),
        "n_train_speakers": len(train_spks),
        "n_val_speakers": len(val_spks),
        "n_test_speakers": len(test_spks),
        "frozen_v4_fingerprint": payload["v4_fingerprint"],
    }
    ckpt_sha = save_v5_checkpoint(
        model_v5,
        args.v4,
        args.out_dir / "student.pt",
        meta,
        extra_quantiles=v5_info["calibrated_thresholds"],
    )

    report = {
        "checkpoint": str(args.out_dir / "student.pt"),
        "checkpoint_sha256": ckpt_sha,
        "metadata": meta,
        "top_learned_features": v5_info["top_features"],
        "timestamp_order_control": time_order_check,
        "transcript_only_tuning": text_meta,
        "fusion_tuning": fusion_weights,
        "comparisons": comparisons,
        "no_filler_prosody_subset": no_filler_check,
        "same_history_matched_check": same_history_check,
        "astra_neon_consensus_test60": neon_consensus,
        "independent_human_sbc_transfer": sbc_human,
        "independent_human_escorpus_pe_transfer": es_human,
    }
    (args.out_dir / "ranking_metrics.json").write_text(json.dumps(report, indent=2))
    print("=== ALL TEST (44 UNSEEN SPEAKERS) ===")
    print(json.dumps(comparisons["all_test"], indent=2))
    print("\n=== NO-FILLER PURE PROSODY SUBSET ===")
    print(json.dumps(no_filler_check, indent=2))
    print("\n=== ASTRA + NEON CONSENSUS TEST60 ===")
    print(json.dumps(neon_consensus, indent=2))
    print("\n=== INDEPENDENT HUMAN SBC TRANSFER ===")
    print(json.dumps(sbc_human, indent=2))
    print("\n=== INDEPENDENT HUMAN ESCORPUS-PE TRANSFER ===")
    print(json.dumps(es_human, indent=2))
    print("\n=== TOP LEARNED WEIGHTS ===")
    print(json.dumps(v5_info["top_features"], indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rankings", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    p.add_argument("--timelines", type=Path, default=Path("out/ranking_dataset/speaker_timelines.json"))
    p.add_argument("--v4", type=Path, default=V4_CAUSAL_MODEL)
    p.add_argument("--cache", type=Path, default=Path("out/ranking_dataset/v4_features_cache_v3.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("out/causal_prosody_v5_rank"))
    args = p.parse_args()
    run_all(args)


if __name__ == "__main__":
    main()
