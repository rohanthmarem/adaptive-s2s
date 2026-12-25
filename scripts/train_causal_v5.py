from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.nn import functional as F

from adaptive_s2s.causal_prosody import (
    AFFECT_LABELS,
    AFFECT_VA_ANCHORS,
    CAUSAL_FEATURES,
    CONTOUR_CHANNELS,
    EVENT_LABELS,
    STANCE_CUES,
    UNIT_CUES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    ProsodyQuantiles,
    extract_causal_frames,
    load_causal_student,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, STEPS
from train_causal_joint import evaluate_sbc, load_sbc_units
from train_causal_student import ensure_causal_cache, evaluate_split, fit_train_quantiles, load_split
from train_causal_v3 import _strip_private, evaluate_scenario, load_ami_scenario_turns, load_ami_scenario_windows
from train_causal_v4 import (
    AFFECT_TO_IDX,
    CREMA_LABELS,
    MAX_FRAMES,
    VA_TABLE,
    _calibrate_threshold_honest,
    build_or_load_affect_cache,
    evaluate_affect,
    verify_v4_prefix_causality,
)


def load_all_v5_affect_corpora(
    *,
    v4_cache_dir: Path,
    crema_manifest: Path,
    ravdess_manifest: Path | None,
    extra_dir: Path,
    corpora: list[str],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Combine CREMA-D + RAVDESS with all prepared multi-emotion corpora (IEMOCAP/MELD/Expresso/TESS/SAVEE/Archive)."""
    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    meta: list[dict] = []

    # 1. Base v4 cache (CREMA-D + RAVDESS)
    x_base, m_base, meta_base = build_or_load_affect_cache(crema_manifest, ravdess_manifest, v4_cache_dir)
    for r in meta_base:
        r2 = dict(r)
        if "valid_mask" not in r2:
            r2["valid_mask"] = [1, 1, 1, 1, 1, 1, 0, 0] if r2["corpus"] == "cremad" else [1] * len(AFFECT_LABELS)
        r2.setdefault("is_hesitant", False)
        r2.setdefault("is_sarcastic", False)
        r2.setdefault("is_studio_clean", True)
        r2.setdefault("is_overlap", False)
        meta.append(r2)
    xs.append(x_base.astype(np.float16))
    ms.append(m_base)

    # 2. Extra prepared multi-emotion corpora
    for name in corpora:
        cdir = extra_dir / name
        xf = cdir / "x20_f16.npy"
        mf = cdir / "mask.npy"
        jf = cdir / "meta.json"
        if not (xf.is_file() and mf.is_file() and jf.is_file()):
            print(f"[v5 data] Skipping {name} (not found at {cdir})", flush=True)
            continue
        xc = np.load(xf)
        mc = np.load(mf)
        rc = json.loads(jf.read_text())
        if len(rc) == 0:
            continue
        xs.append(xc.astype(np.float16))
        ms.append(mc)
        meta.extend(rc)
        print(f"[v5 data] Loaded {name}: {len(rc)} clips", flush=True)

    X_all = np.concatenate(xs, axis=0)
    M_all = np.concatenate(ms, axis=0)
    by_corp = collections.Counter(r["corpus"] for r in meta)
    print(f"[v5 data] Total combined emotion clips: {len(meta)} | by_corpus={dict(sorted(by_corp.items()))}", flush=True)
    return X_all, M_all, meta


def group_speaker_folds(records: list[dict]) -> None:
    groups = collections.defaultdict(list)
    for row in records:
        if row["corpus"] == "tess" and row["speaker"] == "tess_OA":
            row["speaker"] = "tess_OAF"
        groups[(row["corpus"], row["speaker"])].append(row)
    for key, rows in groups.items():
        counts = collections.Counter(int(row["fold"]) for row in rows)
        if len(counts) == 1:
            continue
        if -1 in counts or key[0] in {"cremad", "ravdess"}:
            raise ValueError(f"Conflicting protected speaker folds for {key}")
        fold = min(counts, key=lambda f: (-counts[f], f))
        for row in rows:
            row["fold"] = fold


def masked_event_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    valid = labels >= 0
    losses = F.binary_cross_entropy_with_logits(
        logits, labels.clamp_min(0), pos_weight=pos_weight, reduction="none"
    )
    return (losses * valid).sum() / valid.sum().clamp_min(1)


def masked_affect_kl_loss(logits: torch.Tensor, soft_target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy/KL strictly over each corpus's annotated class subset so unannotated classes aren't suppressed."""
    has_any = valid_mask.sum(dim=-1) > 0
    if not bool(has_any.any()):
        return logits.sum() * 0.0
    sub_logits = logits[has_any]
    sub_tgt = soft_target[has_any]
    sub_mask = valid_mask[has_any] > 0.5
    masked_logits = sub_logits.masked_fill(~sub_mask, -1e9)
    log_p = F.log_softmax(masked_logits, dim=-1)
    safe_tgt = sub_tgt * sub_mask.float()
    safe_tgt = safe_tgt / safe_tgt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    loss_per = -(safe_tgt * log_p.masked_fill(~sub_mask, 0.0)).sum(dim=-1)
    return loss_per.mean()


def mix_consensus(meta, indices, weights, targets):
    agreement = np.zeros_like(weights)
    for j, idx in enumerate(indices):
        r = meta[idx]
        if r["corpus"] not in {"cremad", "ravdess"} or r["modal_human_label"] != r["label"] or r["human_agree_acted"] < 0.5:
            continue
        agreement[j] = weights[j]
        targets[idx] *= 0.5
        targets[idx, r["label_idx"]] += 0.5
    if agreement.sum() == 0:
        raise ValueError("No consensus training examples")
    return 0.5 * weights + 0.5 * agreement / agreement.sum()


def _balanced_sample_weights(meta: list[dict], indices: np.ndarray) -> np.ndarray:
    """Inverse-sqrt balance across (corpus, label) so MELD neutral never drowns sad/fearful/surprised/calm."""
    counts = collections.Counter((meta[int(i)]["corpus"], meta[int(i)]["label"]) for i in indices)
    corp_boost = {
        "cremad": 1.25,
        "iemocap": 1.35,
        "meld": 1.0,
        "ravdess": 1.30,
        "expresso": 0.95,
        "tess": 0.65,
        "savee": 0.90,
        "archive_movies": 2.20,
    }
    cls_boost = {
        "sad": 1.35,
        "fearful": 1.25,
        "happy": 1.20,
        "disgusted": 1.15,
        "surprised": 1.20,
        "angry": 1.10,
        "calm": 1.15,
        "neutral": 0.80,
        "hesitant": 1.30,
    }
    w = np.zeros(len(indices), dtype=np.float64)
    for k, idx in enumerate(indices):
        r = meta[int(idx)]
        c = counts[(r["corpus"], r["label"])]
        w[k] = (1.0 / math.sqrt(max(1, c))) * corp_boost.get(r["corpus"], 1.0) * cls_boost.get(r["label"], 1.0)
    w /= w.sum()
    return w


@torch.inference_mode()
def evaluate_v5_affect_suite(
    model: CausalProsodyStudent,
    X: np.ndarray,
    M: np.ndarray,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
    logit_bias: np.ndarray | None = None,
) -> dict:
    model.eval()
    idx_list = [int(i) for i in indices]
    sub_meta = [meta[i] for i in idx_list]
    if not sub_meta:
        return {}

    def _subset_indices(pred_fn) -> np.ndarray:
        return np.asarray([idx_list[j] for j, r in enumerate(sub_meta) if pred_fn(r)], dtype=np.int64)

    res: dict[str, dict] = {}
    # 1. Exact apples-to-apples v4 benchmarks on CREMA-D & RAVDESS (slice before float32 cast to keep peak RAM tiny!)
    cr_rav = _subset_indices(lambda r: r["corpus"] in {"cremad", "ravdess"})
    if len(cr_rav):
        cr_meta = [meta[int(i)] for i in cr_rav]
        v4_cmp = _strip_private(
            evaluate_affect(
                model,
                X[cr_rav].astype(np.float32),
                M[cr_rav],
                cr_meta,
                list(range(len(cr_meta))),
                str(device),
                temperature=temperature,
            )
        )
        res.update(v4_cmp)
    # 2. All corpora with masked active-class evaluation + calibrated logit_bias
    for cname in ("cremad", "ravdess", "iemocap", "meld", "expresso", "savee", "archive_movies"):
        sub = _subset_indices(lambda r, cn=cname: r["corpus"] == cn and sum(r.get("valid_mask", [1])) > 0)
        if len(sub) < 12:
            continue
        res[f"{cname}_cal"] = _eval_masked_corpus(
            model, X[sub].astype(np.float32), M[sub], [meta[i] for i in sub], device, temperature, logit_bias
        )
    return res


@torch.inference_mode()
def _eval_masked_corpus(
    model: CausalProsodyStudent,
    X: np.ndarray,
    M: np.ndarray,
    meta: list[dict],
    device: torch.device,
    temperature: float = 1.0,
    logit_bias: np.ndarray | None = None,
) -> dict:
    logits_all, va_all = [], []
    bs = 128
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(device)
        mb = torch.from_numpy(M[i : i + bs]).to(device)
        h = model.encode_ticks(xb)
        lg, va = model.affect_head.forward_spans(h, mb)
        logits_all.append(lg.cpu().numpy())
        va_all.append(va.cpu().numpy())
    logits = np.concatenate(logits_all, axis=0) / max(float(temperature), 0.1)
    if logit_bias is not None:
        logits = logits + logit_bias[None, :]
    va_pred = np.concatenate(va_all, axis=0)

    vmask = np.asarray(meta[0].get("valid_mask", [1] * len(AFFECT_LABELS)), dtype=bool)
    active_ids = [i for i, ok in enumerate(vmask) if ok]
    sub_lg = logits[:, active_ids]
    sub_lg = sub_lg - sub_lg.max(axis=1, keepdims=True)
    probs_sub = np.exp(sub_lg) / np.exp(sub_lg).sum(axis=1, keepdims=True)
    probs = np.zeros_like(logits)
    probs[:, active_ids] = probs_sub

    y_true = np.asarray([r["label_idx"] for r in meta], dtype=np.int64)
    y_pred = np.asarray([active_ids[int(k)] for k in probs_sub.argmax(axis=1)], dtype=np.int64)
    acc = float((y_pred == y_true).mean())
    mf1 = float(f1_score(y_true, y_pred, labels=active_ids, average="macro", zero_division=0))
    aucs = {}
    recalls = {}
    for cid in active_ids:
        yb = (y_true == cid).astype(np.int32)
        if 0 < yb.sum() < len(yb):
            aucs[AFFECT_LABELS[cid]] = round(float(roc_auc_score(yb, probs[:, cid])), 4)
            recalls[AFFECT_LABELS[cid]] = round(float(((y_pred == cid) & (y_true == cid)).sum() / yb.sum()), 4)
    va_true = np.asarray([r["va_target"] for r in meta], dtype=np.float32)
    val_r = _safe_corrcoef(va_true[:, 0], va_pred[:, 0])
    aro_r = _safe_corrcoef(va_true[:, 1], va_pred[:, 1])
    return {
        "n": len(meta),
        "acc": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "macro_auc": round(float(np.mean(list(aucs.values()))), 4) if aucs else 0.0,
        "per_emotion_auc": aucs,
        "per_emotion_recall": recalls,
        "valence_r": val_r,
        "arousal_r": aro_r,
    }


@torch.inference_mode()
def fit_v5_calibration(
    model: CausalProsodyStudent,
    X_val: np.ndarray,
    M_val: np.ndarray,
    meta_val: list[dict],
    device: torch.device,
) -> tuple[float, np.ndarray, float]:
    """Fit temperature, Menon prior logit bias, and top-2 margin strictly on held-out dev fold."""
    model.eval()
    logits_all = []
    for i in range(0, len(X_val), 128):
        xb = torch.from_numpy(X_val[i : i + 128].astype(np.float32)).to(device)
        mb = torch.from_numpy(M_val[i : i + 128]).to(device)
        h = model.encode_ticks(xb)
        lg, _ = model.affect_head.forward_spans(h, mb)
        logits_all.append(lg.cpu().numpy())
    raw_logits = np.concatenate(logits_all, axis=0)
    vmasks = np.asarray([r.get("valid_mask", [1] * len(AFFECT_LABELS)) for r in meta_val], dtype=np.float32)
    softs = np.asarray([r["soft_target"] for r in meta_val], dtype=np.float32)
    keep = vmasks.sum(axis=1) > 0
    raw_logits = raw_logits[keep]
    vmasks = vmasks[keep] > 0.5
    softs = softs[keep]
    meta_keep = [r for r, ok in zip(meta_val, keep) if ok]

    def nll(temp: float) -> float:
        z = np.where(vmasks, raw_logits / max(temp, 0.25), -1e9)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1, keepdims=True) + 1e-12)
        lp = np.where(vmasks, z - lse, 0.0)
        return float(-(softs * lp).sum(axis=1).mean())

    opt = minimize_scalar(nll, bounds=(0.5, 2.5), method="bounded")
    temp = float(opt.x)

    # Validation-only Menon prior logit adjustment across active classes
    scaled = raw_logits / temp
    probs_val = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    probs_val /= probs_val.sum(axis=1, keepdims=True)
    # Estimate empirical predicted prior over natural+studio val fold
    emp_prior = np.clip(probs_val.mean(axis=0), 0.02, 0.80)
    emp_prior /= emp_prior.sum()
    log_prior = np.log(emp_prior)
    log_prior -= log_prior.mean()

    y_true = np.asarray([r["label_idx"] for r in meta_keep], dtype=np.int64)
    best_tau = 0.0
    best_score = -1.0
    for tau in (0.0, 0.2, 0.35, 0.5, 0.65):
        adj = scaled - tau * log_prior[None, :]
        # Evaluate macro-F1 over masked active predictions
        z = np.where(vmasks, adj, -1e9)
        yp = z.argmax(axis=1)
        score = float(f1_score(y_true, yp, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_tau = tau
    bias = (-best_tau * log_prior).astype(np.float32)

    # Tune affect_top2_margin on validation so high-confidence tones stay accurate without killing recall
    adj_final = scaled + bias[None, :]
    adj_final = adj_final - adj_final.max(axis=1, keepdims=True)
    p_final = np.exp(adj_final) / np.exp(adj_final).sum(axis=1, keepdims=True)
    best_m = 0.06
    best_bal = -1.0
    for m_cand in (0.0, 0.04, 0.06, 0.08, 0.12):
        # Measure non-neutral precision * sqrt(coverage)
        emitted = 0
        correct = 0
        non_neu_total = 0
        for row_p, yt in zip(p_final, y_true):
            if yt != AFFECT_TO_IDX["neutral"]:
                non_neu_total += 1
            non_neu_p = [(ci, float(row_p[ci])) for ci in range(len(AFFECT_LABELS)) if ci != AFFECT_TO_IDX["neutral"]]
            non_neu_p.sort(key=lambda kv: kv[1], reverse=True)
            top_c, top_p = non_neu_p[0]
            sec_p = non_neu_p[1][1]
            if top_p >= 0.25 and top_p >= float(row_p[AFFECT_TO_IDX["neutral"]]) and (top_p - sec_p) >= m_cand:
                emitted += 1
                if top_c == yt:
                    correct += 1
        prec = correct / max(1, emitted)
        cov = emitted / max(1, non_neu_total)
        bal = prec * math.sqrt(min(cov, 1.0))
        if bal > best_bal:
            best_bal = bal
            best_m = m_cand
    return temp, bias, best_m


def train_v5_model(
    *,
    ami_train,
    ami_val,
    sbc_train,
    sbc_val,
    scen_win_train,
    scen_turn_train,
    X_aff: np.ndarray,
    M_aff: np.ndarray,
    meta_aff: list[dict],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    steps: int = 2200,
    seed: int = 42,
    frame_dim: int = 112,
    tick_dim: int = 160,
    tag: str = "main",
    learning_rate: float = 2.4e-3,
    init_v4: Path | None = None,
    conversation_init: Path | None = None,
    consensus: bool = False,
) -> tuple[CausalProsodyStudent, dict, float, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = CausalProsodyStudent(
        frame_dim=frame_dim,
        tick_dim=tick_dim,
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
    ).to(device)
    if conversation_init is not None:
        state = torch.load(conversation_init, map_location="cpu", weights_only=True)
        missing, extra = model.load_state_dict(state["weights"], strict=False)
        expected = {key for key in model.state_dict() if key.startswith("affect_head.")}
        if set(missing) != expected or extra:
            raise ValueError("Expected a conversation checkpoint without affect supervision")
    if init_v4 is not None:
        state = torch.load(init_v4, map_location="cpu", weights_only=True)
        if state["version"] != "causal_prosody_v4":
            raise ValueError("Expected v4 weights")
        model.load_state_dict(state["weights"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v5 {tag}] Model params={n_params:,} (frame_dim={frame_dim}, tick_dim={tick_dim}) train={len(train_idx)} val={len(val_idx)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    # Precompute tensors for auxiliary tasks (already torch tensors from v3/v4 loaders)
    ami_x, ami_y, ami_t, ami_c = ami_train
    sbc_x, _, sbc_m, sbc_y, _ = sbc_train
    sw_x, sw_ov, _, _ = scen_win_train
    st_x, st_m, st_y, _ = scen_turn_train

    pos_ev = torch.tensor([6.0, 3.0], dtype=torch.float32, device=device)
    sbc_pos = sbc_y.sum(dim=0).clamp_min(1.0)
    pos_unit = ((len(sbc_y) - sbc_pos) / sbc_pos).sqrt().clamp(1.0, 12.0).to(device)
    ov_pos_c = float((sw_ov == 2).sum())
    ov_neg_c = float((sw_ov == 1).sum())
    pos_ov = torch.tensor([max(1.0, min(4.0, (ov_neg_c / max(1.0, ov_pos_c)) ** 0.5))], dtype=torch.float32, device=device)
    hes_valid_idx = torch.nonzero(st_y[:, 2] >= 0, as_tuple=False).squeeze(-1).numpy()
    pos_hes = torch.tensor([3.0], dtype=torch.float32, device=device)

    aff_weights = _balanced_sample_weights(meta_aff, train_idx)
    soft_all = np.asarray([r["soft_target"] for r in meta_aff], dtype=np.float32)
    if consensus:
        aff_weights = mix_consensus(meta_aff, train_idx, aff_weights, soft_all)
    va_all = np.asarray([r["va_target"] for r in meta_aff], dtype=np.float32)
    vmask_all = np.asarray([r.get("valid_mask", [1] * len(AFFECT_LABELS)) for r in meta_aff], dtype=np.float32)
    studio_train_idx = np.asarray([i for i in train_idx if meta_aff[int(i)].get("is_studio_clean", False)], dtype=np.int64)
    hes_train_idx = np.asarray([i for i in train_idx if meta_aff[int(i)].get("is_hesitant", False)], dtype=np.int64)
    non_hes_studio_idx = np.asarray(
        [i for i in train_idx if meta_aff[int(i)].get("is_studio_clean", False) and not meta_aff[int(i)].get("is_hesitant", False)],
        dtype=np.int64,
    )

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1. Multi-corpus affect + continuous VA (batch 64, balanced across corpora & emotions)
        ai = rng.choice(train_idx, size=64, replace=True, p=aff_weights)
        ax = torch.from_numpy(X_aff[ai].astype(np.float32)).to(device)
        am = torch.from_numpy(M_aff[ai]).to(device)
        asoft = torch.from_numpy(soft_all[ai]).to(device)
        ava = torch.from_numpy(va_all[ai]).to(device)
        avm = torch.from_numpy(vmask_all[ai]).to(device)
        # Light time-gain & Gaussian acoustic augmentation on mel+energy channels during training
        if step < int(steps * 0.85):
            ax = ax + torch.randn_like(ax) * 0.04
        a_out = model(ax)
        aff_lg, va_pred = model.affect_head.forward_spans(a_out["hidden"], am)
        loss_aff = masked_affect_kl_loss(aff_lg, asoft, avm)
        loss_va = F.smooth_l1_loss(va_pred, ava)
        loss = 2.4 * loss_aff + 1.0 * loss_va

        # 2. Studio single-speaker overlap negatives (keeps studio evidence=good >= 95%)
        if len(studio_train_idx) >= 16 and step % 2 == 0:
            si = rng.choice(studio_train_idx, size=24, replace=True)
            sx = torch.from_numpy(X_aff[si].astype(np.float32)).to(device)
            sm = torch.from_numpy(M_aff[si]).to(device)
            s_out = model(sx)
            s_ov = s_out["overlap_logits"][sm]
            loss = loss + 0.35 * F.binary_cross_entropy_with_logits(s_ov, torch.zeros_like(s_ov))

        # 3. Clean hesitation supervision from Expresso confused + Archive.org voice-labeled hesitant turns!
        if len(hes_train_idx) >= 8 and len(non_hes_studio_idx) >= 16 and step % 2 == 1:
            hi = rng.choice(hes_train_idx, size=12, replace=True)
            nhi = rng.choice(non_hes_studio_idx, size=12, replace=True)
            comb = np.concatenate([hi, nhi])
            hx = torch.from_numpy(X_aff[comb].astype(np.float32)).to(device)
            hm = torch.from_numpy(M_aff[comb]).to(device)
            hy = torch.cat([torch.ones(len(hi), device=device), torch.zeros(len(nhi), device=device)])
            h_enc = model.encode_ticks(hx)
            h_lg = model.stance_head.logits_from_spans(h_enc, hm)[:, 0]  # uncertain channel
            loss = loss + 0.45 * F.binary_cross_entropy_with_logits(h_lg, hy)

        # 4. AMI nonscenario (WavLM teacher cosine + contour + filler/laugh)
        bi = torch.from_numpy(rng.integers(0, len(ami_x), size=24))
        bx = ami_x[bi].to(device, dtype=torch.float32)
        by = ami_y[bi].to(device, dtype=torch.float32)
        bt = ami_t[bi].to(device, dtype=torch.float32)
        bc = ami_c[bi].to(device, dtype=torch.float32)
        bout = model(bx)
        loss_ev = masked_event_loss(bout["event_logits"], by, pos_ev)
        loss_cnt = F.smooth_l1_loss(bout["contour"], bc)
        loss_cos = (1.0 - F.cosine_similarity(bout["teacher"], bt, dim=-1)).mean()
        loss = loss + 0.65 * loss_ev + 0.35 * loss_cnt + 0.45 * loss_cos

        # 5. SBC 6-cue prosodic phrase head
        ui = torch.from_numpy(rng.integers(0, len(sbc_x), size=24))
        ux = sbc_x[ui].to(device, dtype=torch.float32)
        um = sbc_m[ui].to(device)
        uy = sbc_y[ui].to(device, dtype=torch.float32)
        uh = model.encode_ticks(ux)
        ulg = model.unit_head.logits_from_spans(uh, um)
        loss = loss + 0.55 * F.binary_cross_entropy_with_logits(ulg, uy, pos_weight=pos_unit)

        # 6. AMI scenario real multi-speaker overlap (1=single-speaker neg, 2=overlap pos, 0=ignore) + disfluent hesit
        if step % 2 == 0:
            oi = torch.from_numpy(rng.integers(0, len(sw_x), size=20))
            ox = sw_x[oi].to(device, dtype=torch.float32)
            oy_raw = sw_ov[oi].to(device)
            oout = model(ox)
            ov_mask = oy_raw > 0
            if bool(ov_mask.any()):
                ov_tgt = (oy_raw[ov_mask] == 2).float()
                loss = loss + 0.50 * F.binary_cross_entropy_with_logits(oout["overlap_logits"][ov_mask], ov_tgt, pos_weight=pos_ov)

            if len(hes_valid_idx) >= 20:
                ti = torch.from_numpy(rng.choice(hes_valid_idx, size=20, replace=False))
                tx = st_x[ti].to(device, dtype=torch.float32)
                tm = st_m[ti].to(device)
                ty = st_y[ti, 2].to(device, dtype=torch.float32)
                th = model.encode_ticks(tx)
                tlg = model.stance_head.logits_from_spans(th, tm)
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(tlg[:, 2], ty, pos_weight=pos_hes)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == steps:
            val_suite = evaluate_v5_affect_suite(model, X_aff, M_aff, meta_aff, val_idx, device)
            aucs = [v.get("macro_auc", 0.0) for k, v in val_suite.items() if k.endswith("_cal")]
            mean_auc = float(np.mean(aucs)) if aucs else 0.0
            if mean_auc > best_score:
                best_score = mean_auc
                best_state = copy.deepcopy(model.state_dict())
            brief = {k: (v.get("macro_auc"), v.get("acc") or v.get("consensus40_acc")) for k, v in val_suite.items() if k.endswith("_cal")}
            print(f"[v5 {tag}] step {step:4d}/{steps} ({time.time() - t0:5.1f}s) mean_auc={mean_auc:.4f} | {brief}", flush=True)

    model.load_state_dict(best_state)
    temp, bias, top2_m = fit_v5_calibration(model, X_aff[val_idx], M_aff[val_idx], [meta_aff[int(i)] for i in val_idx], device)
    val_final = evaluate_v5_affect_suite(model, X_aff, M_aff, meta_aff, val_idx, device, temperature=temp, logit_bias=bias)
    return model, val_final, temp, bias, top2_m


@torch.inference_mode()
def emit_v5_cues_from_features(
    model: CausalProsodyStudent,
    quantiles: ProsodyQuantiles,
    X: np.ndarray,
    M: np.ndarray,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
) -> list[dict]:
    """Emit calibrated strictly-causal v5 cue summaries for every clip in indices (zero in-sample leakage!)."""
    model.eval()
    rows_out: list[dict] = []
    q = quantiles
    bias_t = torch.tensor(q.affect_logit_bias, dtype=torch.float32, device=device) if len(q.affect_logit_bias) == len(AFFECT_LABELS) else None
    bs = 128
    idx_list = [int(i) for i in indices]
    for s in range(0, len(idx_list), bs):
        sub_ids = idx_list[s : s + bs]
        xb = torch.from_numpy(X[sub_ids].astype(np.float32)).to(device)
        mb = torch.from_numpy(M[sub_ids]).to(device)
        out = model(xb)
        h = out["hidden"]
        aff_lg, va_p = model.affect_head.forward_spans(h, mb)
        u_lg = model.unit_head.logits_from_spans(h, mb)
        st_lg = model.stance_head.logits_from_spans(h, mb)
        ov_p = out["overlap_logits"].sigmoid()

        adj = aff_lg / max(q.affect_temperature, 0.1)
        if bias_t is not None:
            adj = adj + bias_t[None, :]
        aff_probs = F.softmax(adj, dim=-1).cpu().numpy()
        va_np = va_p.cpu().numpy()
        u_probs = u_lg.sigmoid().cpu().numpy()
        st_probs = st_lg.sigmoid().cpu().numpy()
        ov_np = ov_p.cpu().numpy()
        m_np = M[sub_ids]
        x_np = X[sub_ids].astype(np.float32)

        for j, gidx in enumerate(sub_ids):
            rec = meta[gidx]
            nt = int(m_np[j].sum())
            ov_val = float(ov_np[j, :nt].mean()) if nt > 0 else 0.0
            ev = "overlap" if ov_val >= q.overlap_threshold else "good"
            probs = aff_probs[j]
            val, aro = float(va_np[j, 0]), float(va_np[j, 1])

            non_neu = sorted(((AFFECT_LABELS[k], float(probs[k])) for k in range(len(AFFECT_LABELS)) if AFFECT_LABELS[k] != "neutral"), key=lambda kv: kv[1], reverse=True)
            best_k, best_p = non_neu[0]
            sec_p = non_neu[1][1]
            p_neu = float(probs[AFFECT_TO_IDX["neutral"]])

            tone = ""
            if ev == "good":
                if best_p >= q.affect_min_prob and best_p >= p_neu + q.affect_margin:
                    if q.affect_top2_margin > 0.0 and (best_p - sec_p) < q.affect_top2_margin:
                        tone = ""
                    else:
                        tone = best_k
                else:
                    tone = "neutral"

            val_bin = "pos" if val >= q.valence_pos_thr else ("neg" if val <= q.valence_neg_thr else "mid")
            aro_bin = "high" if aro >= q.arousal_high_thr else ("low" if aro <= q.arousal_low_thr else "mid")

            # Observable terminal pitch slope & energy directly from causal frames
            n_f = nt * STEPS
            f_slice = x_np[j, :n_f]
            slope_tail = float(f_slice[max(0, n_f - 10) :, 35].mean()) if n_f > 0 else 0.0
            term = "rise" if slope_tail >= 0.35 else ("fall" if slope_tail <= -0.35 else "flat")
            rel_db = float(f_slice[:, 32].mean()) if n_f > 0 else 0.0
            energy = "loud" if rel_db >= 0.35 else ("quiet" if rel_db <= -0.35 else "usual")
            dur = float(rec.get("dur_s", 1.8))
            words = max(1, len(str(rec.get("text", "")).split()))
            sps = words / max(0.3, dur)
            rate = "faster" if sps >= 3.6 else ("slower" if sps <= 1.8 else "stable")
            length = "long" if u_probs[j, 3] >= q.lengthening_threshold else ("short" if dur < 1.1 else "usual")
            appeal_hi = bool(ev == "good" and u_probs[j, 5] >= q.appeal_threshold)
            unc_likely = bool(ev == "good" and st_probs[j, 0] >= q.uncertain_threshold)
            filler_l = bool(ev == "good" and u_probs[j, 1] >= q.filler_threshold)

            if ev != "good":
                compact = f"evidence={ev}"
            else:
                parts = [f"w1-w{words}" if words > 1 else "w1", f"terminal={term}", f"length={length}", f"rate={rate}"]
                if energy != "usual":
                    parts.append(f"energy={energy}")
                if tone:
                    parts.append(f"tone={tone}")
                if val_bin != "mid":
                    parts.append(f"valence={val_bin}")
                if aro_bin != "mid":
                    parts.append(f"arousal={aro_bin}")
                if appeal_hi:
                    parts.append("appeal=high")
                if unc_likely:
                    parts.append("uncertain=likely")
                if filler_l:
                    parts.append("filler=likely")
                parts.append("evidence=good")
                compact = " ".join(parts)

            rows_out.append(
                {
                    "id": rec["id"],
                    "corpus": rec["corpus"],
                    "speaker": rec["speaker"],
                    "fold": rec["fold"],
                    "text": rec.get("text", ""),
                    "label": rec["label"],
                    "modal_human_label": rec.get("modal_human_label", rec["label"]),
                    "human_agree_acted": rec.get("human_agree_acted", 1.0),
                    "is_hesitant": bool(rec.get("is_hesitant", False)),
                    "is_sarcastic": bool(rec.get("is_sarcastic", False)),
                    "evidence": ev,
                    "overlap_prob": round(ov_val, 4),
                    "tone": tone,
                    "top1_tone": best_k if best_p >= p_neu else "neutral",
                    "valence": round(val, 4),
                    "arousal": round(aro, 4),
                    "valence_bin": val_bin,
                    "arousal_bin": aro_bin,
                    "uncertain_prob": round(float(st_probs[j, 0]), 4),
                    "appeal_prob": round(float(u_probs[j, 5]), 4),
                    "compact_cue": compact,
                    "natural_reply": rec.get("natural_reply", ""),
                }
            )
    return rows_out


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_save_ckpt(path: Path, ckpt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def _load_jsonl_if_complete(path: Path, expected_count: int) -> list[dict] | None:
    if not path.is_file():
        return None
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return None
    if len(rows) != expected_count or any(not isinstance(row, dict) or "id" not in row for row in rows):
        return None
    return rows


def _safe_corrcoef(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(x) < 2 or len(x) != len(y):
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    if float(np.std(x)) <= 1e-6 or float(np.std(y)) <= 1e-6:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(r):
        return None
    return round(r, 4)


def _sanitize_json_value(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _strict_json_dumps(obj) -> str:
    return json.dumps(_sanitize_json_value(obj), indent=2, allow_nan=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n"


def _load_oof_fold_if_complete(oof_dir: Path, fold: int, expected_count: int) -> tuple[list[dict], dict] | None:
    cues_path = oof_dir / f"fold_{fold}.jsonl"
    summary_path = oof_dir / f"fold_{fold}_summary.json"
    cues = _load_jsonl_if_complete(cues_path, expected_count)
    if cues is None or not summary_path.is_file():
        return None
    try:
        raw_text = summary_path.read_text()
        summary = json.loads(raw_text)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(summary, dict) or summary.get("fold") != fold or summary.get("n_oof") != expected_count:
        return None
    clean = _sanitize_json_value(summary)
    normalized_text = _strict_json_dumps(clean)
    if raw_text != normalized_text:
        _atomic_write_text(summary_path, normalized_text)
    return cues, clean


def _save_oof_fold(oof_dir: Path, fold: int, cues: list[dict], summary: dict) -> None:
    _atomic_write_text(oof_dir / f"fold_{fold}.jsonl", "".join(json.dumps(r) + "\n" for r in cues))
    _atomic_write_text(
        oof_dir / f"fold_{fold}_summary.json",
        _strict_json_dumps({**_strip_private(summary), "val_suite": _strip_private(summary["val_suite"])}),
    )


def _validate_resume_ckpt(ckpt: dict, frame_dim: int, tick_dim: int) -> None:
    if ckpt.get("frame_dim") != frame_dim or ckpt.get("tick_dim") != tick_dim:
        raise ValueError(
            f"Resume checkpoint dims ({ckpt.get('frame_dim')}, {ckpt.get('tick_dim')}) "
            f"do not match requested ({frame_dim}, {tick_dim})"
        )


def fit_overlap_threshold(model, scen_turn_val, scen_win_val, device, val_idx, meta_aff, X_aff, M_aff):
    va_scen = evaluate_scenario(model, scen_turn_val, scen_win_val, str(device))
    with torch.inference_mode():
        studio_val_idx = [int(i) for i in val_idx if meta_aff[int(i)].get("is_studio_clean", False)]
        studio_ov_ps: list[float] = []
        for s0 in range(0, len(studio_val_idx), 128):
            sub_s = studio_val_idx[s0 : s0 + 128]
            out_s = model(torch.from_numpy(X_aff[sub_s].astype(np.float32)).to(device))
            p_s = out_s["overlap_logits"].sigmoid().cpu().numpy()
            m_s = M_aff[sub_s]
            for j in range(len(sub_s)):
                if m_s[j].any():
                    studio_ov_ps.append(float(p_s[j, m_s[j]].mean()))
        studio_ov_q98 = float(np.quantile(studio_ov_ps, 0.98)) if studio_ov_ps else 0.55
    ami_ov_thr = _calibrate_threshold_honest(va_scen["_overlap_y"], va_scen["_overlap_p"], min_thr=0.55, target_fpr=0.10) if "_overlap_y" in va_scen else 0.55
    return round(float(max(ami_ov_thr, min(0.88, studio_ov_q98 + 0.05))), 3), studio_ov_q98


def main() -> None:
    p = argparse.ArgumentParser(description="Train v5 multi-corpus strictly causal prosody & affect student")
    p.add_argument("--out", type=Path, default=Path("out/causal_prosody_v5"))
    p.add_argument("--v4-cache", type=Path, default=Path("out/causal_prosody_v4/cache"))
    p.add_argument("--extra-dir", type=Path, default=Path("data/multiemotion"))
    p.add_argument("--corpora", nargs="+", default=["tess", "savee", "iemocap", "meld", "expresso", "archive_movies"])
    p.add_argument("--crema-manifest", type=Path, default=Path("data/delivery/manifest.jsonl"))
    p.add_argument("--ravdess-manifest", type=Path, default=Path("out/real/ravdess/manifest.json"))
    p.add_argument("--ami-dir", type=Path, default=Path("data/conversation"))
    p.add_argument("--sbc-dir", type=Path, default=Path("data/conversation/sbc"))
    p.add_argument("--scenario-dir", type=Path, default=Path("data/conversation/ami_scenario"))
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--oof-steps", type=int, default=1200)
    p.add_argument("--frame-dim", type=int, default=112)
    p.add_argument("--tick-dim", type=int, default=160)
    p.add_argument("--skip-oof", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--learning-rate", type=float, default=2.4e-3)
    p.add_argument("--init-v4", type=Path)
    p.add_argument("--validation-fold", type=int, choices=range(5), default=0)
    p.add_argument("--group-speakers", action="store_true")
    p.add_argument("--conversation-init", type=Path)
    p.add_argument("--consensus", action="store_true")
    args = p.parse_args()
    if args.conversation_init and args.init_v4:
        p.error("Choose one initialization")
    if args.resume and (args.conversation_init or args.consensus or args.validation_fold or args.learning_rate != 2.4e-3):
        p.error("Changed training settings require a fresh run")
    if args.init_v4 and (args.validation_fold != 4 or not args.skip_oof or args.resume):
        p.error("v4 requires validation fold 4, --skip-oof and a fresh main run")
    if args.group_speakers and args.resume:
        p.error("Grouped speaker splits require a fresh run")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[v5] Training on device={device} out={args.out}", flush=True)

    # Load existing AMI nonscenario, SBC, and AMI scenario caches
    ami_entries = json.loads((args.ami_dir / "manifest.json").read_text())
    sbc_entries = json.loads((args.sbc_dir / "manifest.json").read_text())
    scen_entries = json.loads((args.scenario_dir / "manifest.json").read_text())
    ensure_causal_cache(args.ami_dir, ami_entries)
    ami_train = load_split(args.ami_dir, ami_entries, "train")
    ami_val = load_split(args.ami_dir, ami_entries, "validation")
    ami_test = load_split(args.ami_dir, ami_entries, "test")
    sbc_train = load_sbc_units(args.sbc_dir, sbc_entries, "train")
    sbc_val = load_sbc_units(args.sbc_dir, sbc_entries, "validation")
    sbc_test = load_sbc_units(args.sbc_dir, sbc_entries, "test")
    scen_win_train = load_ami_scenario_windows(args.scenario_dir, scen_entries, "train", max_windows=9000, seed=42)
    scen_win_val = load_ami_scenario_windows(args.scenario_dir, scen_entries, "validation", max_windows=2500, seed=42)
    scen_win_test = load_ami_scenario_windows(args.scenario_dir, scen_entries, "test", max_windows=3000, seed=42)
    scen_turn_train = load_ami_scenario_turns(args.scenario_dir, scen_entries, "train")
    scen_turn_val = load_ami_scenario_turns(args.scenario_dir, scen_entries, "validation")
    scen_turn_test = load_ami_scenario_turns(args.scenario_dir, scen_entries, "test")

    # Load all 8 affect corpora
    X_aff, M_aff, meta_aff = load_all_v5_affect_corpora(
        v4_cache_dir=args.v4_cache,
        crema_manifest=args.crema_manifest,
        ravdess_manifest=args.ravdess_manifest if args.ravdess_manifest.is_file() else None,
        extra_dir=args.extra_dir,
        corpora=args.corpora,
    )

    if args.group_speakers:
        group_speaker_folds(meta_aff)
    test_idx = np.asarray([i for i, r in enumerate(meta_aff) if int(r["fold"]) == -1], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(meta_aff) if int(r["fold"]) == args.validation_fold], dtype=np.int64)
    train_idx = np.asarray([i for i, r in enumerate(meta_aff) if int(r["fold"]) not in (-1, args.validation_fold)], dtype=np.int64)
    dev_idx = np.asarray([i for i, r in enumerate(meta_aff) if int(r["fold"]) >= 0], dtype=np.int64)

    # Verify zero speaker leakage between train/val and held-out test
    train_spks = {meta_aff[int(i)]["speaker"] for i in dev_idx if meta_aff[int(i)]["corpus"] != "meld"}
    test_spks = {meta_aff[int(i)]["speaker"] for i in test_idx if meta_aff[int(i)]["corpus"] != "meld"}
    assert not (train_spks & test_spks), f"Speaker leakage detected: {train_spks & test_spks}"

    ckpt_path = args.out / "student.pt"
    if args.resume:
        ckpt_meta = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        if ckpt_meta.get("version") != "causal_prosody_v5":
            raise ValueError("Expected a v5 checkpoint")
        if ckpt_meta.get("validation_fold", 0) != args.validation_fold:
            raise ValueError("Cannot change validation fold when resuming")
        model, quantiles, _ = load_causal_student(ckpt_path)
        _validate_resume_ckpt(ckpt_meta, args.frame_dim, args.tick_dim)
        model = model.to(device)
        temp = float(quantiles.affect_temperature)
        bias = (
            np.asarray(quantiles.affect_logit_bias, dtype=np.float32)
            if len(quantiles.affect_logit_bias) == len(AFFECT_LABELS)
            else None
        )
        val_suite = evaluate_v5_affect_suite(model, X_aff, M_aff, meta_aff, val_idx, device, temperature=temp, logit_bias=bias)
        print(f"[v5] Resumed main model from {ckpt_path} (temp={temp}, top2_margin={quantiles.affect_top2_margin}, ov_thr={quantiles.overlap_threshold})", flush=True)
    else:
        model, val_suite, temp, bias, top2_m = train_v5_model(
            ami_train=ami_train,
            ami_val=ami_val,
            sbc_train=sbc_train,
            sbc_val=sbc_val,
            scen_win_train=scen_win_train,
            scen_turn_train=scen_turn_train,
            X_aff=X_aff,
            M_aff=M_aff,
            meta_aff=meta_aff,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            steps=args.steps,
            init_v4=args.init_v4,
            conversation_init=args.conversation_init,
            consensus=args.consensus,
            learning_rate=args.learning_rate,
            frame_dim=args.frame_dim,
            tick_dim=args.tick_dim,
            tag="main",
        )

        quantiles = fit_train_quantiles(args.ami_dir, ami_entries)
        quantiles.overlap_threshold, studio_ov_q98 = fit_overlap_threshold(
            model, scen_turn_val, scen_win_val, device, val_idx, meta_aff, X_aff, M_aff
        )
        quantiles.affect_temperature = round(float(temp), 4)
        quantiles.affect_logit_bias = tuple(round(float(x), 4) for x in bias.tolist())
        quantiles.affect_min_prob = 0.25
        quantiles.affect_margin = 0.0
        quantiles.affect_top2_margin = round(float(top2_m), 4)
        quantiles.uncertain_threshold = 0.60
        print(f"[v5] Calibrated temp={quantiles.affect_temperature}, top2_margin={quantiles.affect_top2_margin}, ov_thr={quantiles.overlap_threshold} (studio_q98={studio_ov_q98:.3f})", flush=True)

        ckpt = {
            "version": "causal_prosody_v5",
            "validation_fold": args.validation_fold,
            "in_features": CAUSAL_FEATURES,
            "frame_dim": args.frame_dim,
            "tick_dim": args.tick_dim,
            "with_unit_head": True,
            "with_stance_head": True,
            "with_overlap_head": True,
            "with_affect_head": True,
            "quantiles": {**quantiles.__dict__, "affect_logit_bias": list(quantiles.affect_logit_bias)},
            "weights": {k: v.cpu() for k, v in model.state_dict().items()},
        }
        _atomic_save_ckpt(ckpt_path, ckpt)

    test_suite = evaluate_v5_affect_suite(model, X_aff, M_aff, meta_aff, test_idx, device, temperature=temp, logit_bias=bias)
    test_ami = evaluate_split(model, ami_test, str(device))
    test_sbc = _strip_private(evaluate_sbc(model, sbc_test, str(device)))
    test_scen = _strip_private(evaluate_scenario(model, scen_turn_test, scen_win_test, str(device)))

    loaded, _, _ = load_causal_student(ckpt_path)
    causality = verify_v4_prefix_causality(loaded, Path("out/conversation/in1005-87.04.wav"))

    test_cues_path = args.out / "test_cues.jsonl"
    test_cues = _load_jsonl_if_complete(test_cues_path, len(test_idx)) if args.resume else None
    if test_cues is not None and [r["id"] for r in test_cues] != [meta_aff[i]["id"] for i in test_idx]:
        raise ValueError("Test cues belong to a different dataset")
    if test_cues is not None:
        print(f"[v5] Reusing existing {test_cues_path} ({len(test_cues)} rows)", flush=True)
    else:
        test_cues = emit_v5_cues_from_features(model, quantiles, X_aff, M_aff, meta_aff, test_idx, device)
        _atomic_write_text(test_cues_path, "".join(json.dumps(r) + "\n" for r in test_cues))

    oof_cues: list[dict] = []
    fold_summaries: list[dict] = []
    if not args.skip_oof:
        signature = hashlib.sha256(ckpt_path.read_bytes())
        signature.update(json.dumps([(r["id"], r["fold"]) for r in meta_aff]).encode())
        oof_dir = args.out / "oof_folds" / f"{signature.hexdigest()}-{args.oof_steps}"
        for fold in range(5):
            cal_f = (fold + 1) % 5
            f_oof = np.asarray([i for i in dev_idx if int(meta_aff[int(i)]["fold"]) == fold], dtype=np.int64)
            f_val = np.asarray([i for i in dev_idx if int(meta_aff[int(i)]["fold"]) == cal_f], dtype=np.int64)
            f_trn = np.asarray([i for i in dev_idx if int(meta_aff[int(i)]["fold"]) not in (fold, cal_f)], dtype=np.int64)
            cached = _load_oof_fold_if_complete(oof_dir, fold, len(f_oof)) if args.resume else None
            if cached is not None and [r["id"] for r in cached[0]] == [meta_aff[i]["id"] for i in f_oof]:
                fold_cues, fold_summary = cached
                print(f"[v5] Reusing completed OOF fold {fold} ({len(fold_cues)} rows)", flush=True)
            else:
                f_model, f_val_m, f_temp, f_bias, f_m = train_v5_model(
                    ami_train=ami_train,
                    ami_val=ami_val,
                    sbc_train=sbc_train,
                    sbc_val=sbc_val,
                    scen_win_train=scen_win_train,
                    scen_turn_train=scen_turn_train,
                    X_aff=X_aff,
                    M_aff=M_aff,
                    meta_aff=meta_aff,
                    train_idx=f_trn,
                    val_idx=f_val,
                    device=device,
                    steps=args.oof_steps,
                    conversation_init=args.conversation_init,
                    consensus=args.consensus,
                    learning_rate=args.learning_rate,
                    seed=100 + fold,
                    frame_dim=args.frame_dim,
                    tick_dim=args.tick_dim,
                    tag=f"oof_f{fold}",
                )
                fq = copy.deepcopy(quantiles)
                fq.overlap_threshold, _ = fit_overlap_threshold(
                    f_model, scen_turn_val, scen_win_val, device, f_val, meta_aff, X_aff, M_aff
                )
                fq.affect_temperature = round(float(f_temp), 4)
                fq.affect_logit_bias = tuple(round(float(x), 4) for x in f_bias.tolist())
                fq.affect_top2_margin = round(float(f_m), 4)
                fold_cues = emit_v5_cues_from_features(f_model, fq, X_aff, M_aff, meta_aff, f_oof, device)
                fold_summary = {"fold": fold, "n_oof": len(fold_cues), "temp": round(float(f_temp), 4), "top2_margin": round(float(f_m), 4), "val_suite": f_val_m}
                _save_oof_fold(oof_dir, fold, fold_cues, fold_summary)
            oof_cues.extend(fold_cues)
            fold_summaries.append(fold_summary)
        _atomic_write_text(args.out / "oof_train_cues.jsonl", "".join(json.dumps(r) + "\n" for r in oof_cues))

    metrics = {
        "version": "causal_prosody_v5",
        "corpora_counts": dict(sorted(collections.Counter(r["corpus"] for r in meta_aff).items())),
        "training": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "total_clips": len(meta_aff),
        "quantiles": quantiles.__dict__,
        "val_affect": val_suite,
        "test_affect": test_suite,
        "test_ami": test_ami,
        "test_sbc": test_sbc,
        "test_ami_scenario": test_scen,
        "prefix_causality": causality,
        "oof_count": len(oof_cues),
        "test_cue_count": len(test_cues),
        "oof_folds": fold_summaries,
    }
    _atomic_write_text(args.out / "v5_metrics.json", _strict_json_dumps(_strip_private(metrics)))
    print("[v5] COMPLETE! Held-out test affect summary:", json.dumps(test_suite, indent=2), flush=True)


if __name__ == "__main__":
    main()
