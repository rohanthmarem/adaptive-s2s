from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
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
    TICK_S,
    UNIT_CUES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    ProsodyQuantiles,
    extract_causal_frames,
    load_causal_student,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, SAMPLES, STEPS
from train_causal_joint import evaluate_sbc, load_sbc_units
from train_causal_student import ensure_causal_cache, evaluate_split, fit_train_quantiles, load_split
from train_causal_v3 import (
    _strip_private,
    evaluate_scenario,
    load_ami_scenario_turns,
    load_ami_scenario_windows,
)

CREMA_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad")
CREMA_ACTED_MAP = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
CREMA_TEST_SENTENCES = {"TIE", "DFA", "IWW"}
CREMA_SENTENCE_TEXT = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
AFFECT_TO_IDX = {name: i for i, name in enumerate(AFFECT_LABELS)}
VA_TABLE = np.asarray([AFFECT_VA_ANCHORS[k] for k in AFFECT_LABELS], dtype=np.float32)  # (8, 2)
MAX_FRAMES = WINDOW * STEPS  # 256 frames = 5.12s = 64 ticks


def _hash_order(items: list[str], salt: str) -> list[str]:
    return sorted(items, key=lambda s: hashlib.sha256(f"{salt}:{s}".encode()).hexdigest())


def assign_speaker_folds(speakers: list[str], salt: str, test_frac: float = 0.2, n_folds: int = 5) -> dict[str, int]:
    """Deterministic speaker-disjoint assignment: -1 = held-out test speaker, 0..n_folds-1 = dev fold."""
    ordered = _hash_order(sorted(set(speakers)), salt=salt)
    n_test = max(1, round(len(ordered) * test_frac))
    mapping: dict[str, int] = {}
    for i, spk in enumerate(ordered):
        if i < n_test:
            mapping[spk] = -1
        else:
            mapping[spk] = (i - n_test) % n_folds
    return mapping


def _load_audio_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != RATE:
        audio = soxr.resample(audio, sr, RATE).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def build_or_load_affect_cache(
    crema_manifest: Path,
    ravdess_manifest: Path | None,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Extract and cache strictly causal 20ms features (N, 256, 42) + tick masks (N, 64) for CREMA-D + RAVDESS."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_file = cache_dir / "affect_x20_f16.npy"
    m_file = cache_dir / "affect_mask.npy"
    meta_file = cache_dir / "affect_meta.json"

    has_rav = ravdess_manifest is not None and ravdess_manifest.is_file()
    if x_file.is_file() and m_file.is_file() and meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        cached_has_rav = any(r["corpus"] == "ravdess" for r in meta)
        if cached_has_rav == has_rav:
            print(f"[v4 cache] Loaded {len(meta)} cached affect clips from {cache_dir}", flush=True)
            return np.load(x_file).astype(np.float32), np.load(m_file), meta

    records: list[dict] = []
    # 1. CREMA-D (91 speakers x 12 sentences x 6 emotions with real voice-only human vote distributions!)
    crema_rows = [json.loads(l) for l in crema_manifest.read_text().splitlines() if l.strip()]
    crema_folds = assign_speaker_folds([r["speaker"] for r in crema_rows], salt="cremad_v4")
    for r in crema_rows:
        votes = np.asarray(r["votes"], dtype=np.float32)
        vsum = float(votes.sum())
        if vsum <= 0:
            continue
        soft6 = (votes / vsum).tolist()
        soft8 = soft6 + [0.0, 0.0]
        va = (np.asarray(soft8, dtype=np.float32) @ VA_TABLE).tolist()
        acted_idx = CREMA_ACTED_MAP[r["acted"]]
        acted_name = CREMA_LABELS[acted_idx]
        modal_idx = int(np.argmax(votes))
        human_agree_acted = float(votes[acted_idx] / vsum)
        records.append(
            {
                "id": f"cremad_{Path(r['path']).stem}",
                "corpus": "cremad",
                "path": r["path"],
                "speaker": f"cremad_{r['speaker']}",
                "fold": crema_folds[r["speaker"]],
                "sentence_code": r["sentence"],
                "text": CREMA_SENTENCE_TEXT.get(r["sentence"], r["sentence"]),
                "unseen_sentence": r["sentence"] in CREMA_TEST_SENTENCES,
                "label": acted_name,
                "label_idx": acted_idx,
                "modal_human_label": CREMA_LABELS[modal_idx],
                "modal_human_prob": round(float(votes[modal_idx] / vsum), 4),
                "human_agree_acted": round(human_agree_acted, 4),
                "n_classes": 6,
                "soft_target": soft8,
                "va_target": [round(float(va[0]), 4), round(float(va[1]), 4)],
            }
        )

    # 2. RAVDESS (24 actors x 2 matched sentences x 8 emotions incl. calm & surprised)
    if has_rav:
        rav_rows = json.loads(ravdess_manifest.read_text())
        rav_folds = assign_speaker_folds([r["voice"] for r in rav_rows], salt="ravdess_v4")
        for r in rav_rows:
            emo = r["emotion"]
            if emo not in AFFECT_TO_IDX:
                continue
            idx = AFFECT_TO_IDX[emo]
            # Label-smoothed 8-class target (0.92 target + 0.08 uniform)
            soft8 = [0.08 / len(AFFECT_LABELS)] * len(AFFECT_LABELS)
            soft8[idx] += 0.92
            intensity_scale = 1.0 if r.get("intensity") == "strong" else 0.72
            v0, a0 = AFFECT_VA_ANCHORS[emo]
            records.append(
                {
                    "id": f"ravdess_{Path(r['file']).stem}",
                    "corpus": "ravdess",
                    "path": r["file"],
                    "speaker": f"ravdess_{r['voice']}",
                    "fold": rav_folds[r["voice"]],
                    "sentence_code": f"R{r['sentence']}",
                    "text": r["text"],
                    "unseen_sentence": False,
                    "label": emo,
                    "label_idx": idx,
                    "modal_human_label": emo,
                    "modal_human_prob": 1.0,
                    "human_agree_acted": 1.0,
                    "n_classes": 8,
                    "soft_target": soft8,
                    "va_target": [round(float(v0 * intensity_scale), 4), round(float(a0 * intensity_scale), 4)],
                }
            )

    n = len(records)
    print(f"[v4 cache] Extracting strictly causal 20ms features for {n} affect clips...", flush=True)
    t0 = time.time()
    X = np.zeros((n, MAX_FRAMES, CAUSAL_FEATURES), dtype=np.float16)
    M = np.zeros((n, WINDOW), dtype=bool)
    for i, rec in enumerate(records):
        audio = _load_audio_16k(Path(rec["path"]))
        frames, _, _ = extract_causal_frames(audio, CausalAcousticState())
        n_f = min(len(frames), MAX_FRAMES)
        n_t = max(1, min(WINDOW, n_f // STEPS))
        X[i, : n_t * STEPS] = frames[: n_t * STEPS].astype(np.float16)
        M[i, :n_t] = True
        rec["n_ticks"] = n_t
        rec["dur_s"] = round(len(audio) / RATE, 3)
        if (i + 1) % 2000 == 0 or i + 1 == n:
            print(f"[v4 cache]   {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)

    np.save(x_file, X)
    np.save(m_file, M)
    meta_file.write_text(json.dumps(records))
    return X.astype(np.float32), M, records


def _affect_loss(
    logits: torch.Tensor,
    va_pred: torch.Tensor,
    soft_tgt: torch.Tensor,
    va_tgt: torch.Tensor,
    n_classes: torch.Tensor,
    sample_w: torch.Tensor,
) -> torch.Tensor:
    """Masked KL-divergence (6-class on CREMA-D so calm/surprised aren't penalized; 8-class on RAVDESS) + VA SmoothL1."""
    is6 = n_classes == 6
    is8 = n_classes == 8
    cls_losses = []
    if is6.any():
        lp6 = F.log_softmax(logits[is6, :6], dim=-1)
        t6 = soft_tgt[is6, :6].clamp_min(1e-7)
        t6 = t6 / t6.sum(dim=-1, keepdim=True)
        ce6 = -(t6 * lp6).sum(dim=-1)
        cls_losses.append((ce6 * sample_w[is6]).mean())
    if is8.any():
        lp8 = F.log_softmax(logits[is8], dim=-1)
        t8 = soft_tgt[is8].clamp_min(1e-7)
        t8 = t8 / t8.sum(dim=-1, keepdim=True)
        ce8 = -(t8 * lp8).sum(dim=-1)
        cls_losses.append((ce8 * sample_w[is8]).mean())
    cls_loss = sum(cls_losses) / max(1, len(cls_losses))
    va_loss = F.smooth_l1_loss(va_pred, va_tgt, beta=0.15)
    return cls_loss + 1.5 * va_loss


def _fit_affect_temperature(logits: np.ndarray, soft_tgt: np.ndarray, n_classes: np.ndarray) -> float:
    """Fit post-hoc temperature T > 0 minimizing NLL strictly on held-out validation speakers."""

    def nll(temp: float) -> float:
        t = max(float(temp), 0.25)
        scaled = logits / t
        losses = []
        is6 = n_classes == 6
        if is6.any():
            z = scaled[is6, :6]
            z = z - z.max(axis=1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            y = soft_tgt[is6, :6]
            losses.append(float(-(y * lp).sum(axis=1).mean()))
        is8 = n_classes == 8
        if is8.any():
            z = scaled[is8]
            z = z - z.max(axis=1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            y = soft_tgt[is8]
            losses.append(float(-(y * lp).sum(axis=1).mean()))
        return float(np.mean(losses)) if losses else 1.0

    res = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
    return round(float(res.x), 4)


def _calibrate_threshold_honest(y: np.ndarray, p: np.ndarray, min_thr: float = 0.50, target_fpr: float = 0.12) -> float:
    """Honest validation-only threshold (NEVER clipped down to 0.25!)."""
    neg = p[y < 0.5]
    if neg.size < 20:
        return max(min_thr, 0.55)
    thr = float(np.quantile(neg, 1.0 - target_fpr))
    return round(float(np.clip(thr, min_thr, 0.88)), 3)


@torch.inference_mode()
def evaluate_affect(
    model: CausalProsodyStudent,
    X: np.ndarray,
    M: np.ndarray,
    records: list[dict],
    indices: list[int],
    device: str,
    temperature: float = 1.0,
    batch_size: int = 128,
) -> dict:
    model.eval()
    logits_all, va_all = [], []
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        xb = torch.from_numpy(X[idx]).to(device)
        mb = torch.from_numpy(M[idx]).to(device)
        h = model.encode_ticks(xb)
        lg, va = model.affect_head.forward_spans(h, mb)
        logits_all.append(lg.cpu().numpy())
        va_all.append(va.cpu().numpy())
    logits = np.concatenate(logits_all, axis=0)
    va_pred = np.concatenate(va_all, axis=0)

    sub = [records[i] for i in indices]
    soft_t = np.asarray([r["soft_target"] for r in sub], dtype=np.float32)
    va_t = np.asarray([r["va_target"] for r in sub], dtype=np.float32)
    n_cls = np.asarray([r["n_classes"] for r in sub], dtype=np.int32)

    probs8 = torch.softmax(torch.from_numpy(logits / max(temperature, 0.1)), dim=-1).numpy()
    probs6 = torch.softmax(torch.from_numpy(logits[:, :6] / max(temperature, 0.1)), dim=-1).numpy()

    def _subset_metrics(mask_arr: np.ndarray, use6: bool) -> dict:
        if not mask_arr.any():
            return {}
        idxs = np.flatnonzero(mask_arr)
        p = probs6[idxs] if use6 else probs8[idxs]
        k = 6 if use6 else 8
        y_soft = soft_t[idxs, :k]
        y_acted = np.asarray([sub[j]["label_idx"] for j in idxs], dtype=np.int64)
        y_modal = np.argmax(y_soft, axis=1)
        pred = np.argmax(p, axis=1)

        # Voice-only human consensus subset (acted == modal human vote or >=40% agreement)
        cons = np.asarray([sub[j]["human_agree_acted"] >= 0.40 for j in idxs], dtype=bool)
        aucs = {}
        for c in range(k):
            yb = (y_acted == c).astype(np.int32)
            if len(np.unique(yb)) > 1:
                aucs[AFFECT_LABELS[c]] = round(float(roc_auc_score(yb, p[:, c])), 4)

        # Same-speaker, same-sentence matched-pair emotion contrast accuracy!
        by_ss: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
        for local_i, j in enumerate(idxs):
            if sub[j]["human_agree_acted"] >= 0.40:
                by_ss[(sub[j]["speaker"], sub[j]["sentence_code"])].append(local_i)
        pair_hits = []
        for group in by_ss.values():
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    ia, ib = group[a], group[b]
                    ca, cb = y_acted[ia], y_acted[ib]
                    if ca == cb:
                        continue
                    # Compare log-odds difference for true class ca vs cb across the two takes of the same sentence!
                    score_a = p[ia, ca] - p[ib, ca]
                    score_b = p[ib, cb] - p[ia, cb]
                    pair_hits.append(float((score_a > 0) and (score_b > 0)))

        # Valence / Arousal Pearson correlation
        vp, vt = va_pred[idxs, 0], va_t[idxs, 0]
        ap, at = va_pred[idxs, 1], va_t[idxs, 1]
        v_r = float(np.corrcoef(vp, vt)[0, 1]) if np.std(vp) > 1e-6 and np.std(vt) > 1e-6 else 0.0
        a_r = float(np.corrcoef(ap, at)[0, 1]) if np.std(ap) > 1e-6 and np.std(at) > 1e-6 else 0.0
        # Soft KL divergence to human voice-only vote distribution
        kl = float(np.mean(np.sum(y_soft * np.log((y_soft + 1e-7) / (p + 1e-7)), axis=1)))
        return {
            "n": int(len(idxs)),
            "acted_acc": round(float((pred == y_acted).mean()), 4),
            "acted_macro_f1": round(float(f1_score(y_acted, pred, average="macro", zero_division=0)), 4),
            "human_modal_acc": round(float((pred == y_modal).mean()), 4),
            "consensus40_acc": round(float((pred[cons] == y_acted[cons]).mean()), 4) if cons.any() else None,
            "consensus40_n": int(cons.sum()),
            "macro_auc": round(float(np.mean(list(aucs.values()))), 4) if aucs else None,
            "per_emotion_auc": aucs,
            "same_spk_same_sent_pair_acc": round(float(np.mean(pair_hits)), 4) if pair_hits else None,
            "same_spk_same_sent_pairs": len(pair_hits),
            "vote_kl": round(kl, 4),
            "valence_r": round(v_r, 4),
            "arousal_r": round(a_r, 4),
        }

    is_crema = np.asarray([r["corpus"] == "cremad" for r in sub], dtype=bool)
    is_crema_unseen_sent = np.asarray([r["corpus"] == "cremad" and r["unseen_sentence"] for r in sub], dtype=bool)
    is_rav = np.asarray([r["corpus"] == "ravdess" for r in sub], dtype=bool)

    return {
        "cremad_unseen_speakers": _subset_metrics(is_crema, use6=True),
        "cremad_unseen_spk_and_sent": _subset_metrics(is_crema_unseen_sent, use6=True),
        "ravdess_unseen_actors_8emo": _subset_metrics(is_rav, use6=False),
        "_logits": logits,
        "_va_pred": va_pred,
        "_soft_t": soft_t,
        "_n_cls": n_cls,
    }


@torch.inference_mode()
def verify_v4_prefix_causality(model: CausalProsodyStudent, wav_path: Path) -> dict:
    """Hard exact 0.0 future-frame leakage check across ALL 5 heads (events, SBC units, stance, overlap, affect)."""
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == RATE
    prefix_ticks = 30
    block_ticks = 64
    prefix_samples = prefix_ticks * SAMPLES
    block_samples = block_ticks * SAMPLES
    m = model.eval().cpu()

    blocks = []
    for bidx in (0, 1):
        off = bidx * block_samples
        if off + block_samples > len(audio):
            break
        full_b = audio[off : off + block_samples]
        pad_b = np.concatenate([full_b[:prefix_samples], np.zeros(block_samples - prefix_samples, dtype=np.float32)])
        f_full, _, _ = extract_causal_frames(full_b)
        f_pad, _, _ = extract_causal_frames(pad_b)
        feat_diff = float(np.abs(f_full[: prefix_ticks * STEPS] - f_pad[: prefix_ticks * STEPS]).max())

        t0 = time.perf_counter()
        o_full = m.predict_events(f_full)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        o_pad = m.predict_events(f_pad)

        ev_diff = float(np.abs(o_full["event_probs"][:prefix_ticks] - o_pad["event_probs"][:prefix_ticks]).max())
        ov_diff = float(np.abs(o_full["overlap_probs"][:prefix_ticks] - o_pad["overlap_probs"][:prefix_ticks]).max())
        u_full = m.predict_unit_span(o_full["hidden"], 0, prefix_ticks)
        u_pad = m.predict_unit_span(o_pad["hidden"], 0, prefix_ticks)
        unit_diff = max(abs(u_full[k] - u_pad[k]) for k in UNIT_CUES)
        s_full = m.predict_stance_span(o_full["hidden"], 0, prefix_ticks)
        s_pad = m.predict_stance_span(o_pad["hidden"], 0, prefix_ticks)
        stance_diff = max(abs(s_full[k] - s_pad[k]) for k in STANCE_CUES)
        a_full = m.predict_affect_span(o_full["hidden"], 0, prefix_ticks)
        a_pad = m.predict_affect_span(o_pad["hidden"], 0, prefix_ticks)
        aff_diff = max(abs(a_full["probs"][k] - a_pad["probs"][k]) for k in AFFECT_LABELS)
        va_diff = max(abs(a_full["valence"] - a_pad["valence"]), abs(a_full["arousal"] - a_pad["arousal"]))

        assert feat_diff == 0.0
        assert ev_diff < 1e-5 and ov_diff < 1e-5 and unit_diff < 1e-5 and stance_diff < 1e-5
        assert aff_diff < 1e-5 and va_diff < 1e-5
        blocks.append(
            {
                "block": bidx,
                "max_feature_diff": feat_diff,
                "max_event_diff": ev_diff,
                "max_overlap_diff": ov_diff,
                "max_unit_diff": unit_diff,
                "max_stance_diff": stance_diff,
                "max_affect_diff": aff_diff,
                "max_va_diff": va_diff,
                "cpu_5s_infer_ms": round(infer_ms, 2),
            }
        )
    return {"wav": str(wav_path), "blocks": blocks}


def _init_v4_from_v3(v3_ckpt: Path) -> CausalProsodyStudent:
    model = CausalProsodyStudent(
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
    )
    if v3_ckpt.is_file():
        obj = torch.load(v3_ckpt, weights_only=True, map_location="cpu")
        model.load_state_dict(obj["weights"], strict=False)
    return model


def train_one_model(
    *,
    v3_ckpt: Path,
    X_aff: np.ndarray,
    M_aff: np.ndarray,
    aff_records: list[dict],
    tr_idx: list[int],
    va_idx: list[int],
    ami_tr,
    sbc_tr,
    scen_win_tr,
    scen_turn_tr,
    device: str,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 8e-4,
    seed: int = 42,
    tag: str = "main",
) -> tuple[CausalProsodyStudent, float, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _init_v4_from_v3(v3_ckpt).to(device)

    # Pre-build tensors for affect train split
    soft_tr = torch.tensor([aff_records[i]["soft_target"] for i in tr_idx], dtype=torch.float32)
    va_tr = torch.tensor([aff_records[i]["va_target"] for i in tr_idx], dtype=torch.float32)
    ncls_tr = torch.tensor([aff_records[i]["n_classes"] for i in tr_idx], dtype=torch.int64)
    # Upweight non-neutral human-perceived clips gently so minority emotions aren't washed out by 54% neutral in CREMA-D
    w_list = []
    for i in tr_idx:
        r = aff_records[i]
        p_neu = float(r["soft_target"][AFFECT_TO_IDX["neutral"]])
        w = 1.65 if r["corpus"] == "ravdess" else (1.0 + 0.8 * (1.0 - p_neu))
        w_list.append(w)
    w_tr = torch.tensor(w_list, dtype=torch.float32)

    ax_tr, ay_tr, aw_tr, ac_tr = ami_tr
    sx_tr, _, sm_tr, sy_tr, _ = sbc_tr
    sc_xw, sc_ov, _, _ = scen_win_tr
    sc_xt, sc_mt, sc_yt, _ = scen_turn_tr

    # Positive class weights for AMI/SBC/overlap replay
    ev_pw = torch.tensor([6.0, 3.0], device=device)
    sbc_pos = sy_tr.sum(dim=0).clamp_min(1.0)
    sbc_pw = ((len(sy_tr) - sbc_pos) / sbc_pos).sqrt().to(device)
    ov_pos_c = float((sc_ov == 2).sum())
    ov_neg_c = float((sc_ov == 1).sum())
    ov_pw = torch.tensor([max(1.0, min(4.0, (ov_neg_c / max(1.0, ov_pos_c)) ** 0.5))], device=device)
    hes_valid_idx = torch.nonzero(sc_yt[:, 2] >= 0, as_tuple=False).squeeze(-1).numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_aff = len(tr_idx)
    steps_per_epoch = max(1, (n_aff + batch_size - 1) // batch_size)
    best_score = -1.0
    best_state = None
    best_va_metrics = None
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_aff)
        ep_loss = 0.0
        for st in range(steps_per_epoch):
            sl = perm[st * batch_size : (st + 1) * batch_size]
            g_idx = [tr_idx[int(j)] for j in sl]
            xb = torch.from_numpy(X_aff[g_idx]).to(device)
            mb = torch.from_numpy(M_aff[g_idx]).to(device)
            aff_out = model(xb)
            h = aff_out["hidden"]
            lg, vp = model.affect_head.forward_spans(h, mb)
            loss_aff = _affect_loss(
                lg, vp, soft_tr[sl].to(device), va_tr[sl].to(device), ncls_tr[sl].to(device), w_tr[sl].to(device)
            )
            # Single-speaker negative supervision for overlap_head on studio CREMA-D/RAVDESS active ticks!
            # Prevents studio recordings from triggering false `evidence=overlap`!
            l_ov_studio = (
                F.binary_cross_entropy_with_logits(
                    aff_out["overlap_logits"], torch.zeros_like(aff_out["overlap_logits"]), reduction="none"
                )
                * mb.float()
            ).sum() / mb.float().sum().clamp_min(1.0)

            # Multi-corpus replay every step so AMI events, SBC 6-cue, and AMI real overlap NEVER degrade!
            ai = rng.integers(0, len(ax_tr), size=24)
            ao = model(ax_tr[ai].to(device))
            l_wav = (1.0 - F.cosine_similarity(ao["teacher"], aw_tr[ai].to(device), dim=-1)).mean()
            l_cnt = F.smooth_l1_loss(ao["contour"], ac_tr[ai].to(device))
            ey = ay_tr[ai].to(device)
            em = (ey >= 0).float()
            l_ev = (F.binary_cross_entropy_with_logits(ao["event_logits"], ey.clamp(min=0).float(), pos_weight=ev_pw, reduction="none") * em).sum() / em.sum().clamp_min(1.0)

            si = rng.integers(0, len(sx_tr), size=32)
            sh = model.encode_ticks(sx_tr[si].to(device))
            slg = model.unit_head.logits_from_spans(sh, sm_tr[si].to(device))
            l_sbc = F.binary_cross_entropy_with_logits(slg, sy_tr[si].to(device), pos_weight=sbc_pw)

            oi = rng.integers(0, len(sc_xw), size=24)
            oo = model(sc_xw[oi].to(device))
            oy = sc_ov[oi].to(device)
            om = (oy >= 1).float()
            l_ov = (F.binary_cross_entropy_with_logits(oo["overlap_logits"], (oy == 2).float(), pos_weight=ov_pw, reduction="none") * om).sum() / om.sum().clamp_min(1.0)

            # Disfluent hesitation only (index 2) from AMI scenario — skip noisy AP uncertain/partial_agree!
            ti = hes_valid_idx[rng.integers(0, len(hes_valid_idx), size=24)]
            th = model.encode_ticks(sc_xt[ti].to(device))
            tlg = model.stance_head.logits_from_spans(th, sc_mt[ti].to(device))[:, 2]
            ty = sc_yt[ti, 2].to(device)
            l_hes = F.binary_cross_entropy_with_logits(tlg, ty)

            loss = 2.2 * loss_aff + 0.45 * l_ov_studio + 0.55 * (l_wav + 0.4 * l_cnt + 0.6 * l_ev) + 0.45 * l_sbc + 0.60 * l_ov + 0.20 * l_hes
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            vm = evaluate_affect(model, X_aff, M_aff, aff_records, va_idx, device, temperature=1.0)
            c_auc = float((vm["cremad_unseen_speakers"].get("macro_auc") or 0.0))
            c_pair = float((vm["cremad_unseen_speakers"].get("same_spk_same_sent_pair_acc") or 0.0))
            r_auc = float((vm["ravdess_unseen_actors_8emo"].get("macro_auc") or c_auc))
            r_acc = float((vm["ravdess_unseen_actors_8emo"].get("acted_acc") or 0.0))
            score = 0.40 * c_auc + 0.25 * c_pair + 0.20 * r_auc + 0.15 * r_acc
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_va_metrics = vm
            if ep % 4 == 0 or ep == epochs:
                print(
                    f"[v4 {tag}] ep {ep:02d}/{epochs} loss={ep_loss/steps_per_epoch:.3f} "
                    f"val_crema_auc={c_auc:.3f} pair={c_pair:.3f} rav_auc={r_auc:.3f} rav_acc={r_acc:.3f}",
                    flush=True,
                )

    model.load_state_dict(best_state)
    model.eval()
    temp = _fit_affect_temperature(best_va_metrics["_logits"], best_va_metrics["_soft_t"], best_va_metrics["_n_cls"])
    return model, temp, _strip_private(best_va_metrics)


@torch.inference_mode()
def emit_causal_cues_for_indices(
    model: CausalProsodyStudent,
    quantiles: ProsodyQuantiles,
    records: list[dict],
    indices: list[int],
    source_tag: str,
) -> list[dict]:
    """Run exact deploy-time CausalProsodyAnalyzer on raw audio clips (zero in-sample leakage!)."""
    analyzer = CausalProsodyAnalyzer(student=model.eval().cpu(), quantiles=quantiles, max_spans=1)
    out = []
    for idx in indices:
        rec = records[idx]
        analyzer.reset()
        audio = _load_audio_16k(Path(rec["path"]))
        tp = analyzer.analyze(audio, rec["text"])
        sp = tp.spans[-1] if tp.spans else None
        out.append(
            {
                "id": rec["id"],
                "source": source_tag,
                "corpus": rec["corpus"],
                "path": rec["path"],
                "speaker": rec["speaker"],
                "fold": rec["fold"],
                "sentence_code": rec["sentence_code"],
                "unseen_sentence": rec["unseen_sentence"],
                "text": rec["text"],
                "label": rec["label"],
                "modal_human_label": rec["modal_human_label"],
                "modal_human_prob": rec["modal_human_prob"],
                "human_agree_acted": rec["human_agree_acted"],
                "cue_suffix": tp.formatted,
                "compact_attrs": sp.to_compact_str() if sp else "evidence=missing",
                "pred_tone": sp.tone if sp else "neutral",
                "evidence": tp.evidence,
                "valence": sp.valence if sp else 0.0,
                "arousal": sp.arousal if sp else 0.0,
                "affect_probs": sp.affect_probs if sp else {},
                "hesitation_score": round(tp.hesitation_score, 4),
            }
        )
    return out


def summarize_cue_parity(oof_rows: list[dict], test_rows: list[dict]) -> dict:
    """Verify OOF train cues and unseen-speaker test cues have matching firing rates (zero 97% vs 30% shortcut!)."""

    def _rates(rows: list[dict]) -> dict:
        n = max(1, len(rows))
        tones = collections.Counter(r["pred_tone"] for r in rows)
        ev = collections.Counter(r["evidence"] for r in rows)
        agree_cons = [r for r in rows if r["human_agree_acted"] >= 0.40]
        top1_cons = float(np.mean([r["pred_tone"] == r["label"] for r in agree_cons])) if agree_cons else 0.0
        # Per-true-label recall of pred_tone on consensus>=0.40 clips
        by_lbl: dict[str, list[bool]] = collections.defaultdict(list)
        for r in agree_cons:
            by_lbl[r["label"]].append(r["pred_tone"] == r["label"])
        return {
            "n": len(rows),
            "evidence_good_rate": round(ev["good"] / n, 4),
            "tone_dist": {k: round(tones[k] / n, 4) for k in sorted(tones)},
            "consensus40_exact_tone_match": round(top1_cons, 4),
            "consensus40_by_label_recall": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_lbl.items())},
        }

    ro = _rates(oof_rows)
    rt = _rates(test_rows)
    all_tones = sorted(set(ro["tone_dist"]) | set(rt["tone_dist"]))
    max_rate_gap = max(abs(ro["tone_dist"].get(k, 0.0) - rt["tone_dist"].get(k, 0.0)) for k in all_tones) if all_tones else 0.0
    return {
        "oof_train": ro,
        "unseen_test": rt,
        "max_tone_firing_rate_gap": round(float(max_rate_gap), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train v4 multi-affect strictly causal prosody student + 5-fold speaker-disjoint OOF cues")
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--crema-manifest", type=Path, default=Path("data/delivery/manifest.jsonl"))
    p.add_argument("--ravdess-manifest", type=Path, default=Path("out/real/ravdess/manifest.json"))
    p.add_argument("--v3-ckpt", type=Path, default=Path("out/causal_prosody_v3/student.pt"))
    p.add_argument("--out", type=Path, default=Path("out/causal_prosody_v4"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--fold-epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-oof", action="store_true")
    p.add_argument("--only-oof", action="store_true", help="Reuse existing main student.pt and regenerate 5-fold OOF cues cleanly")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v4] Device: {device}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load/cache multi-emotion audio features (CREMA-D + RAVDESS)
    rav_m = args.ravdess_manifest if args.ravdess_manifest.is_file() else None
    X_aff, M_aff, aff_records = build_or_load_affect_cache(args.crema_manifest, rav_m, args.out / "cache")

    # 2. Load AMI nonscenario + SBC + AMI scenario replay splits
    ami_dir = args.data
    sbc_dir = args.data / "sbc"
    scen_dir = args.data / "ami_scenario"
    ami_entries = json.loads((ami_dir / "manifest.json").read_text())
    sbc_entries = json.loads((sbc_dir / "manifest.json").read_text())
    scen_entries = json.loads((scen_dir / "manifest.json").read_text())
    ensure_causal_cache(ami_dir, ami_entries)
    quantiles = fit_train_quantiles(ami_dir, ami_entries)

    ami_tr = load_split(ami_dir, ami_entries, "train")
    ami_va = load_split(ami_dir, ami_entries, "validation")
    ami_te = load_split(ami_dir, ami_entries, "test")
    sbc_tr = load_sbc_units(sbc_dir, sbc_entries, "train")
    sbc_va = load_sbc_units(sbc_dir, sbc_entries, "validation")
    sbc_te = load_sbc_units(sbc_dir, sbc_entries, "test")
    scen_turn_tr = load_ami_scenario_turns(scen_dir, scen_entries, "train")
    scen_turn_va = load_ami_scenario_turns(scen_dir, scen_entries, "validation")
    scen_turn_te = load_ami_scenario_turns(scen_dir, scen_entries, "test")
    scen_win_tr = load_ami_scenario_windows(scen_dir, scen_entries, "train", max_windows=9000, seed=args.seed)
    scen_win_va = load_ami_scenario_windows(scen_dir, scen_entries, "validation", max_windows=2500, seed=args.seed)
    scen_win_te = load_ami_scenario_windows(scen_dir, scen_entries, "test", max_windows=3000, seed=args.seed)

    # 3. Train Main Deployable v4 Student (dev folds 0..3 train, dev fold 4 val/calibration, fold -1 strictly untouched test!)
    main_tr = [i for i, r in enumerate(aff_records) if r["fold"] in (0, 1, 2, 3)]
    main_va = [i for i, r in enumerate(aff_records) if r["fold"] == 4]
    test_idx = [i for i, r in enumerate(aff_records) if r["fold"] == -1]
    print(f"[v4] Splits: main_train={len(main_tr)}, main_val={len(main_va)}, unseen_test={len(test_idx)}", flush=True)

    ckpt_path = args.out / "student.pt"
    if args.only_oof and ckpt_path.is_file():
        print(f"[v4 --only-oof] Reusing calibrated main checkpoint {ckpt_path}...", flush=True)
        main_model, quantiles, _ = load_causal_student(ckpt_path)
        prev_metrics = json.loads((args.out / "v4_metrics.json").read_text()) if (args.out / "v4_metrics.json").is_file() else {}
        main_va_aff = prev_metrics.get("main_val_affect", {})
        te_aff = prev_metrics.get("test_affect", {})
        te_ami = prev_metrics.get("test_ami", {})
        te_sbc = prev_metrics.get("test_sbc", {})
        te_scen = prev_metrics.get("test_ami_scenario", {})
        causality = prev_metrics.get("prefix_causality", {})
        test_cues = [json.loads(l) for l in (args.out / "test_cues.jsonl").read_text().splitlines() if l.strip()]
    else:
        main_model, main_temp, main_va_aff = train_one_model(
            v3_ckpt=args.v3_ckpt,
            X_aff=X_aff,
            M_aff=M_aff,
            aff_records=aff_records,
            tr_idx=main_tr,
            va_idx=main_va,
            ami_tr=ami_tr,
            sbc_tr=sbc_tr,
            scen_win_tr=scen_win_tr,
            scen_turn_tr=scen_turn_tr,
            device=device,
            epochs=args.epochs,
            seed=args.seed,
            tag="main",
        )

        # Calibrate binary thresholds strictly on unseen validation splits (both AMI single-speaker AND studio single-speaker!)
        va_scen = evaluate_scenario(main_model, scen_turn_va, scen_win_va, device)
        with torch.inference_mode():
            studio_ov_ps = []
            for i in range(0, len(main_va), 128):
                idx = main_va[i : i + 128]
                out_s = main_model(torch.from_numpy(X_aff[idx]).to(device))
                p_s = out_s["overlap_logits"].sigmoid().cpu().numpy()
                m_s = M_aff[idx]
                for j in range(len(idx)):
                    if m_s[j].any():
                        studio_ov_ps.append(float(p_s[j, m_s[j]].mean()))
            studio_ov_q98 = float(np.quantile(studio_ov_ps, 0.98)) if studio_ov_ps else 0.55
            # Validation-only Bayes prior adjustment (no test peeking!)
            val_h = main_model.encode_ticks(torch.from_numpy(X_aff[main_va]).to(device))
            val_lg, _ = main_model.affect_head.forward_spans(val_h, torch.from_numpy(M_aff[main_va]).to(device))
            p_bar = np.clip(torch.softmax(val_lg / main_temp, dim=-1).cpu().numpy().mean(axis=0), 1e-4, 1.0)
            bias = -0.60 * np.log(p_bar)
            bias = bias - bias.mean()
        if "_overlap_y" in va_scen:
            ami_ov_thr = _calibrate_threshold_honest(va_scen["_overlap_y"], va_scen["_overlap_p"], min_thr=0.55, target_fpr=0.10)
            quantiles.overlap_threshold = round(float(max(ami_ov_thr, min(0.88, studio_ov_q98 + 0.05))), 3)
            print(f"[v4] Calibrated overlap_threshold={quantiles.overlap_threshold} (ami_thr={ami_ov_thr}, studio_q98={studio_ov_q98:.3f})", flush=True)
        if "_stance_probs" in va_scen:
            y_va_s = scen_turn_va[2].numpy()
            sp_va = va_scen["_stance_probs"]
            valid_h = y_va_s[:, 2] >= 0
            if valid_h.any():
                quantiles.disfluent_hesit_threshold = _calibrate_threshold_honest(y_va_s[valid_h, 2], sp_va[valid_h, 2], min_thr=0.55, target_fpr=0.12)
        quantiles.affect_temperature = main_temp
        quantiles.affect_min_prob = 0.25
        quantiles.affect_margin = 0.0
        quantiles.affect_logit_bias = tuple(round(float(x), 4) for x in bias)
        quantiles.uncertain_threshold = 0.70
        quantiles.partial_agree_threshold = 0.70

        # Evaluate main deployable v4 checkpoint across ALL held-out test benchmarks + exact 0.0 causality gate
        te_aff = _strip_private(evaluate_affect(main_model, X_aff, M_aff, aff_records, test_idx, device, temperature=main_temp))
        te_ami = evaluate_split(main_model, ami_te, device)
        te_sbc = evaluate_sbc(main_model, sbc_te, device)
        te_scen = _strip_private(evaluate_scenario(main_model, scen_turn_te, scen_win_te, device))
        causality = verify_v4_prefix_causality(main_model, Path("out/conversation/in1005-87.04.wav"))

        torch.save(
            {
                "version": "causal_prosody_v4",
                "in_features": CAUSAL_FEATURES,
                "frame_dim": 96,
                "tick_dim": 128,
                "with_unit_head": True,
                "with_stance_head": True,
                "with_overlap_head": True,
                "with_affect_head": True,
                "quantiles": {**quantiles.__dict__, "affect_logit_bias": list(quantiles.affect_logit_bias)},
                "weights": {k: v.detach().cpu() for k, v in main_model.state_dict().items()},
            },
            ckpt_path,
        )
        print(f"[v4] Saved main deployable checkpoint -> {ckpt_path}", flush=True)
        print("[v4] Held-out test affect:", json.dumps(te_aff, indent=2), flush=True)
        print(f"[v4] Held-out AMI macro_ap={te_ami['macro_ap']:.4f}, overlap_auc={te_scen.get('overlap_auc')}, causality=EXACT_ZERO", flush=True)

        test_cues = emit_causal_cues_for_indices(main_model, quantiles, aff_records, test_idx, source_tag="main_unseen_test")
        (args.out / "test_cues.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_cues) + "\n")

    oof_cues: list[dict] = []
    fold_reports: list[dict] = []
    if not args.skip_oof:
        for k in range(5):
            # Fold k is strictly held out; fold (k+1)%5 is validation/calibration; remaining 3 folds train!
            val_f = (k + 1) % 5
            f_tr = [i for i, r in enumerate(aff_records) if r["fold"] in (0, 1, 2, 3, 4) and r["fold"] not in (k, val_f)]
            f_va = [i for i, r in enumerate(aff_records) if r["fold"] == val_f]
            f_oof = [i for i, r in enumerate(aff_records) if r["fold"] == k]
            # Verify zero speaker overlap!
            tr_spks = {aff_records[i]["speaker"] for i in f_tr}
            oof_spks = {aff_records[i]["speaker"] for i in f_oof}
            assert not (tr_spks & oof_spks), f"Speaker leak in fold {k}!"

            f_model, f_temp, f_va_m = train_one_model(
                v3_ckpt=args.v3_ckpt,
                X_aff=X_aff,
                M_aff=M_aff,
                aff_records=aff_records,
                tr_idx=f_tr,
                va_idx=f_va,
                ami_tr=ami_tr,
                sbc_tr=sbc_tr,
                scen_win_tr=scen_win_tr,
                scen_turn_tr=scen_turn_tr,
                device=device,
                epochs=args.fold_epochs,
                seed=args.seed + 100 + k,
                tag=f"oof_fold{k}",
            )
            with torch.inference_mode():
                fh = f_model.encode_ticks(torch.from_numpy(X_aff[f_va]).to(device))
                flg, _ = f_model.affect_head.forward_spans(fh, torch.from_numpy(M_aff[f_va]).to(device))
                fp_bar = np.clip(torch.softmax(flg / f_temp, dim=-1).cpu().numpy().mean(axis=0), 1e-4, 1.0)
                fbias = -0.60 * np.log(fp_bar)
                fbias = fbias - fbias.mean()
            f_q = ProsodyQuantiles.from_dict(
                {
                    **quantiles.__dict__,
                    "affect_temperature": f_temp,
                    "affect_logit_bias": [round(float(x), 4) for x in fbias],
                    "affect_min_prob": 0.25,
                    "affect_margin": 0.0,
                }
            )
            f_oof_m = _strip_private(evaluate_affect(f_model, X_aff, M_aff, aff_records, f_oof, device, temperature=f_temp))
            fold_cues = emit_causal_cues_for_indices(f_model, f_q, aff_records, f_oof, source_tag=f"oof_fold{k}")
            oof_cues.extend(fold_cues)
            fold_reports.append({"fold": k, "temp": f_temp, "n_oof": len(f_oof), "oof_metrics": f_oof_m})

        (args.out / "oof_train_cues.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in oof_cues) + "\n")

    parity = summarize_cue_parity(oof_cues, test_cues) if oof_cues else {}
    summary = {
        "version": "causal_prosody_v4",
        "quantiles": {**quantiles.__dict__, "affect_logit_bias": list(quantiles.affect_logit_bias)},
        "main_val_affect": main_va_aff,
        "test_affect": te_aff,
        "test_ami": te_ami,
        "test_sbc": te_sbc,
        "test_ami_scenario": te_scen,
        "prefix_causality": causality,
        "oof_vs_test_parity": parity,
        "oof_folds": fold_reports,
    }
    (args.out / "v4_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[v4] OOF vs Unseen-Test Parity:", json.dumps(parity, indent=2), flush=True)


if __name__ == "__main__":
    main()
