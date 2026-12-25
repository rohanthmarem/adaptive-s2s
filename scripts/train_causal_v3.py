from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from adaptive_s2s.causal_prosody import (
    CAUSAL_FEATURES,
    CONTOUR_CHANNELS,
    EVENT_LABELS,
    STANCE_CUES,
    TICK_S,
    UNIT_CUES,
    WAVLM_DIM,
    CausalProsodyStudent,
    ProsodyQuantiles,
    contour_targets_from_causal,
    extract_causal_frames,
    load_causal_student,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, SAMPLES, STEPS
from train_causal_joint import evaluate_sbc, load_sbc_units
from train_causal_student import ensure_causal_cache, evaluate_split, fit_train_quantiles, load_split


def load_ami_scenario_turns(scen_dir: Path, entries: list[dict], split: str):
    """Load strictly causal 20ms spans for clean zero-overlap AMI scenario turns.

    Labels are 3-dim with -1 masking:
      0: uncertain (UNC in AP types, valid on AP target turns)
      1: partial_agree (PART in AP types, valid on AP target turns)
      2: disfluent_hesit (disfluency hesitation tag, valid only on the 40 disfluency meetings)
    """
    causal_dir = scen_dir / "causal"
    turns_dir = scen_dir / "turns"
    past_ticks = 16  # 1.28s strictly past context
    total_ticks = past_ticks + WINDOW  # 80 ticks = 6.40s
    total_frames = total_ticks * STEPS

    x_list, m_list, y_list, rows = [], [], [], []
    for rec in entries:
        if rec["split"] != split:
            continue
        name = rec["meeting"]
        x20 = np.load(causal_dir / f"{name}.npy", mmap_mode="r")
        n_ticks = len(x20) // STEPS
        tfile = turns_dir / f"{name}.jsonl"
        if not tfile.is_file():
            continue
        for line in tfile.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("clean"):
                continue
            has_ap = bool(row.get("ap_types"))
            dsfl = row.get("dsfl_hesit")
            if not has_ap and dsfl is None:
                continue

            start = max(0, round(float(row["start"]) / TICK_S))
            end = min(n_ticks, max(start + 1, round(float(row["end"]) / TICK_S)))
            span_len = end - start
            if not (1 <= span_len <= WINDOW):
                continue

            ctx_start = max(0, start - past_ticks)
            actual_past = start - ctx_start
            seq_ticks = actual_past + span_len
            f_slice = np.asarray(x20[ctx_start * STEPS : end * STEPS], dtype=np.float32)

            x_pad = np.zeros((total_frames, CAUSAL_FEATURES), dtype=np.float32)
            x_pad[: seq_ticks * STEPS] = f_slice
            mask = np.zeros(total_ticks, dtype=bool)
            mask[actual_past : actual_past + span_len] = True

            y_unc = (1.0 if row["uncertain"] else 0.0) if has_ap else -1.0
            y_part = (1.0 if row["partial_agree"] else 0.0) if has_ap else -1.0
            y_hes = (1.0 if dsfl else 0.0) if dsfl is not None else -1.0

            x_list.append(x_pad)
            m_list.append(mask)
            y_list.append([y_unc, y_part, y_hes])
            rows.append(row)

    return (
        torch.from_numpy(np.stack(x_list)),
        torch.from_numpy(np.stack(m_list)),
        torch.tensor(y_list, dtype=torch.float32),
        rows,
    )


def load_ami_scenario_windows(scen_dir: Path, entries: list[dict], split: str, max_windows: int = 0, seed: int = 42):
    """Load 5.12s causal windows for overlap detection (2 vs 1, masking silence 0) + frame events + contour."""
    causal_dir = scen_dir / "causal"
    overlap_dir = scen_dir / "overlap"
    events_dir = scen_dir / "events"
    win_frames = WINDOW * STEPS

    xs, ovs, evs, cs = [], [], [], []
    for rec in entries:
        if rec["split"] != split:
            continue
        name = rec["meeting"]
        x20 = np.load(causal_dir / f"{name}.npy").astype(np.float32)
        ov = np.load(overlap_dir / f"{name}.npy")  # (ticks,) uint8: 0=sil, 1=single, 2=overlap
        ev = np.load(events_dir / f"{name}.npy")  # (ticks, 2) int8
        n_ticks = min(len(ov), len(ev), len(x20) // STEPS)
        n_full = (n_ticks // WINDOW) * WINDOW
        if n_full == 0:
            continue
        x_use = x20[: n_full * STEPS]
        c_use = contour_targets_from_causal(x_use)
        xs.append(x_use.reshape(-1, win_frames, CAUSAL_FEATURES))
        ovs.append(ov[:n_full].reshape(-1, WINDOW))
        evs.append(ev[:n_full].reshape(-1, WINDOW, len(EVENT_LABELS)))
        cs.append(c_use.reshape(-1, WINDOW, CONTOUR_CHANNELS))

    X = np.concatenate(xs, axis=0)
    OV = np.concatenate(ovs, axis=0)
    EV = np.concatenate(evs, axis=0)
    C = np.concatenate(cs, axis=0)

    if max_windows > 0 and len(X) > max_windows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=max_windows, replace=False)
        idx.sort()
        X, OV, EV, C = X[idx], OV[idx], EV[idx], C[idx]

    return (
        torch.from_numpy(X),
        torch.from_numpy(OV.astype(np.int64)),
        torch.from_numpy(EV.astype(np.int8)),
        torch.from_numpy(C),
    )


def _scenario_matched_pairs(rows: list[dict], scores: np.ndarray) -> dict:
    """Evaluate same-(team, global_speaker, norm_text) POS vs UNC/PART ranking accuracy."""
    groups: dict[tuple[str, str, str], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        nt = r.get("norm_text", "")
        if nt and r.get("global_speaker") and r.get("ap_types"):
            groups[(r["team"], r["global_speaker"], nt)].append(i)

    unc_hits, any_hits = [], []
    for idxs in groups.values():
        pos = [i for i in idxs if r_is_pos(rows[i])]
        unc = [i for i in idxs if rows[i]["uncertain"] and not rows[i]["positive"]]
        unc_or_part = [i for i in idxs if (rows[i]["uncertain"] or rows[i]["partial_agree"]) and not rows[i]["positive"]]
        for i, j in zip(unc, pos):
            unc_hits.append((int(scores[i] > scores[j]) + int(scores[i] >= scores[j])) / 2.0)
        for i, j in zip(unc_or_part, pos):
            any_hits.append((int(scores[i] > scores[j]) + int(scores[i] >= scores[j])) / 2.0)

    return {
        "pos_vs_unc_pairs": len(unc_hits),
        "pos_vs_unc_acc": round(float(np.mean(unc_hits)), 4) if unc_hits else None,
        "pos_vs_unc_or_part_pairs": len(any_hits),
        "pos_vs_unc_or_part_acc": round(float(np.mean(any_hits)), 4) if any_hits else None,
    }


def r_is_pos(row: dict) -> bool:
    return bool(row["positive"] and not row["uncertain"] and not row["partial_agree"])


@torch.inference_mode()
def evaluate_scenario(model: CausalProsodyStudent, turn_split, win_split, device: str, batch_size: int = 128) -> dict:
    x, mask, y, rows = turn_split
    model.eval()
    stance_probs_list, appeal_probs_list = [], []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        mb = mask[i : i + batch_size].to(device)
        h = model.encode_ticks(xb)
        if model.stance_head is not None:
            stance_probs_list.append(model.stance_head.logits_from_spans(h, mb).sigmoid().cpu().numpy())
        if model.unit_head is not None:
            # appeal is index 5 in UNIT_CUES
            appeal_probs_list.append(model.unit_head.logits_from_spans(h, mb).sigmoid()[:, 5].cpu().numpy())

    y_np = y.numpy()
    result: dict = {}

    if stance_probs_list:
        sp = np.concatenate(stance_probs_list, axis=0)
        aps = {}
        aucs = {}
        for d, name in enumerate(STANCE_CUES):
            valid = y_np[:, d] >= 0
            if valid.any() and len(np.unique(y_np[valid, d])) > 1:
                aps[name] = round(float(average_precision_score(y_np[valid, d], sp[valid, d])), 4)
                aucs[name] = round(float(roc_auc_score(y_np[valid, d], sp[valid, d])), 4)
        # Combined UNC or PART score = max(uncertain, partial_agree)
        valid_ap = y_np[:, 0] >= 0
        y_any = ((y_np[valid_ap, 0] > 0.5) | (y_np[valid_ap, 1] > 0.5)).astype(np.float32)
        s_any = np.maximum(sp[valid_ap, 0], sp[valid_ap, 1])
        aps["unc_or_part"] = round(float(average_precision_score(y_any, s_any)), 4)
        aucs["unc_or_part"] = round(float(roc_auc_score(y_any, s_any)), 4)
        result["stance_ap"] = aps
        result["stance_auc"] = aucs
        result["stance_macro_ap"] = round(float(np.mean([aps[k] for k in STANCE_CUES if k in aps])), 4)
        result["matched_pairs_stance"] = _scenario_matched_pairs(rows, np.maximum(sp[:, 0], sp[:, 1]))
        result["_stance_probs"] = sp

    if appeal_probs_list:
        ap_s = np.concatenate(appeal_probs_list, axis=0)
        valid_ap = y_np[:, 0] >= 0
        y_any = ((y_np[valid_ap, 0] > 0.5) | (y_np[valid_ap, 1] > 0.5)).astype(np.float32)
        result["zero_shot_sbc_appeal_on_unc_or_part_auc"] = round(float(roc_auc_score(y_any, ap_s[valid_ap])), 4)
        result["matched_pairs_sbc_appeal"] = _scenario_matched_pairs(rows, ap_s)

    # Overlap detection evaluation (multi-speaker=2 vs single-speaker=1, ignoring silence=0)
    if model.overlap_head is not None and win_split is not None:
        xw, ovw, _, _ = win_split
        ov_preds = []
        for i in range(0, len(xw), batch_size):
            xb = xw[i : i + batch_size].to(device)
            out = model(xb)
            ov_preds.append(out["overlap_logits"].sigmoid().cpu().numpy())
        ov_p = np.concatenate(ov_preds, axis=0).reshape(-1)
        ov_y = ovw.numpy().reshape(-1)
        speech_mask = ov_y >= 1
        y_bin = (ov_y[speech_mask] == 2).astype(np.int32)
        p_bin = ov_p[speech_mask]
        result["overlap_ap"] = round(float(average_precision_score(y_bin, p_bin)), 4)
        result["overlap_auc"] = round(float(roc_auc_score(y_bin, p_bin)), 4)
        result["overlap_pos_rate"] = round(float(y_bin.mean()), 4)
        result["_overlap_y"] = y_bin
        result["_overlap_p"] = p_bin

    # Out-of-sample spot-check on TS3008d Speaker B "Yeah?" (461.49s UNC) vs "Yeah." (1096.23s POS)
    ts_spots = []
    if stance_probs_list:
        sp = result["_stance_probs"]
        for i, r in enumerate(rows):
            if r["meeting"] == "TS3008d" and r["speaker"] == "B" and r["norm_text"] == "yeah":
                if abs(r["start"] - 461.49) < 2.0 or abs(r["start"] - 1096.23) < 2.0:
                    ts_spots.append(
                        {
                            "start": r["start"],
                            "text": r["text"],
                            "ap_types": r["ap_types"],
                            "uncertain_p": round(float(sp[i, 0]), 4),
                            "partial_p": round(float(sp[i, 1]), 4),
                        }
                    )
    if ts_spots:
        result["ts3008d_spot_check"] = ts_spots

    return result


def _calibrate_threshold(y: np.ndarray, p: np.ndarray, target_fpr: float = 0.15, default: float = 0.55) -> float:
    """Pick clean operating threshold on validation split controlling false-positive rate."""
    neg = p[y < 0.5]
    if neg.size < 20:
        return default
    thr = float(np.quantile(neg, 1.0 - target_fpr))
    return round(float(np.clip(thr, 0.25, 0.88)), 3)


@torch.inference_mode()
def verify_v3_prefix_causality(model: CausalProsodyStudent, wav_path: Path) -> dict:
    """Hard exact 0.0 future-frame leakage check across ALL 4 heads (events, SBC units, AMI stance, overlap)."""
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
        ov_diff = float(np.abs(o_full["overlap_probs"][:prefix_ticks] - o_pad["overlap_probs"][:prefix_ticks]).max()) if "overlap_probs" in o_full else 0.0
        changed_ticks = int((np.abs(o_full["event_probs"][:prefix_ticks] - o_pad["event_probs"][:prefix_ticks]).max(axis=-1) > 1e-5).sum())

        u_full = m.predict_unit_span(o_full["hidden"], 0, prefix_ticks)
        u_pad = m.predict_unit_span(o_pad["hidden"], 0, prefix_ticks)
        unit_diff = max(abs(u_full[k] - u_pad[k]) for k in UNIT_CUES)

        s_full = m.predict_stance_span(o_full["hidden"], 0, prefix_ticks)
        s_pad = m.predict_stance_span(o_pad["hidden"], 0, prefix_ticks)
        stance_diff = max(abs(s_full[k] - s_pad[k]) for k in STANCE_CUES)

        assert feat_diff == 0.0, f"Feature causality failed: {feat_diff}"
        assert ev_diff < 1e-5 and changed_ticks == 0, f"Event causality failed: {ev_diff}"
        assert ov_diff < 1e-5, f"Overlap causality failed: {ov_diff}"
        assert unit_diff < 1e-5, f"Unit head causality failed: {unit_diff}"
        assert stance_diff < 1e-5, f"Stance head causality failed: {stance_diff}"

        blocks.append(
            {
                "block": bidx,
                "max_feature_diff": feat_diff,
                "max_event_prob_diff": ev_diff,
                "max_overlap_prob_diff": ov_diff,
                "max_unit_prob_diff": unit_diff,
                "max_stance_prob_diff": stance_diff,
                "changed_ticks": changed_ticks,
                "cpu_5s_infer_ms": round(infer_ms, 2),
            }
        )
    return {"wav": str(wav_path), "blocks": blocks}


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def train(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ami_dir = args.data
    sbc_dir = args.data / "sbc"
    scen_dir = args.data / "ami_scenario"

    ami_entries = json.loads((ami_dir / "manifest.json").read_text())
    sbc_entries = json.loads((sbc_dir / "manifest.json").read_text())
    scen_entries = json.loads((scen_dir / "manifest.json").read_text())
    ensure_causal_cache(ami_dir, ami_entries)

    quantiles = fit_train_quantiles(ami_dir, ami_entries)

    print("Loading AMI nonscenario splits...", flush=True)
    ami_tr = load_split(ami_dir, ami_entries, "train")
    ami_va = load_split(ami_dir, ami_entries, "validation")
    ami_te = load_split(ami_dir, ami_entries, "test")

    print("Loading SBC phrase splits...", flush=True)
    sbc_tr = load_sbc_units(sbc_dir, sbc_entries, "train")
    sbc_va = load_sbc_units(sbc_dir, sbc_entries, "validation")
    sbc_te = load_sbc_units(sbc_dir, sbc_entries, "test")

    print("Loading AMI scenario clean turns + overlap windows...", flush=True)
    sc_turn_tr = load_ami_scenario_turns(scen_dir, scen_entries, "train")
    sc_turn_va = load_ami_scenario_turns(scen_dir, scen_entries, "validation")
    sc_turn_te = load_ami_scenario_turns(scen_dir, scen_entries, "test")

    sc_win_tr = load_ami_scenario_windows(scen_dir, scen_entries, "train", max_windows=18000, seed=args.seed)
    sc_win_va = load_ami_scenario_windows(scen_dir, scen_entries, "validation", max_windows=4000, seed=args.seed)
    sc_win_te = load_ami_scenario_windows(scen_dir, scen_entries, "test", max_windows=4000, seed=args.seed)

    print(
        f"AMI nonscen: tr={len(ami_tr[0])} va={len(ami_va[0])} te={len(ami_te[0])} | "
        f"SBC units: tr={len(sbc_tr[0])} va={len(sbc_va[0])} te={len(sbc_te[0])} | "
        f"AMI scen clean turns: tr={len(sc_turn_tr[0])} va={len(sc_turn_va[0])} te={len(sc_turn_te[0])} | "
        f"AMI scen ov wins: tr={len(sc_win_tr[0])} va={len(sc_win_va[0])} te={len(sc_win_te[0])}",
        flush=True,
    )

    device = args.device

    # Baseline comparison: evaluate existing v2 student zero-shot on AMI scenario test!
    v2_baseline = None
    v2_ckpt = Path("out/causal_prosody/student.pt")
    if v2_ckpt.is_file():
        v2_model, _, _ = load_causal_student(v2_ckpt)
        v2_model = v2_model.to(device)
        v2_baseline = {
            "ami_nonscen_test": evaluate_split(v2_model, ami_te, device),
            "sbc_test": evaluate_sbc(v2_model, sbc_te, device),
            "ami_scenario_test": _strip_private(evaluate_scenario(v2_model, sc_turn_te, None, device)),
        }
        print("V2 BASELINE ON AMI SCENARIO TEST:", json.dumps(v2_baseline["ami_scenario_test"], indent=2), flush=True)
        del v2_model

    model = CausalProsodyStudent(with_unit_head=True, with_stance_head=True, with_overlap_head=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CausalProsodyStudent(v3_3corpus) params={n_params:,} device={device}", flush=True)

    event_pw = torch.tensor([6.0, 3.0], device=device)

    sbc_pos = sbc_tr[3].sum(0).clamp_min(1.0)
    unit_pw = ((len(sbc_tr[3]) - sbc_pos) / sbc_pos).sqrt().to(device)
    with torch.no_grad():
        model.unit_head.proj[-1].bias.copy_(-unit_pw.log())

    # Masked pos_weight for AMI scenario 3 stance cues
    y_st = sc_turn_tr[2]
    st_pw_list = []
    for d in range(len(STANCE_CUES)):
        valid = y_st[:, d] >= 0
        pos = y_st[valid, d].sum().clamp_min(1.0)
        neg = (valid.sum() - pos).clamp_min(1.0)
        st_pw_list.append(float((neg / pos).sqrt().clamp(1.0, 6.0)))
    stance_pw = torch.tensor(st_pw_list, device=device)
    with torch.no_grad():
        model.stance_head.proj[-1].bias.copy_(-stance_pw.log())

    # Overlap pos_weight (multi-speaker=2 vs single-speaker=1)
    ov_flat = sc_win_tr[1].reshape(-1)
    n_ov2 = int((ov_flat == 2).sum())
    n_ov1 = int((ov_flat == 1).sum())
    ov_pw = torch.tensor([max(1.0, min(4.0, (n_ov1 / max(1, n_ov2)) ** 0.5))], device=device)
    print(f"pos_weights: stance={stance_pw.tolist()} overlap={ov_pw.item():.3f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.05)

    x_ami, y_ami, t_ami, c_ami = ami_tr
    x_sbc, t_sbc, m_sbc, y_sbc, _ = sbc_tr
    x_sct, m_sct, y_sct, _ = sc_turn_tr
    x_scw, ov_scw, ev_scw, c_scw = sc_win_tr

    # Separate AP turn indices vs all scenario turn indices so every batch sees >=48 clean AP turns!
    ap_turn_indices = torch.nonzero(y_sct[:, 0] >= 0, as_tuple=False).squeeze(-1)
    hes_turn_indices = torch.nonzero(y_sct[:, 2] >= 0, as_tuple=False).squeeze(-1)
    half_b = max(16, args.batch_size // 2)

    # Step count anchored to our largest training splits (~95 steps/epoch)
    n_steps = max(40, min(len(x_ami) // args.batch_size, len(x_sbc) // args.batch_size))

    best_score = -1.0
    best_state = None
    best_val_sc = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        ami_b = torch.randperm(len(x_ami)).tensor_split(n_steps)
        sbc_b = torch.randperm(len(x_sbc)).tensor_split(n_steps)
        ap_pick = ap_turn_indices[torch.randint(0, len(ap_turn_indices), (n_steps * half_b,))].split(half_b)
        hes_pick = hes_turn_indices[torch.randint(0, len(hes_turn_indices), (n_steps * half_b,))].split(half_b)
        sct_b = [torch.cat([a, b], dim=0) for a, b in zip(ap_pick, hes_pick, strict=True)]
        scw_idx = torch.randint(0, len(x_scw), (n_steps * args.batch_size,))
        scw_b = scw_idx.split(args.batch_size)

        tot_loss = 0.0
        for ai, si, ti, wi in zip(ami_b, sbc_b, sct_b, scw_b, strict=True):
            # 1. AMI nonscenario: events + WavLM teacher + contour
            xa, ya, ta, ca = x_ami[ai].to(device), y_ami[ai].to(device), t_ami[ai].to(device), c_ami[ai].to(device)
            out_a = model(xa)
            valid_evt = ya >= 0
            evt_loss = (
                F.binary_cross_entropy_with_logits(
                    out_a["event_logits"], ya.float().clamp_min(0), pos_weight=event_pw, reduction="none"
                )
                * valid_evt
            ).sum() / valid_evt.sum().clamp_min(1)
            valid_t = valid_evt.any(dim=-1)
            t_loss_a = 0.7 * (1.0 - F.cosine_similarity(out_a["teacher"][valid_t], ta[valid_t], dim=-1)).mean() + 0.3 * F.smooth_l1_loss(out_a["teacher"][valid_t], ta[valid_t])
            c_loss_a = F.smooth_l1_loss(out_a["contour"][valid_t], ca[valid_t])

            # 2. SBC: 6 conversational phrase cues + WavLM teacher
            xs, ts, ms, ys = x_sbc[si].to(device), t_sbc[si].to(device), m_sbc[si].to(device), y_sbc[si].to(device)
            out_s = model(xs)
            unit_logits = model.unit_head.logits_from_spans(out_s["hidden"], ms)
            unit_loss = F.binary_cross_entropy_with_logits(unit_logits, ys, pos_weight=unit_pw)
            t_loss_s = 0.7 * (1.0 - F.cosine_similarity(out_s["teacher"][ms], ts[ms], dim=-1)).mean() + 0.3 * F.smooth_l1_loss(out_s["teacher"][ms], ts[ms])

            # 3. AMI scenario clean turns: 3-cue stance/hesitation head (masked)
            xst, mst, yst = x_sct[ti].to(device), m_sct[ti].to(device), y_sct[ti].to(device)
            h_st = model.encode_ticks(xst)
            st_logits = model.stance_head.logits_from_spans(h_st, mst)
            valid_st = yst >= 0
            st_loss = (
                F.binary_cross_entropy_with_logits(
                    st_logits, yst.clamp_min(0.0), pos_weight=stance_pw, reduction="none"
                )
                * valid_st
            ).sum() / valid_st.sum().clamp_min(1)

            # 4. AMI scenario full windows: multi-speaker overlap detector + extra laugh/filler + contour
            xsw, ovw, evw, csw = x_scw[wi].to(device), ov_scw[wi].to(device), ev_scw[wi].to(device), c_scw[wi].to(device)
            out_w = model(xsw)
            speech_m = ovw >= 1
            ov_target = (ovw == 2).float()
            ov_loss = (
                F.binary_cross_entropy_with_logits(
                    out_w["overlap_logits"], ov_target, pos_weight=ov_pw, reduction="none"
                )
                * speech_m
            ).sum() / speech_m.sum().clamp_min(1)
            valid_evw = evw >= 0
            evw_loss = (
                F.binary_cross_entropy_with_logits(
                    out_w["event_logits"], evw.float().clamp_min(0), pos_weight=event_pw, reduction="none"
                )
                * valid_evw
            ).sum() / valid_evw.sum().clamp_min(1)
            cw_loss = F.smooth_l1_loss(out_w["contour"], csw)

            loss = (
                0.8 * evt_loss
                + 0.4 * evw_loss
                + 1.0 * unit_loss
                + 1.1 * st_loss
                + 0.8 * ov_loss
                + 0.45 * (t_loss_a + t_loss_s)
                + 0.20 * (c_loss_a + cw_loss)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())

        sched.step()
        va_ami = evaluate_split(model, ami_va, device)
        va_sbc = evaluate_sbc(model, sbc_va, device)
        va_sc = evaluate_scenario(model, sc_turn_va, sc_win_va, device)
        combined = (
            0.25 * va_ami["macro_ap"]
            + 0.30 * va_sbc["macro_ap"]
            + 0.30 * va_sc["stance_macro_ap"]
            + 0.15 * va_sc["overlap_ap"]
        )
        history.append(
            {
                "epoch": epoch,
                "loss": round(tot_loss / n_steps, 4),
                "ami_val": round(va_ami["macro_ap"], 4),
                "sbc_val": round(va_sbc["macro_ap"], 4),
                "stance_val": va_sc["stance_macro_ap"],
                "unc_or_part_auc": va_sc["stance_auc"]["unc_or_part"],
                "overlap_auc": va_sc["overlap_auc"],
            }
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={tot_loss/n_steps:.4f} "
            f"ami={va_ami['macro_ap']:.3f} sbc={va_sbc['macro_ap']:.3f} "
            f"stance_ap={va_sc['stance_macro_ap']:.3f} (unc_auc={va_sc['stance_auc']['unc_or_part']:.3f} "
            f"hes_ap={va_sc['stance_ap'].get('disfluent_hesit', 0.0):.3f}) ov_auc={va_sc['overlap_auc']:.3f}",
            flush=True,
        )
        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_sc = va_sc

    assert best_state is not None and best_val_sc is not None
    model.load_state_dict(best_state)

    # Calibrate stance & overlap operating thresholds strictly on validation split
    y_val_st = sc_turn_va[2].numpy()
    p_val_st = best_val_sc["_stance_probs"]
    valid_ap_va = y_val_st[:, 0] >= 0
    quantiles.uncertain_threshold = _calibrate_threshold(y_val_st[valid_ap_va, 0], p_val_st[valid_ap_va, 0], target_fpr=0.14, default=0.52)
    quantiles.partial_agree_threshold = _calibrate_threshold(y_val_st[valid_ap_va, 1], p_val_st[valid_ap_va, 1], target_fpr=0.12, default=0.55)
    valid_hes_va = y_val_st[:, 2] >= 0
    if valid_hes_va.any():
        quantiles.disfluent_hesit_threshold = _calibrate_threshold(y_val_st[valid_hes_va, 2], p_val_st[valid_hes_va, 2], target_fpr=0.15, default=0.55)
    quantiles.overlap_threshold = _calibrate_threshold(best_val_sc["_overlap_y"], best_val_sc["_overlap_p"], target_fpr=0.12, default=0.65)

    te_ami = evaluate_split(model, ami_te, device)
    te_sbc = evaluate_sbc(model, sbc_te, device)
    te_sc = _strip_private(evaluate_scenario(model, sc_turn_te, sc_win_te, device))
    causality = verify_v3_prefix_causality(model, Path("out/conversation/in1005-87.04.wav"))

    print("\n=== V3 TEST RESULTS (STRICTLY UNSEEN SPEAKERS & TEAMS) ===", flush=True)
    print("AMI NONSCEN TEST:", json.dumps(te_ami, indent=2), flush=True)
    print("SBC TEST:", json.dumps(te_sbc, indent=2), flush=True)
    print("AMI SCENARIO TEST:", json.dumps(te_sc, indent=2), flush=True)
    print("CAUSALITY (0.0 LEAKAGE CHECK):", json.dumps(causality, indent=2), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "student.pt"
    torch.save(
        {
            "variant": "causal_student_v3_3corpus",
            "with_unit_head": True,
            "with_stance_head": True,
            "with_overlap_head": True,
            "in_features": CAUSAL_FEATURES,
            "frame_dim": 96,
            "tick_dim": 128,
            "teacher_dim": WAVLM_DIM,
            "unit_labels": UNIT_CUES,
            "stance_labels": STANCE_CUES,
            "seed": args.seed,
            "quantiles": quantiles.__dict__,
            "weights": best_state,
            "ami_test": te_ami,
            "sbc_test": te_sbc,
            "ami_scenario_test": te_sc,
            "causality": causality,
        },
        ckpt,
    )
    metrics_payload = {
        "variant": "causal_student_v3_3corpus",
        "seed": args.seed,
        "params": n_params,
        "quantiles": quantiles.__dict__,
        "v2_baseline": v2_baseline,
        "v3_results": {
            "ami_nonscen_test": te_ami,
            "sbc_test": te_sbc,
            "ami_scenario_test": te_sc,
            "causality": causality,
        },
        "history": history,
    }
    (args.out / "v3_metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n")
    print(f"Saved v3 3-corpus causal student to {ckpt}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train v3 strictly causal 3-corpus prosody & hesitation student")
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/causal_prosody_v3"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
