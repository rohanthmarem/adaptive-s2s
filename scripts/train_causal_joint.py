from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from adaptive_s2s.causal_prosody import (
    CAUSAL_FEATURES,
    CONTOUR_CHANNELS,
    EVENT_LABELS,
    TICK_S,
    UNIT_CUES,
    WAVLM_DIM,
    CausalProsodyStudent,
    contour_targets_from_causal,
    extract_causal_frames,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, SAMPLES, STEPS
from train_causal_student import ensure_causal_cache, evaluate_split, fit_train_quantiles, load_split


def load_sbc_units(sbc_dir: Path, entries: list[dict], split: str):
    """Load strictly causal 20ms windows for SBC phrase units (zero future lookahead past unit end)."""
    causal_dir = sbc_dir / "causal"
    wavlm_dir = sbc_dir / "wavlm"
    win_frames = WINDOW * STEPS  # 256 frames = 5.12s (max SBC unit duration)

    x_list, t_list, m_list, y_list, rows = [], [], [], [], []
    # Also include 1.28s (16 ticks) of strictly PAST context before each unit so causal TCN has warm history!
    past_ticks = 16
    total_ticks = past_ticks + WINDOW  # 80 ticks = 6.40s
    total_frames = total_ticks * STEPS

    for rec in entries:
        if rec["split"] != split:
            continue
        name = rec["meeting"]
        x20 = np.load(causal_dir / f"{name}.npy")  # (ticks*4, 42) float16
        wl = np.load(wavlm_dir / f"{name}.npy")  # (ticks, 768) float16
        n_ticks = min(len(wl), len(x20) // STEPS)

        for line in (sbc_dir / f"{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            start = round(row["start"] / TICK_S)
            end = min(n_ticks, round(row["end"] / TICK_S))
            span_len = end - start
            if not (1 <= span_len <= WINDOW):
                continue

            # Extract [start - past_ticks, end) padded on left/right — ZERO ticks after `end`!
            ctx_start = max(0, start - past_ticks)
            actual_past = start - ctx_start
            seq_ticks = actual_past + span_len
            f_slice = x20[ctx_start * STEPS : end * STEPS].astype(np.float32)
            w_slice = wl[ctx_start:end].astype(np.float32)

            x_pad = np.zeros((total_frames, CAUSAL_FEATURES), dtype=np.float32)
            x_pad[: seq_ticks * STEPS] = f_slice
            w_pad = np.zeros((total_ticks, WAVLM_DIM), dtype=np.float32)
            w_pad[:seq_ticks] = w_slice

            # Mask selects STRICTLY the phrase span [actual_past, actual_past + span_len)
            mask = np.zeros(total_ticks, dtype=bool)
            mask[actual_past : actual_past + span_len] = True

            x_list.append(x_pad)
            t_list.append(w_pad)
            m_list.append(mask)
            y_list.append(row["labels"])
            row["recording"] = name
            rows.append(row)

    return (
        torch.from_numpy(np.stack(x_list)),  # (N, 320, 42)
        torch.from_numpy(np.stack(t_list)),  # (N, 80, 768)
        torch.from_numpy(np.stack(m_list)),  # (N, 80) bool
        torch.tensor(y_list, dtype=torch.float32),  # (N, 6)
        rows,
    )


def matched_pair_accuracy(rows: list[dict], targets: np.ndarray, probs: np.ndarray) -> dict:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("speaker") is not None and r.get("text"):
            groups[(r["recording"], r["speaker"], r["text"])].append(i)
    result = {}
    for d, name in enumerate(UNIT_CUES):
        scores = []
        for idxs in groups.values():
            pos = [i for i in idxs if targets[i, d] == 1]
            neg = [i for i in idxs if targets[i, d] == 0]
            for i, j in zip(pos, neg):
                scores.append((int(probs[i, d] > probs[j, d]) + int(probs[i, d] >= probs[j, d])) / 2.0)
        result[name] = {
            "pairs": len(scores),
            "accuracy": round(float(np.mean(scores)), 4) if scores else None,
        }
    return result


@torch.inference_mode()
def evaluate_sbc(model: CausalProsodyStudent, sbc_split, device: str, batch_size: int = 128) -> dict:
    x, _, mask, y, rows = sbc_split
    model.eval()
    preds = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        mb = mask[i : i + batch_size].to(device)
        h = model.encode_ticks(xb)
        logits = model.unit_head.logits_from_spans(h, mb)
        preds.append(logits.sigmoid().cpu().numpy())
    probs = np.concatenate(preds, axis=0)
    targets = y.numpy()
    aps = average_precision_score(targets, probs, average=None)
    return {
        "ap": {k: round(float(v), 4) for k, v in zip(UNIT_CUES, aps, strict=True)},
        "macro_ap": round(float(np.mean(aps)), 4),
        "matched": matched_pair_accuracy(rows, targets, probs),
    }


@torch.inference_mode()
def verify_joint_prefix_causality(model: CausalProsodyStudent, wav_path: Path) -> dict:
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

        prob_diff = float(np.abs(o_full["event_probs"][:prefix_ticks] - o_pad["event_probs"][:prefix_ticks]).max())
        changed_ticks = int((np.abs(o_full["event_probs"][:prefix_ticks] - o_pad["event_probs"][:prefix_ticks]).max(axis=-1) > 1e-5).sum())

        u_full = m.predict_unit_span(o_full["hidden"], 0, prefix_ticks)
        u_pad = m.predict_unit_span(o_pad["hidden"], 0, prefix_ticks)
        unit_diff = max(abs(u_full[k] - u_pad[k]) for k in UNIT_CUES)

        assert feat_diff == 0.0, f"Feature causality failed: {feat_diff}"
        assert prob_diff < 1e-5 and changed_ticks == 0, f"Event causality failed: {prob_diff}"
        assert unit_diff < 1e-5, f"Unit head causality failed: {unit_diff}"

        blocks.append(
            {
                "block": bidx,
                "max_feature_diff": feat_diff,
                "max_event_prob_diff": prob_diff,
                "max_unit_prob_diff": unit_diff,
                "changed_ticks": changed_ticks,
                "cpu_5s_infer_ms": round(infer_ms, 2),
            }
        )
    return {"wav": str(wav_path), "blocks": blocks}


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ami_dir = args.data
    sbc_dir = args.data / "sbc"
    ami_entries = json.loads((ami_dir / "manifest.json").read_text())
    sbc_entries = json.loads((sbc_dir / "manifest.json").read_text())
    ensure_causal_cache(ami_dir, ami_entries)

    quantiles = fit_train_quantiles(ami_dir, ami_entries)
    ami_tr = load_split(ami_dir, ami_entries, "train")
    ami_va = load_split(ami_dir, ami_entries, "validation")
    ami_te = load_split(ami_dir, ami_entries, "test")

    print("Loading SBC causal phrase splits...", flush=True)
    sbc_tr = load_sbc_units(sbc_dir, sbc_entries, "train")
    sbc_va = load_sbc_units(sbc_dir, sbc_entries, "validation")
    sbc_te = load_sbc_units(sbc_dir, sbc_entries, "test")
    print(
        f"AMI windows: tr={len(ami_tr[0])} va={len(ami_va[0])} te={len(ami_te[0])} | "
        f"SBC units: tr={len(sbc_tr[0])} va={len(sbc_va[0])} te={len(sbc_te[0])}",
        flush=True,
    )

    device = args.device
    model = CausalProsodyStudent(with_unit_head=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CausalProsodyStudent(joint_sbc) params={n_params:,} device={device}", flush=True)

    event_pw = torch.tensor([6.0, 3.0], device=device)
    sbc_pos = sbc_tr[3].sum(0).clamp_min(1.0)
    unit_pw = ((len(sbc_tr[3]) - sbc_pos) / sbc_pos).sqrt().to(device)
    with torch.no_grad():
        model.unit_head.proj[-1].bias.copy_(-unit_pw.log())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.05)

    x_ami, y_ami, t_ami, c_ami = ami_tr
    x_sbc, t_sbc, m_sbc, y_sbc, _ = sbc_tr
    n_steps = max(1, min(len(x_ami) // args.batch_size, len(x_sbc) // args.batch_size))

    best_score = -1.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        ami_batches = torch.randperm(len(x_ami)).tensor_split(n_steps)
        sbc_batches = torch.randperm(len(x_sbc)).tensor_split(n_steps)
        tot_loss = 0.0
        for ai, si in zip(ami_batches, sbc_batches, strict=True):
            # 1. AMI frame events + WavLM teacher + contour
            xa = x_ami[ai].to(device)
            ya = y_ami[ai].to(device)
            ta = t_ami[ai].to(device)
            ca = c_ami[ai].to(device)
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

            # 2. SBC phrase 6-cue head + WavLM teacher on phrase ticks
            xs = x_sbc[si].to(device)
            ts = t_sbc[si].to(device)
            ms = m_sbc[si].to(device)
            ys = y_sbc[si].to(device)
            out_s = model(xs)
            unit_logits = model.unit_head.logits_from_spans(out_s["hidden"], ms)
            unit_loss = F.binary_cross_entropy_with_logits(unit_logits, ys, pos_weight=unit_pw)
            t_loss_s = 0.7 * (1.0 - F.cosine_similarity(out_s["teacher"][ms], ts[ms], dim=-1)).mean() + 0.3 * F.smooth_l1_loss(out_s["teacher"][ms], ts[ms])

            loss = evt_loss + 1.1 * unit_loss + 0.5 * (t_loss_a + t_loss_s) + 0.25 * c_loss_a
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()

        va_ami = evaluate_split(model, ami_va, device)
        va_sbc = evaluate_sbc(model, sbc_va, device)
        combined = 0.45 * va_ami["macro_ap"] + 0.55 * va_sbc["macro_ap"]
        history.append({"epoch": epoch, "loss": round(tot_loss / n_steps, 4), "ami_val": va_ami["macro_ap"], "sbc_val": va_sbc["macro_ap"], "sbc_ap": va_sbc["ap"]})
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={tot_loss/n_steps:.4f} "
            f"ami_val={va_ami['macro_ap']:.4f} sbc_val={va_sbc['macro_ap']:.4f} "
            f"(appeal={va_sbc['ap']['appeal']:.3f} len={va_sbc['ap']['lengthening']:.3f} cut={va_sbc['ap']['cutoff']:.3f} inh={va_sbc['ap']['inhale']:.3f})",
            flush=True,
        )
        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    te_ami = evaluate_split(model, ami_te, device)
    te_sbc = evaluate_sbc(model, sbc_te, device)
    causality = verify_joint_prefix_causality(model, Path("out/conversation/in1005-87.04.wav"))
    print("AMI TEST:", json.dumps(te_ami, indent=2), flush=True)
    print("SBC TEST:", json.dumps(te_sbc, indent=2), flush=True)
    print("CAUSALITY:", json.dumps(causality, indent=2), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "student.pt"
    torch.save(
        {
            "variant": "causal_student_v2_joint",
            "with_unit_head": True,
            "in_features": CAUSAL_FEATURES,
            "frame_dim": 96,
            "tick_dim": 128,
            "teacher_dim": WAVLM_DIM,
            "unit_labels": UNIT_CUES,
            "seed": args.seed,
            "quantiles": quantiles.__dict__,
            "weights": best_state,
            "ami_test": te_ami,
            "sbc_test": te_sbc,
            "causality": causality,
        },
        ckpt,
    )
    (args.out / "joint_metrics.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "params": n_params,
                "quantiles": quantiles.__dict__,
                "ami_test": te_ami,
                "sbc_test": te_sbc,
                "causality": causality,
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved joint causal student to {ckpt}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/causal_prosody"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
