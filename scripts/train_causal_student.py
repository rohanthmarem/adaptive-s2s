from __future__ import annotations

import argparse
import json
import time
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
    FRAME_S,
    TICK_S,
    WAVLM_DIM,
    CausalAcousticState,
    CausalProsodyStudent,
    ProsodyQuantiles,
    _approx_syllables,
    contour_targets_from_causal,
    extract_causal_frames,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import HOP, RATE, SAMPLES, STEPS


def ensure_causal_cache(data_dir: Path, entries: list[dict]) -> Path:
    cache_dir = data_dir / "causal"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for row in entries:
        name = row["meeting"]
        out_path = cache_dir / f"{name}.npy"
        if out_path.is_file():
            continue
        wav_path = data_dir / "audio" / f"{name}.Mix-Headset.wav"
        t0 = time.perf_counter()
        state = CausalAcousticState()
        chunks = []
        with sf.SoundFile(wav_path) as stream:
            if stream.samplerate != RATE or stream.channels != 1:
                raise ValueError(f"Expected 16kHz mono wav for {name}")
            # Process in streaming chunks (multiple of HOP) — identical to full-file by strict causality
            block_samples = 16000 * 30
            remainder = np.zeros(0, dtype=np.float32)
            for block in stream.blocks(block_samples, dtype="float32"):
                buf = np.concatenate([remainder, block]) if len(remainder) else block
                usable = (len(buf) // HOP) * HOP
                if usable:
                    feats, _, state = extract_causal_frames(buf[:usable], state)
                    chunks.append(feats.astype(np.float16))
                remainder = buf[usable:]
            if len(remainder):
                padded = np.pad(remainder, (0, HOP - len(remainder)))
                feats, _, state = extract_causal_frames(padded, state)
                chunks.append(feats.astype(np.float16))
        arr = np.concatenate(chunks, axis=0)
        # Align exact length to row["ticks"] * STEPS
        target_frames = int(row["ticks"]) * STEPS
        if len(arr) < target_frames:
            arr = np.pad(arr, ((0, target_frames - len(arr)), (0, 0)), mode="edge")
        else:
            arr = arr[:target_frames]
        np.save(out_path, arr)
        print(f"cached causal {name}: {arr.shape} in {time.perf_counter() - t0:.2f}s", flush=True)
    return cache_dir


def load_split(data_dir: Path, entries: list[dict], split: str):
    cache_dir = data_dir / "causal"
    xs, ys, teachers, contours = [], [], [], []
    window_frames = WINDOW * STEPS
    for row in entries:
        if row["split"] != split:
            continue
        name = row["meeting"]
        x20 = np.load(cache_dir / f"{name}.npy").astype(np.float32)  # (ticks*4, 42)
        with np.load(data_dir / f"{name}.npz") as npz:
            y = npz["labels"]  # (ticks, 2)
        teacher = np.load(data_dir / "wavlm" / f"{name}.npy").astype(np.float32)  # (ticks, 768)
        n_ticks = min(len(y), len(teacher), len(x20) // STEPS)
        x20 = x20[: n_ticks * STEPS]
        y = y[:n_ticks]
        teacher = teacher[:n_ticks]
        contour = contour_targets_from_causal(x20)

        pad_ticks = (-n_ticks) % WINDOW
        if pad_ticks:
            x20 = np.pad(x20, ((0, pad_ticks * STEPS), (0, 0)))
            y = np.pad(y, ((0, pad_ticks), (0, 0)), constant_values=-1)
            teacher = np.pad(teacher, ((0, pad_ticks), (0, 0)))
            contour = np.pad(contour, ((0, pad_ticks), (0, 0)))

        xs.append(x20.reshape(-1, window_frames, CAUSAL_FEATURES))
        ys.append(y.reshape(-1, WINDOW, len(EVENT_LABELS)))
        teachers.append(teacher.reshape(-1, WINDOW, WAVLM_DIM))
        contours.append(contour.reshape(-1, WINDOW, CONTOUR_CHANNELS))

    return (
        torch.from_numpy(np.concatenate(xs, axis=0)),
        torch.from_numpy(np.concatenate(ys, axis=0)),
        torch.from_numpy(np.concatenate(teachers, axis=0)),
        torch.from_numpy(np.concatenate(contours, axis=0)),
    )


def fit_train_quantiles(data_dir: Path, entries: list[dict]) -> ProsodyQuantiles:
    """Fit explicit per-factor prosody quantiles strictly on the training split."""
    cache_dir = data_dir / "causal"
    terminal_deltas: list[float] = []
    len_ratios: list[float] = []
    rate_ratios: list[float] = []
    energy_diffs: list[float] = []

    for row in entries:
        if row["split"] != "train":
            continue
        name = row["meeting"]
        x20 = np.load(cache_dir / f"{name}.npy", mmap_mode="r")
        # Channel indices: BANDS+0=rel_db, BANDS+1=pitch_st/9, BANDS+4=voiced
        voiced_mask = x20[:, 32 + 4] > 0
        pitch_st = x20[:, 32 + 1].astype(np.float32) * 9.0
        rel_db = x20[:, 32 + 0].astype(np.float32) * 12.0

        words = []
        for line in (data_dir / f"{name}.jsonl").read_text().splitlines():
            start, end, kind, _, text = json.loads(line)
            if kind == "word" and end > start:
                words.append((text, float(start), float(end)))
        if len(words) < 10:
            continue

        # Group into short utterances separated by >= 0.4s pauses
        utterances = []
        cur = [words[0]]
        for w in words[1:]:
            if w[1] - cur[-1][2] >= 0.4 or len(cur) >= 6:
                utterances.append(cur)
                cur = [w]
            else:
                cur.append(w)
        utterances.append(cur)

        sps_ema = 4.2
        for utt in utterances:
            dur = utt[-1][2] - utt[0][1]
            if dur < 0.25 or dur > 4.0:
                continue
            syl = sum(_approx_syllables(w) for w, _, _ in utt)
            sps = float(np.clip(syl / dur, 1.5, 9.0))
            rate_ratios.append(sps / sps_ema)

            lw, lws, lwe = utt[-1]
            lw_dur = max(0.03, lwe - lws)
            exp_lw = _approx_syllables(lw) / sps_ema
            len_ratios.append(lw_dur / max(exp_lw, 0.08))

            f0_i = max(0, int(round(utt[0][1] / FRAME_S)))
            f1_i = min(len(x20), int(round(utt[-1][2] / FRAME_S)))
            if f1_i - f0_i >= 8:
                vm = voiced_mask[f0_i:f1_i]
                ps = pitch_st[f0_i:f1_i][vm]
                if len(ps) >= 6:
                    k = max(2, min(len(ps) // 2, 5))
                    terminal_deltas.append(float(np.median(ps[-k:]) - np.median(ps[:-k])))
                db_seg = rel_db[f0_i:f1_i]
                energy_diffs.append(float(np.percentile(db_seg, 75)))

            sps_ema = 0.85 * sps_ema + 0.15 * sps

    if not terminal_deltas:
        return ProsodyQuantiles()
    td = np.asarray(terminal_deltas, dtype=np.float32)
    lr = np.asarray(len_ratios, dtype=np.float32)
    rr = np.asarray(rate_ratios, dtype=np.float32)
    ed = np.asarray(energy_diffs, dtype=np.float32)
    return ProsodyQuantiles(
        terminal_rise_st=round(float(np.percentile(td, 78)), 3),
        terminal_fall_st=round(float(np.percentile(td, 22)), 3),
        length_short_ratio=round(float(np.percentile(lr, 20)), 3),
        length_long_ratio=round(float(np.percentile(lr, 80)), 3),
        rate_slower_ratio=round(float(np.percentile(rr, 22)), 3),
        rate_faster_ratio=round(float(np.percentile(rr, 78)), 3),
        energy_quiet_db=round(float(np.percentile(ed, 20)), 3),
        energy_loud_db=round(float(np.percentile(ed, 80)), 3),
        filler_threshold=0.55,
    )


@torch.inference_mode()
def evaluate_split(model: CausalProsodyStudent, split_data, device: str, batch_size: int = 96) -> dict:
    x, y, teacher, contour = split_data
    model.eval()
    probs_all, cos_all, contour_err = [], [], []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size]
        tb = teacher[i : i + batch_size].to(device)
        cb = contour[i : i + batch_size].to(device)
        out = model(xb)
        probs_all.append(out["event_logits"].sigmoid().cpu().numpy())
        valid = (yb >= 0).any(dim=-1).to(device)
        if valid.any():
            cos = F.cosine_similarity(out["teacher"][valid], tb[valid], dim=-1)
            cos_all.append(cos.mean().item())
            contour_err.append((out["contour"][valid] - cb[valid]).abs().mean().item())

    probs = np.concatenate(probs_all, axis=0).reshape(-1, len(EVENT_LABELS))
    labels = y.numpy().reshape(-1, len(EVENT_LABELS))
    aps = {}
    for d, name in enumerate(EVENT_LABELS):
        mask = labels[:, d] >= 0
        aps[name] = float(average_precision_score(labels[mask, d], probs[mask, d]))
    return {
        "ap": aps,
        "macro_ap": float(np.mean(list(aps.values()))),
        "teacher_cosine": float(np.mean(cos_all)) if cos_all else 0.0,
        "contour_mae": float(np.mean(contour_err)) if contour_err else 0.0,
    }


@torch.inference_mode()
def verify_prefix_causality(model: CausalProsodyStudent, wav_path: Path) -> dict:
    """Replicate Astra's prefix-leakage test on in1005-87.04.wav (2.4s prefix vs 5.12s full block)."""
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != RATE:
        raise ValueError(f"Expected {RATE} Hz wav, got {sr}")

    prefix_ticks = 30  # 2.40 s
    block_ticks = 64  # 5.12 s
    prefix_samples = prefix_ticks * SAMPLES
    block_samples = block_ticks * SAMPLES

    model_cpu = model.eval().cpu()
    results = []
    for block_idx in (0, 1):
        offset = block_idx * block_samples
        if offset + block_samples > len(audio):
            break
        full_block = audio[offset : offset + block_samples]
        padded_prefix = np.concatenate([full_block[:prefix_samples], np.zeros(block_samples - prefix_samples, dtype=np.float32)])

        f_full, _, _ = extract_causal_frames(full_block)
        f_pad, _, _ = extract_causal_frames(padded_prefix)
        feat_diff = float(np.abs(f_full[: prefix_ticks * STEPS] - f_pad[: prefix_ticks * STEPS]).max())

        t0 = time.perf_counter()
        p_full = model_cpu.predict_events(f_full)["event_probs"][:prefix_ticks]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        p_pad = model_cpu.predict_events(f_pad)["event_probs"][:prefix_ticks]
        prob_diff = float(np.abs(p_full - p_pad).max())
        changed_ticks = int((np.abs(p_full - p_pad).max(axis=-1) > 1e-5).sum())

        assert feat_diff == 0.0, f"Feature causality violated on block {block_idx}: {feat_diff}"
        assert prob_diff < 1e-5 and changed_ticks == 0, (
            f"Student causality violated on block {block_idx}: max_prob_diff={prob_diff}, changed_ticks={changed_ticks}"
        )
        results.append(
            {
                "block": block_idx,
                "prefix_ticks": prefix_ticks,
                "max_feature_diff": feat_diff,
                "max_prob_diff": prob_diff,
                "changed_ticks": changed_ticks,
                "cpu_5s_infer_ms": round(infer_ms, 2),
            }
        )
    return {"wav": str(wav_path), "blocks": results}


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_dir = args.data
    entries = json.loads((data_dir / "manifest.json").read_text())
    ensure_causal_cache(data_dir, entries)

    quantiles = fit_train_quantiles(data_dir, entries)
    print("train quantiles:", quantiles, flush=True)

    train_data = load_split(data_dir, entries, "train")
    val_data = load_split(data_dir, entries, "validation")
    test_data = load_split(data_dir, entries, "test")
    print(
        f"windows: train={len(train_data[0])} val={len(val_data[0])} test={len(test_data[0])}",
        flush=True,
    )

    device = args.device
    model = CausalProsodyStudent().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CausalProsodyStudent params={n_params:,} device={device}", flush=True)

    pos_weight = torch.tensor([6.0, 3.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.05)

    x_tr, y_tr, t_tr, c_tr = train_data
    best_score = -1.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        total_loss = 0.0
        steps = 0
        for idx in perm.split(args.batch_size):
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            tb = t_tr[idx].to(device)
            cb = c_tr[idx].to(device)

            out = model(xb)
            valid_evt = yb >= 0
            evt_loss = (
                F.binary_cross_entropy_with_logits(
                    out["event_logits"],
                    yb.float().clamp_min(0),
                    pos_weight=pos_weight,
                    reduction="none",
                )
                * valid_evt
            ).sum() / valid_evt.sum().clamp_min(1)

            valid_tick = valid_evt.any(dim=-1)
            pred_t = out["teacher"][valid_tick]
            targ_t = tb[valid_tick]
            cos_loss = (1.0 - F.cosine_similarity(pred_t, targ_t, dim=-1)).mean()
            l1_t_loss = F.smooth_l1_loss(pred_t, targ_t)
            teacher_loss = 0.7 * cos_loss + 0.3 * l1_t_loss

            contour_loss = F.smooth_l1_loss(out["contour"][valid_tick], cb[valid_tick])

            loss = evt_loss + 0.6 * teacher_loss + 0.3 * contour_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        sched.step()

        val_metrics = evaluate_split(model, val_data, device)
        history.append({"epoch": epoch, "train_loss": round(total_loss / max(1, steps), 4), **val_metrics})
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={total_loss/max(1,steps):.4f} "
            f"val_ap={val_metrics['macro_ap']:.4f} (laugh={val_metrics['ap']['laugh']:.4f}, filler={val_metrics['ap']['filler']:.4f}) "
            f"cos={val_metrics['teacher_cosine']:.4f} contour_mae={val_metrics['contour_mae']:.4f}",
            flush=True,
        )
        if val_metrics["macro_ap"] > best_score:
            best_score = val_metrics["macro_ap"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate_split(model, test_data, device)
    print("AMI TEST:", json.dumps(test_metrics, indent=2), flush=True)

    causality = None
    sample_wav = Path("out/conversation/in1005-87.04.wav")
    if sample_wav.is_file():
        causality = verify_prefix_causality(model, sample_wav)
        print("PREFIX CAUSALITY:", json.dumps(causality, indent=2), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "student.pt"
    torch.save(
        {
            "variant": "causal_student_v2",
            "in_features": CAUSAL_FEATURES,
            "frame_dim": 96,
            "tick_dim": 128,
            "teacher_dim": WAVLM_DIM,
            "seed": args.seed,
            "quantiles": quantiles.__dict__,
            "weights": best_state,
            "val_best_macro_ap": best_score,
            "test_metrics": test_metrics,
            "causality": causality,
        },
        ckpt_path,
    )
    (args.out / "metrics.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "params": n_params,
                "quantiles": quantiles.__dict__,
                "val_best_macro_ap": best_score,
                "test_metrics": test_metrics,
                "causality": causality,
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved causal student to {ckpt_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/causal_prosody"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
