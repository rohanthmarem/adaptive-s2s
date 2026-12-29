from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_s2s.audio_hnet import (
    TICK_SECONDS,
    CausalAudioDechunker,
    CausalAudioHNet,
    UniformTickChunker,
)


def pad_tick_batch(items: list[tuple[Tensor, Tensor, Tensor]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch = len(items)
    max_t = max(x[0].size(0) for x in items)
    width = items[0][0].size(1)
    hidden = torch.zeros((batch, max_t, width), dtype=torch.float32)
    energy = torch.zeros((batch, max_t), dtype=torch.float32)
    snr = torch.ones((batch, max_t), dtype=torch.float32)
    valid = torch.zeros((batch, max_t), dtype=torch.bool)
    for i, (h, e, s) in enumerate(items):
        t = h.size(0)
        hidden[i, :t] = h
        energy[i, :t] = e
        snr[i, :t] = s
        valid[i, :t] = True
    return hidden, valid, energy, snr


def compute_hnet_pretrain_loss(
    hnet: CausalAudioHNet,
    hidden: Tensor,
    valid: Tensor,
    energy: Tensor,
    snr: Tensor,
    *,
    ratio_weight: float = 0.2,
    cosine_weight: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    chunk_out, recon = hnet(hidden, valid_ticks=valid, energy=energy, snr=snr, reconstruct=True)
    assert recon is not None
    mask = valid.unsqueeze(-1).float()
    denom = mask.sum().clamp_min(1.0)
    mse = ((recon - hidden).square() * mask).sum() / (denom * hidden.size(-1))
    cos = (1.0 - F.cosine_similarity(recon, hidden, dim=-1)) * valid.float()
    cos_loss = cos.sum() / denom
    total = mse + float(cosine_weight) * cos_loss + float(ratio_weight) * chunk_out.ratio_loss

    total_ticks = float(valid.sum().item())
    total_chunks = float(chunk_out.valid_chunks.sum().item())
    dur_s = total_ticks * TICK_SECONDS
    metrics = {
        "total_loss": float(total.detach().item()),
        "mse": float(mse.detach().item()),
        "cos_loss": float(cos_loss.detach().item()),
        "ratio_loss": float(chunk_out.ratio_loss.detach().item()),
        "chunks_per_sec": float(total_chunks / dur_s) if dur_s > 0 else 0.0,
        "compression_ratio": float(total_ticks / max(total_chunks, 1.0)),
    }
    return total, metrics


def train_hnet_on_tensors(
    train_items: list[tuple[Tensor, Tensor, Tensor]],
    val_items: list[tuple[Tensor, Tensor, Tensor]],
    *,
    target_ratio: float = 4.0,
    max_chunk_ticks: int = 12,
    steps: int = 200,
    batch_size: int = 8,
    lr: float = 1e-3,
    ratio_weight: float = 0.2,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[CausalAudioHNet, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = int(train_items[0][0].size(1))
    dev = torch.device(device)

    hnet = CausalAudioHNet(width=width, target_ratio=target_ratio, max_chunk_ticks=max_chunk_ticks).to(dev)
    opt = torch.optim.AdamW(hnet.parameters(), lr=lr, weight_decay=0.01)

    uniform = UniformTickChunker(width=width, stride=max(1, round(target_ratio))).to(dev)
    uniform_dechunker = CausalAudioDechunker(width=width).to(dev)
    opt_u = torch.optim.AdamW(uniform_dechunker.parameters(), lr=lr, weight_decay=0.01)

    history: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        idxs = rng.integers(0, len(train_items), size=min(batch_size, len(train_items)))
        h, v, e, s = pad_tick_batch([train_items[int(i)] for i in idxs])
        h, v, e, s = h.to(dev), v.to(dev), e.to(dev), s.to(dev)

        hnet.train()
        opt.zero_grad()
        loss, metrics = compute_hnet_pretrain_loss(hnet, h, v, e, s, ratio_weight=ratio_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(hnet.parameters(), 1.0)
        opt.step()

        uniform_dechunker.train()
        opt_u.zero_grad()
        u_out = uniform(h, valid_ticks=v, energy=e, snr=s)
        u_recon = uniform_dechunker(u_out, h.size(1))
        mask = v.unsqueeze(-1).float()
        denom = mask.sum().clamp_min(1.0)
        u_mse = ((u_recon - h).square() * mask).sum() / (denom * width)
        u_cos = ((1.0 - F.cosine_similarity(u_recon, h, dim=-1)) * v.float()).sum() / denom
        (u_mse + 0.5 * u_cos).backward()
        opt_u.step()

        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            history.append({"step": float(step), **metrics, "sec": round(time.perf_counter() - started, 2)})

    hnet.eval()
    uniform_dechunker.eval()
    with torch.inference_mode():
        vh, vv, ve, vs = pad_tick_batch(val_items)
        vh, vv, ve, vs = vh.to(dev), vv.to(dev), ve.to(dev), vs.to(dev)
        _, val_hnet = compute_hnet_pretrain_loss(hnet, vh, vv, ve, vs, ratio_weight=ratio_weight)
        u_out = uniform(vh, valid_ticks=vv, energy=ve, snr=vs)
        u_recon = uniform_dechunker(u_out, vh.size(1))
        mask = vv.unsqueeze(-1).float()
        denom = mask.sum().clamp_min(1.0)
        u_mse = float((((u_recon - vh).square() * mask).sum() / (denom * width)).item())
        u_cos = float((((1.0 - F.cosine_similarity(u_recon, vh, dim=-1)) * vv.float()).sum() / denom).item())
        u_rate = float(u_out.valid_chunks.sum().item()) / max(float(vv.sum().item()) * TICK_SECONDS, 1e-6)

    summary = {
        "width": width,
        "target_ratio": target_ratio,
        "val_hnet": val_hnet,
        "val_uniform": {"mse": u_mse, "cos_loss": u_cos, "chunks_per_sec": u_rate},
        "history": history,
    }
    return hnet, summary


def load_hnet_items_from_manifest(
    manifest_path: Path,
    tick_cache_path: Path,
) -> tuple[list[tuple[Tensor, Tensor, Tensor]], list[tuple[Tensor, Tensor, Tensor]]]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase6_audio_dataset import load_manifest

    payload = torch.load(tick_cache_path, map_location="cpu", weights_only=True)
    entries = payload["entries"]
    train_items: list[tuple[Tensor, Tensor, Tensor]] = []
    val_items: list[tuple[Tensor, Tensor, Tensor]] = []
    seen_train: set[str] = set()
    seen_val: set[str] = set()
    for row in load_manifest(manifest_path):
        if not (row.needs_audio and row.audio_path and row.audio_path in entries):
            continue
        item = entries[row.audio_path]
        triple = (item["hidden"].float(), item["energy"].float(), item["snr"].float())
        if row.split == "train" and row.audio_path not in seen_train:
            seen_train.add(row.audio_path)
            train_items.append(triple)
        elif row.split == "val" and row.audio_path not in seen_val:
            seen_val.add(row.audio_path)
            val_items.append(triple)
    if not train_items or not val_items:
        raise ValueError("Need non-empty train and val audio items for H-Net pretraining")
    return train_items, val_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--tick-cache", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot-out", type=Path, default=None)
    parser.add_argument("--target-ratio", type=float, default=4.0)
    parser.add_argument("--max-chunk-ticks", type=int, default=12)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ratio-weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.cache is not None:
        payload = torch.load(args.cache, map_location="cpu", weights_only=True)
        train_items = [(x["hidden"].float(), x["energy"].float(), x["snr"].float()) for x in payload["train"]]
        val_items = [(x["hidden"].float(), x["energy"].float(), x["snr"].float()) for x in payload["val"]]
    elif args.manifest is not None and args.tick_cache is not None:
        train_items, val_items = load_hnet_items_from_manifest(args.manifest, args.tick_cache)
    else:
        raise ValueError("Provide either --cache or both --manifest and --tick-cache")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    hnet, summary = train_hnet_on_tensors(
        train_items,
        val_items,
        target_ratio=args.target_ratio,
        max_chunk_ticks=args.max_chunk_ticks,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        ratio_weight=args.ratio_weight,
        seed=args.seed,
        device=device,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "width": hnet.width,
                "target_ratio": args.target_ratio,
                "max_chunk_ticks": args.max_chunk_ticks,
            },
            "state_dict": hnet.state_dict(),
        },
        args.out / "audio_hnet.pt",
    )
    (args.out / "hnet_pretrain_metrics.json").write_text(json.dumps(summary, indent=2))
    if args.plot_out is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from plot_audio_hnet import save_boundary_comparison_html

        h0, e0, s0 = val_items[0]
        dev = torch.device(device)
        uniform = UniformTickChunker(width=hnet.width, stride=max(1, round(args.target_ratio))).to(dev)
        with torch.inference_mode():
            u_out = uniform(
                h0.unsqueeze(0).to(dev), energy=e0.unsqueeze(0).to(dev), snr=s0.unsqueeze(0).to(dev)
            )
            h_out, _ = hnet(
                h0.unsqueeze(0).to(dev),
                energy=e0.unsqueeze(0).to(dev),
                snr=s0.unsqueeze(0).to(dev),
                reconstruct=False,
            )
        save_boundary_comparison_html(
            args.plot_out,
            title="Phase 6B: Uniform 320 ms vs. Causal Audio H-Net",
            transcript="Held-out validation clip",
            energy=e0.tolist(),
            uniform_spans=u_out.chunk_spans[0],
            hnet_spans=h_out.chunk_spans[0],
            hnet_probs=h_out.boundary_probs[0].cpu().tolist(),
        )
    print(json.dumps({"val_hnet": summary["val_hnet"], "val_uniform": summary["val_uniform"]}, indent=2))


if __name__ == "__main__":
    main()
