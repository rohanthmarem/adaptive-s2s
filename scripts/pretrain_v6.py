import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_v6
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def read_shards(index, device):
    manifest = json.loads(index.read_text())
    arrays = []
    for shard in manifest["shards"]:
        path = index.parent / shard["path"]
        if train_v6.digest(path) != shard["sha256"]:
            raise ValueError(f"SSL shard checksum mismatch {path}")
        with np.load(path) as record:
            arrays.append(tuple(torch.from_numpy(record[k]).to(device) for k in ("x", "speech", "mid", "final")))
    x, speech, mid, final = [torch.cat(items) for items in zip(*arrays, strict=True)]
    if len(x) * 5.12 > sum(manifest["seconds"].values()) + 0.01:
        raise ValueError("Audio duration mismatch")
    return x.flatten(1, 2), speech, mid, final


class PretrainingHeads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.speech = nn.Linear(width, 96)
        self.middle = nn.Linear(width, 96)
        self.utterance = nn.Linear(2 * width, 768)

    def loss(self, ticks, pooled, speech, mid, final, lag):
        features = ticks[:, lag:]
        word = self.speech(features).float()
        emotion = self.middle(features).float()
        end = self.utterance(pooled).float()
        n = features.size(1)
        return torch.stack([
            1 - F.cosine_similarity(word, speech[:, :n], dim=2).mean(),
            1 - F.cosine_similarity(emotion, mid[:, :n], dim=2).mean(),
            1 - F.cosine_similarity(end, final, dim=1).mean(),
        ])


def pretrain(args):
    start = time.perf_counter()
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if not cuda and not args.smoke:
        raise RuntimeError("Use CUDA for pretraining")
    seed = args.seeds[0]
    torch.manual_seed(seed)
    args.out.mkdir(exist_ok=True, parents=True)
    index = args.index
    data = read_shards(index, device)
    cfg = EncoderConfig(width=args.width, layers=args.layers, dropout=args.dropout)
    encoder = StreamingAffect(cfg).to(device)
    heads = PretrainingHeads(cfg.width).to(device)
    n = len(data[0])
    subset = torch.randperm(n, device=device)[: min(4096, n)]
    center, scale = [], []
    for value in data:
        x = value[subset].float().flatten(0, -2)
        center.append(x.mean(0))
        scale.append(x.std(0).clamp_min(1e-4))
    encoder.center.copy_(center[0] / 31.75)
    encoder.scale.copy_((scale[0] / 31.75).clamp_min(0.1))
    if args.init:
        encoder.load_state_dict(torch.load(args.init, map_location=device, weights_only=True)["weights"])
    if args.smoke:
        args.batch = min(args.batch, 2)
        args.pretrain_epochs = 2
    params = list(encoder.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=args.pretrain_lr, weight_decay=0.04, betas=(0.9, 0.98), fused=cuda)
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    steps = math.ceil(n / args.batch) * args.pretrain_epochs
    count = 0
    log = {"unique_hours": n * 5.12 / 3600, "seed": seed, "index_sha": train_v6.digest(index),
           "lag_ticks": args.lag, "config": asdict(cfg), "batch": args.batch, "lr": args.pretrain_lr,
           "windows": n, "loss": []}
    print("SSL", n, round(log["unique_hours"], 3), "hours", cfg, flush=True)
    out = args.out / "pretrained.pt"
    for epoch in range(1, args.pretrain_epochs + 1):
        losses = []
        for idx in torch.randperm(n, device=device).split(args.batch):
            count += 1
            rate = min(1, count / max(steps * 0.08, 1)) * (0.05 + 0.95 * math.cos(count / steps * math.pi / 2) ** 2)
            opt.param_groups[0]["lr"] = args.pretrain_lr * rate
            x = data[0][idx].float() / 31.75
            y = [(arr[idx].float() - c) / s for arr, c, s in zip(data[1:], center[1:], scale[1:], strict=True)]
            mask = torch.ones((len(x), x.size(1) // 4), device=device, dtype=torch.bool)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda, dtype=dtype):
                h, _ = encoder.encode(train_v6.distort(x, mask, 0.55))
                pooled = encoder.pool(h, mask)
                component = heads.loss(h, pooled, *y, args.lag)
                loss = component.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 3.0)
            scaler.step(opt)
            scaler.update()
            losses.append(component.detach())
            if count % 200 == 0:
                print("SSL step", count, steps, round(float(loss.item()), 4), flush=True)
        values = torch.stack(losses).mean(0).cpu().tolist()
        log["loss"].append(values)
        log["elapsed"] = round(time.perf_counter() - start, 2)
        print("SSL epoch", epoch, [round(v, 4) for v in values], log["elapsed"], flush=True)
        (args.out / "pretraining.json").write_text(json.dumps(log, indent=2, allow_nan=False))
        if epoch % 4 == 0 or epoch == args.pretrain_epochs:
            torch.save({"weights": {k: v.detach().cpu().half() for k, v in encoder.state_dict().items()},
                        "config": asdict(cfg), "seed": seed, "epoch": epoch, "pretraining": log}, out)
    return out


if __name__ == "__main__":
    options = train_v6.parse(pretraining=True)
    init = pretrain(options)
    options.init = init
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train_v6.main(options)
