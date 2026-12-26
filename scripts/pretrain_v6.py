import json
import math
import time
from dataclasses import asdict

import numpy as np
import torch
import train_v6
from torch import nn
from torch.nn import functional as F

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


@torch.no_grad()
def prototypes(x, k, seed, rounds=15):
    stream = torch.Generator(device=x.device).manual_seed(seed)
    if k < 2 or k > min(len(x), 1024):
        raise ValueError("Invalid number of speech clusters")
    indices = torch.randperm(len(x), generator=stream, device=x.device)[:65536]
    sample = F.normalize(x[indices].float(), dim=-1)
    centers = sample[:k].clone()
    for _ in range(rounds):
        groups = (sample @ centers.T).argmax(-1)
        sums = torch.zeros_like(centers).index_add_(0, groups, sample)
        centers = torch.where(sums.norm(dim=-1, keepdim=True) > 0.001, F.normalize(sums, dim=-1), centers)
    counts = torch.bincount((sample @ centers.T).argmax(-1), minlength=k)
    p = counts[counts > 0].float() / len(sample)
    stats = {"active_codes": len(p), "effective_codes": float((-(p * p.log()).sum()).exp().item())}
    return centers, stats


@torch.no_grad()
def encode_units(x, centers):
    return (x.float() @ centers.float().T).argmax(-1)


def centered_gram(features):
    x = features.float()
    basis = F.normalize(x - x.mean(-2, keepdim=True), dim=-1, eps=1e-4)
    return basis @ basis.transpose(-2, -1)


def relational_loss(ticks, pooled, speech, mid, final, lag):
    with torch.autocast(device_type=ticks.device.type, enabled=False):
        length = ticks.size(1) - lag
        target = torch.lerp(centered_gram(speech[:, :length]), centered_gram(mid[:, :length]), 0.5)
        temporal = F.mse_loss(centered_gram(ticks[:, lag:]), target)
        utterances = F.mse_loss(centered_gram(pooled), centered_gram(final))
        return torch.stack((temporal, utterances))


def mask_input(frames, center, fraction, width=3):
    if fraction == 0:
        return frames
    if not 0 < fraction < 1 or width < 1 or frames.size(1) % 4:
        raise ValueError("Mask whole ticks with a probability below one")
    b, n = len(frames), frames.size(1) // 4
    starts = torch.rand(b, 1, n + width - 1, device=frames.device) < 1 - (1 - fraction) ** (1 / width)
    mask = F.max_pool1d(starts.float(), width, stride=1).bool().view(b, n, 1, 1)
    return torch.where(mask, center, frames.unflatten(1, (n, 4))).flatten(1, 2)


class PretrainingHeads(nn.Module):
    def __init__(self, width, codes=0):
        super().__init__()
        self.speech = nn.Linear(width, 96)
        self.middle = nn.Linear(width, 96)
        self.utterance = nn.Linear(2 * width, 768)
        self.units = nn.Linear(width, 2 * codes) if codes else None

    def loss(self, ticks, pooled, speech, mid, final, lag, codebooks=()):
        features = ticks[:, lag:]
        word = self.speech(features).float()
        emotion = self.middle(features).float()
        end = self.utterance(pooled).float()
        n = features.size(1)
        losses = [
            1 - F.cosine_similarity(word, speech[:, :n], dim=2).mean(),
            1 - F.cosine_similarity(emotion, mid[:, :n], dim=2).mean(),
            1 - F.cosine_similarity(end, final, dim=1).mean(),
        ]
        if self.units is not None:
            logits = self.units(features).float().chunk(2, -1)
            with torch.autocast(device_type=ticks.device.type, enabled=False):
                for scores, target, centers in zip(logits, (speech, mid), codebooks, strict=True):
                    units = encode_units(target[:, :n], centers)
                    losses.append(F.cross_entropy(scores.flatten(0, 1), units.flatten()))
        return torch.stack(losses)


def pretrain(args, alignment=None, prepare=None):
    if args.pretrain_only and (args.timeline or args.pool_width or args.frozen_layers or args.history_weight
                               or args.contrast_weight):
        raise ValueError("Supervised history, timeline labels, adapters and freezing require fine-tuning")
    if args.relation_weight < 0 or not 0 <= args.masked_fraction < 1:
        raise ValueError("Invalid pretraining weights")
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
    if prepare is not None:
        if not args.init or alignment is not None or not args.pretrain_only:
            raise ValueError("Preparation requires one unlabeled continuation")
        prepare(encoder, data[0][subset[:4]].float() / 31.75)
        cfg = encoder.cfg
    if args.smoke:
        args.batch = min(args.batch, 2)
        args.pretrain_epochs = 2
    codebooks = []
    clustering = {}
    if args.codes:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            heads.units = nn.Linear(cfg.width, 2 * args.codes).to(device)
        for i, source in enumerate(("speech", "middle"), start=1):
            frames = (data[i][subset].float().flatten(0, -2) - center[i]) / scale[i]
            book, stats = prototypes(frames, args.codes, seed + i)
            codebooks.append(book)
            clustering[source] = stats
            print(source, stats, flush=True)
    params = list(encoder.parameters()) + list(heads.parameters())
    if alignment is not None:
        if not args.init or not args.pretrain_only:
            raise ValueError("Distillation requires an initial self-supervised encoder")
        warm = subset[:alignment.spec["initialization"]["sample_windows"]]
        params.extend(alignment.initialize(encoder, data[0][warm].float() / 31.75))
    opt = torch.optim.AdamW(params, lr=args.pretrain_lr, weight_decay=0.04, betas=(0.9, 0.98), fused=cuda)
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    steps = math.ceil(n / args.batch) * args.pretrain_epochs
    count = 0
    log = {"unique_hours": n * 5.12 / 3600, "seed": seed, "index_sha": train_v6.digest(index),
           "lag_ticks": args.lag, "config": asdict(cfg), "batch": args.batch, "lr": args.pretrain_lr,
           "windows": n, "loss": [], "codebooks": clustering, "unit_weight": args.unit_weight if args.codes else 0,
           "relation_weight": args.relation_weight, "masked_fraction": args.masked_fraction,
           "codes_per_stream": args.codes, "base_initialization": train_v6.digest(args.init) if args.init else None}
    if alignment is not None:
        log["alignment"] = alignment.metadata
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
                batch = mask_input(train_v6.distort(x, mask, 0.55), encoder.center, args.masked_fraction)
                if alignment is None:
                    h, _ = encoder.encode(batch)
                else:
                    h, extra, path_losses = alignment(encoder, batch, x)
                pooled = encoder.pool(h, mask)
                component = heads.loss(h, pooled, *y, args.lag, codebooks)
                loss = component[:3].sum() + args.unit_weight * component[3:].sum()
                if alignment is not None:
                    loss = loss + extra
                    component = torch.cat((component, path_losses))
                if args.relation_weight:
                    relations = relational_loss(h, pooled, *y, args.lag)
                    loss = loss + args.relation_weight * relations.sum()
                    component = torch.cat((component, relations))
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
            if codebooks:
                bundle = {
                    "books": [b.cpu() for b in codebooks],
                    "units": {k: v.detach().cpu() for k, v in heads.units.state_dict().items()},
                    "means": [c.cpu() for c in center[1:3]],
                    "scales": [s.cpu() for s in scale[1:3]],
                    "lag": args.lag, "epoch": epoch, "encoder_sha": train_v6.digest(out),
                }
                torch.save(bundle, args.out / "units.pt")
    return out


if __name__ == "__main__":
    options = train_v6.parse(pretraining=True)
    init = pretrain(options)
    options.init = init
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if options.pretrain_only:
        train_v6.finish(options)
    else:
        train_v6.main(options)
