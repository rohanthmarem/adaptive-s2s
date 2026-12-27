import argparse
import copy
import hashlib
import json
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from e2v_features import WEIGHTS, audio_frames, digest, load_teacher
from torch import nn
from torch.nn import functional as F
from train_causal_v4 import _load_audio_16k
from v6_data import WORK, aligned
from v6_paper_lineage import proof
from v6_reference import PROTOCOL, clip_folds, score

from adaptive_s2s.affect_runtime import load_model


def require_independent(checkpoint, source):
    if "pretraining" in checkpoint:
        log = checkpoint["pretraining"]
        if {"model", "training", "pruning"} & checkpoint.keys():
            raise ValueError("Supervised and pruned checkpoints require a separate protocol")
        if log.get("base_initialization"):
            if (source.name != "pretrained.json" or checkpoint.get("config") != log.get("config")
                    or checkpoint.get("epoch") != len(log.get("loss", ())) or checkpoint.get("seed") != log.get("seed")):
                raise ValueError("Incorrect continuation checkpoint")
            proof(source.parent, log)
        return "conversation_pretraining"
    if not source.is_file():
        raise ValueError("Missing training provenance")
    record = json.loads(source.read_text())
    if (
        not record["training"].get("exclude_ravdess") or record["training"].get("init")
        or checkpoint["epoch"] != record["best_epoch"] or checkpoint["data_sha"] != record["data_sha"]
        or checkpoint.get("model") != source.stem or checkpoint["config"]["features"] != 42
        or record["n_train"] != 4818 or record["n_development"] != 1148
    ):
        raise ValueError("Independent RAVDESS folds require an encoder that never trained or selected on RAVDESS")
    return "crema_only"


@torch.inference_mode()
def speech_frames(rows, reference, device):
    teacher = load_teacher(device)
    wave = [torch.from_numpy(_load_audio_16k(Path(row["path"]))) for row in rows]
    groups = defaultdict(list)
    sizes = np.array([audio_frames(a) for a in wave])
    for i, size in enumerate(sizes):
        groups[int(size)].append(i)
    x = torch.zeros(len(rows), int(sizes.max()), 768, dtype=torch.float16)
    error = 0.0
    for n, group in sorted(groups.items()):
        for start in range(0, len(group), 12):
            ids = group[start : start + 12]
            length = 400 + (n - 1) * 320
            batch = torch.stack([F.layer_norm(wave[i], wave[i].shape)[:length] for i in ids])
            hidden = teacher.extract_features(batch.to(device))["x"].float().cpu()
            error = max(error, float(np.max(np.abs(reference[ids] - hidden.mean(1).numpy()))))
            x[ids, :n] = hidden.half()
    if not np.isfinite(error) or error > 1e-3:
        raise ValueError(f"Frame means differ from the original emotion2vec extraction by {error}")
    return x, torch.from_numpy(sizes), error


@torch.inference_mode()
def causal_frames(checkpoint, rows, data, device, ids):
    model = load_model(checkpoint).to(device)
    sizes = torch.tensor([r["n_ticks"] for r in rows])
    if len(ids) != len(rows):
        raise ValueError("Missing frame indices for the comparison")
    ticks = int(sizes.max())
    hidden = torch.empty(len(rows), ticks, model.cfg.width, dtype=torch.float16)
    for start in range(0, len(rows), 48):
        sl = slice(start, start + 48)
        frames = torch.from_numpy(data[ids[sl], : ticks * 4]).float()
        hidden[sl] = model.encode(frames.to(device))[0].cpu().half()
    return hidden, sizes, None


class Readout(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Linear(dim, 256)
        self.out = nn.Linear(256, 8)

    def forward(self, x, weights):
        h = self.up(x).relu()
        return self.out(torch.bmm(weights.unsqueeze(1), h).squeeze(1))


def run_fold(features, weights, y, indices, epochs):
    train, valid, test = (torch.as_tensor(i, device=y.device) for i in indices)
    model = Readout(features.shape[-1]).to(y.device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=5e-4, momentum=0.9)
    schedule = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=5e-4, max_lr=1e-3, step_size_up=10)
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = train[torch.randperm(len(train), device=y.device)]
        for batch in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(features[batch].float(), weights[batch]), y[batch])
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.inference_mode():
            logits = model(features[valid].float(), weights[valid])
            correct = int((logits.argmax(1) == y[valid]).sum().item())
            if best is None or correct > best[0]:
                best = correct, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    with torch.inference_mode():
        logits = model(features[test].float(), weights[test])
        if not logits.isfinite().all():
            raise ValueError("Non-finite held-out logits")
        prediction = logits.argmax(1).cpu().numpy()
    result = score(y[test].cpu().numpy(), prediction)
    result.update(validation_WA=best[0] / len(valid), best_epoch=best[1])
    return result, prediction


def build_features(args, rows, ids, frames, reference):
    path = args.encoder
    fingerprint = WEIGHTS if not path else digest(path)
    mode = "emotion2vec_base"
    if path:
        ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        mode = require_independent(ckpt, path.with_suffix(".json"))
    clip_hash = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()
    key = f"{mode}_{fingerprint[:16]}_{clip_hash[:16]}"
    cache = args.out / f"{key}.pt"
    if cache.is_file():
        data = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
        if data["fingerprint"] != fingerprint or data["clip_hash"] != clip_hash:
            raise ValueError("Feature identities have changed")
        return data
    if path:
        x, lengths, err = causal_frames(ckpt, rows, frames, args.device, ids)
    else:
        x, lengths, err = speech_frames(rows, reference[ids], args.device)
    data = {"x": x, "lengths": lengths, "mean_error": err, "fingerprint": fingerprint, "clip_hash": clip_hash, "source": mode}
    temp = cache.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(cache)
    return data


def speaker_folds(speakers, seed):
    unique = np.unique(speakers)
    if len(unique) != 24:
        raise ValueError("Expected the 24 RAVDESS actors")
    groups = np.random.default_rng(seed).permutation(unique).reshape(8, 3)
    for i, held in enumerate(groups):
        test = np.isin(speakers, held)
        dev = np.isin(speakers, groups[(i + 1) % len(groups)])
        yield np.flatnonzero(~(test | dev)), np.flatnonzero(dev), np.flatnonzero(test)


def run(args, *, fold_seed=None, destination=None):
    args.out.mkdir(exist_ok=True, parents=True)
    clips, frames, reference = aligned()
    ids = np.flatnonzero([r["corpus"] == "ravdess" for r in clips])
    rows = [clips[i] for i in ids]
    speakers = np.array([r["speaker"] for r in rows])
    data = build_features(args, rows, ids, frames, reference)
    if args.extract_only:
        return
    del frames, reference, clips
    model_id = data["source"] if not args.encoder else f"{args.encoder.parent.name}_{args.encoder.stem}"
    seed = PROTOCOL["paper_style"]["seed"] if fold_seed is None else fold_seed
    torch.manual_seed(42)
    resume = getattr(args, "resume_folds", False)
    x = data.pop("x")
    if not resume:
        x = x.to(device=args.device, dtype=torch.float32)
    elif args.device != "cpu":
        raise ValueError("Resumption is only available on CPU")
    length = data["lengths"]
    mask = torch.arange(x.shape[1])[None] < length[:, None]
    weights = (mask.float() / length[:, None]).to(args.device)
    y = torch.tensor([r["label_idx"] for r in rows], device=args.device)
    results, predicted = [], np.full(len(rows), -1)
    if resume:
        from v6_resume import execute, study
        identity = study(Path(__file__), data["fingerprint"], x, weights, y, args.epochs, seed)
        mode = "speaker" if args.by_speaker else "clip"
        folder = (destination or args.out) / "partials" / f"{model_id}_{mode}_{seed}_{args.epochs}"
    start = time.perf_counter()
    folds = speaker_folds(speakers, seed) if args.by_speaker else clip_folds(len(y), seed)
    for number, split in enumerate(folds):
        train, _, test = split
        if len(np.unique(np.concatenate(split))) != len(rows) or np.any(predicted[test] >= 0):
            raise ValueError("Invalid clip folds")
        if resume:
            fit = partial(run_fold, x, weights, y, split, args.epochs)
            report, pred = execute(folder / str(number), identity, split, fit)
        else:
            report, pred = run_fold(x, weights, y, split, args.epochs)
        predicted[test] = pred
        report.update(shared_speakers=len(set(speakers[train]) & set(speakers[test])))
        print(model_id, number + 1, round(report["WA"], 4), report["best_epoch"], round(time.perf_counter() - start, 2), flush=True)
        results.append(report)
    if (predicted < 0).any():
        raise ValueError("Missing a held-out clip")
    summary = {k: float(np.mean([r[k] for r in results])) for k in ("WA", "UA", "WF1")}
    result = {k: v for k, v in data.items() if k not in ("x", "lengths")}
    result.update(model_id=model_id, fold_seed=seed, head_seed=42, device=args.device, n=len(y), folds=results,
                  mean=summary, pooled=score(y.cpu().numpy(), predicted), epochs=args.epochs,
                  head="frame_linear256_relu_masked_mean_linear", optimizer="RMSprop_CyclicLR",
                  readout_source="https://github.com/ddlBoJack/emotion2vec/tree/main/iemocap_downstream")
    print(summary, flush=True)
    result["split"] = "speaker" if args.by_speaker else "clip"
    root = destination or args.out
    root.mkdir(exist_ok=True, parents=True)
    out = root / f"{model_id}{'_speaker' if args.by_speaker else ''}_{args.epochs}"
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez(out.with_suffix(".npz"), ids=[r["id"] for r in rows], predicted=predicted, labels=y.cpu().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--out", type=Path, default=WORK / "paper")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--resume-folds", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--by-speaker", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args())
