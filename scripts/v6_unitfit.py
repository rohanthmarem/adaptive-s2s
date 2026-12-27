import argparse
import json
import shutil
from pathlib import Path

import torch
from pretrain_v6 import encode_units
from torch.nn import functional as F
from train_v6 import digest
from v6_selection import sample_windows
from v6_ssl_cache import REVISION, WEIGHTS

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime


def selection(index, samples):
    info = json.loads(index.read_text())
    if info["teacher"] != WEIGHTS or info["wavlm"] != REVISION:
        raise ValueError("Teacher identities differ")
    for batch in sample_windows(index, samples, ("x", "speech", "mid")):
        yield [torch.from_numpy(x).float() for x in batch]


@torch.no_grad()
def hidden_examples(encoder, vocabulary, chunks, *, windows=None):
    lag = vocabulary["lag"]
    if windows is None:
        chunks = list(chunks)
        windows = sum(len(block[0]) for block in chunks)
    x_all = y_all = None
    offset = seen = 0
    for x, *layers in chunks:
        seen += len(x)
        labels = []
        for t, mean, scale, book in zip(
            layers,
            vocabulary["means"],
            vocabulary["scales"],
            vocabulary["books"],
            strict=True,
        ):
            normalized = (t - mean) / scale
            labels.append(encode_units(normalized, book))
        target = torch.stack(labels, dim=-1)
        ticks = target.size(1) - lag
        if ticks <= 0 or lag < 0 or target.shape[:2] != x.shape[:2]:
            raise ValueError("Mismatched teacher inputs or invalid alignment")
        labels = target[:, :ticks].flatten(0, 1)
        if y_all is None:
            y_all = labels.new_empty((windows * ticks, labels.shape[1]))
        if offset + len(labels) > len(y_all):
            raise ValueError("More windows than requested")
        y_all[offset : offset + len(labels)] = labels
        for part in x.split(48):
            h = encoder.encode(part.flatten(1, 2) / 31.75)[0]
            aligned = h[:, lag:].flatten(0, 1)
            if len(aligned) != len(part) * ticks:
                raise ValueError("Inconsistent encoder stride")
            if x_all is None:
                x_all = h.new_empty((len(y_all), h.size(-1)))
            x_all[offset : offset + len(aligned)] = aligned
            offset += len(aligned)
    if x_all is None or offset != len(y_all) or seen != windows:
        raise ValueError("Incomplete training window stream")
    return x_all, y_all


def train_projection(states, truth, classes, epochs):
    if (
        not all(torch.isfinite(part).all() for part in states.split(4096))
        or truth.shape != (len(states), 2)
        or not 0 <= truth.min() <= truth.max() < classes
        or epochs < 1
    ):
        raise ValueError("Invalid token training data")
    mean = states.mean(0)
    scale = states.std(0, unbiased=False).clamp_min(0.05)
    rng = torch.Generator().manual_seed(17)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        mapping = torch.nn.Linear(states.shape[-1], 2 * classes)
    opt = torch.optim.AdamW(mapping.parameters(), lr=0.008, weight_decay=0.1)
    history = []
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.008 * (1 - 0.9 * epoch / epochs)
        total = 0
        for idx in torch.randperm(len(truth), generator=rng).split(1024):
            logits = mapping((states[idx] - mean) / scale)
            loss = F.cross_entropy(logits.reshape(-1, classes), truth[idx].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(truth))
        print("projection", epoch + 1, round(history[-1], 4), flush=True)
    weight = mapping.weight.detach() / scale
    bias = mapping.bias.detach() - weight @ mean
    torch.testing.assert_close(
        mapping((states[:16] - mean) / scale),
        F.linear(states[:16], weight, bias),
        atol=5e-5,
        rtol=5e-5,
    )
    return {"weight": weight, "bias": bias}, history


def run(args):
    encoder = AffectRuntime.load(args.encoder)
    if encoder.stem is not None or encoder.model.cfg.features != 42:
        raise ValueError("Fit on a 42-channel encoder")
    vocab = AcousticUnits.load(args.vocabulary)
    source = args.vocabulary.with_name("units.pt")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    info = torch.load(args.vocabulary, map_location="cpu", weights_only=True)["pretraining"]
    if info.get("base_initialization") or info["codes_per_stream"] != vocab.size:
        raise ValueError("Expected a fixed conversation-only codebook")
    x, y = hidden_examples(encoder.model, payload, selection(args.index, args.windows), windows=args.windows)
    del encoder
    units, history = train_projection(x, y, vocab.size, args.epochs)
    report = {"sha": digest(args.encoder), "book_sha": digest(source), "source": digest(args.index),
              "windows": args.windows, "lag": vocab.lag, "size": vocab.size,
              "training_ticks": len(x), "seed": 17, "train_ce": history}
    args.out.mkdir(exist_ok=True, parents=True)
    output = args.out / "encoder.pt"
    shutil.copyfile(args.encoder, output)
    head = {k: payload[k] for k in ("books", "means", "scales", "lag")}
    torch.save(dict(head, units=units, encoder_sha=report["sha"], fit=report), args.out / "units.pt")
    AcousticUnits.load(output)
    (args.out / "projection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
