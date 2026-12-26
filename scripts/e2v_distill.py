import json

import numpy as np
import torch
import torch.nn.functional as F
from e2v_causal import causal_data, pool
from e2v_features import ROOT, V5, WEIGHTS, datasets, digest, load_features

from adaptive_s2s.causal_prosody import load_causal_student

SEEDS = (17, 29, 43, 71, 101)
ARMS = ("control", "distilled")
EPOCHS = 8
BATCH = 128
TEACHER_WEIGHT = 1.0


def targets(embeddings, train):
    x = embeddings[train]
    return F.normalize((x - x.mean(0)) / x.std(0).clamp_min(1e-5))


def classify(model, stem, mask, classes):
    h = model.tick_blocks[2:](stem).transpose(1, 2)
    logits, _ = model.affect_head.forward_spans(h, mask)
    invalid = torch.arange(8, device=h.device)[None] >= classes[:, None]
    return logits.masked_fill(invalid, -1e4), pool(h, mask)


@torch.no_grad()
def infer(model, data, indices):
    model.eval()
    logits = []
    for batch in indices.split(BATCH):
        scores, _ = classify(model, *(x[batch] for x in data))
        logits.append(scores.cpu())
    return torch.cat(logits)


def fit(data, labels, train, valid, teacher, seed, arm):
    model, _, _ = load_causal_student(V5)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    device = data[0].device
    model.requires_grad_(False).to(device)
    model.tick_blocks[2:].requires_grad_(True)
    model.affect_head.requires_grad_(True)
    model.affect_head.va_out.requires_grad_(False)
    projection = torch.nn.Linear(128, 768).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(projection.parameters())
    opt = torch.optim.AdamW(params, lr=0.00035, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00003)
    label_train = labels[train].to(device)
    classes_val = data[2][valid].cpu()
    best = (-1, -np.inf)
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        sums = torch.zeros(2, device=device)
        for step, local in enumerate(torch.randperm(len(train), generator=rng).split(BATCH)):
            idx = train[local]
            logits, representation = classify(model, *(x[idx] for x in data))
            ce = F.cross_entropy(logits, label_train[local])
            if epoch == 1 and step == 0:
                first_ce = ce.item()
            aux = ce.new_zeros(())
            if arm == "distilled":
                aux = 1 - F.cosine_similarity(projection(representation), teacher[local]).mean()
            loss = ce + TEACHER_WEIGHT * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([ce.detach(), aux.detach()]) * len(local)
        sched.step()
        val = infer(model, data, valid)
        hits = (val.argmax(1) == labels[valid]).float()
        accuracy = [hits[classes_val == c].mean().item() for c in (6, 8)]
        ce_val = F.cross_entropy(val, labels[valid]).item()
        score = (sum(accuracy) / 2, -ce_val)
        ce_train, aux_train = (sums / len(train)).tolist()
        assert np.isfinite([*score, ce_train, aux_train]).all()
        log.append(
            {
                "epoch": epoch,
                "train_ce": ce_train,
                "embedding_loss": aux_train,
                "val_cremad": accuracy[0],
                "val_ravdess": accuracy[1],
                "val_ce": ce_val,
            }
        )
        if score > best:
            best = score
            best_epoch = epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(seed, arm, epoch, round(ce_train, 4), round(aux_train, 4), round(score[0], 4), flush=True)
    ckpt = torch.load(V5, weights_only=True, map_location="cpu")
    changed = [k for k, v in weights.items() if not torch.equal(v, ckpt["weights"][k])]
    assert any(k.startswith("tick_blocks.") for k in changed)
    assert all(k.startswith(("tick_blocks.2.", "tick_blocks.3.", "affect_head.")) for k in changed)
    details = {
        "seed": seed,
        "arm": arm,
        "best_epoch": best_epoch,
        "initial_batch_ce": first_ce,
        "val_accuracy": best[0],
        "epochs": log,
        "init": digest(V5),
        "teacher": WEIGHTS if arm == "distilled" else None,
        "teacher_weight": TEACHER_WEIGHT if arm == "distilled" else 0,
        "changed": changed,
    }
    ckpt.update(weights=weights, version=f"e2v_{arm}", study=details)
    torch.save(ckpt, ROOT / f"{arm}_{seed}.pt")
    return details


def train_all():
    clips, _, _ = datasets()
    keys = [r["path"] for r in clips]
    train, valid = [
        torch.tensor([i for i, r in enumerate(clips) if r["split"] == s]) for s in ("train", "validation")
    ]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    stem, mask = causal_data("affect", keys, True)
    classes = torch.tensor([r["n_classes"] for r in clips])
    data = tuple(x.to(device) for x in (stem, mask, classes))
    labels = torch.tensor([r["label_idx"] for r in clips])
    teacher = targets(torch.from_numpy(load_features("affect", keys)), train).to(device)
    runs = []
    print(device, len(train), len(valid), teacher.shape, flush=True)
    for i, seed in enumerate(SEEDS):
        for arm in ARMS if i % 2 == 0 else reversed(ARMS):
            runs.append(fit(data, labels, train, valid, teacher if arm == "distilled" else None, seed, arm))
        paired = runs[-2:]
        assert abs(paired[0]["initial_batch_ce"] - paired[1]["initial_batch_ce"]) < 1e-5
        (ROOT / "training.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    train_all()
