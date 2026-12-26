import argparse
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import V5, digest
from v6_data import aligned
from v6_lexical import SPEC as LEXICAL, WordPanel, classify, features, paired
from v6_token_affect import compare, extract
from v6_tone_codes import DELAY, actor_states, encode, histogram, panel_data

PROTOCOL = Path("experiments/encoder_v6/tone_window_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def trailing(x, width):
    if x.ndim != 3 or not isinstance(width, int) or width < 1:
        raise ValueError("Expected batched time series and positive window")
    if width == 1:
        return x
    total = torch.cumsum(x, 1, dtype=torch.float32)
    if x.size(1) > width:
        total[:, width:] -= total[:, :-width].clone()
    count = torch.arange(1, x.size(1) + 1, device=x.device).clamp_max(width)
    return total / count[None, :, None]


def smoothed_ids(x, width, head):
    return torch.cat([encode(trailing(block, width), head) for block in x.split(64)])


def choose(report):
    if report["split"] != "validation" or report["protocol"] != digest(PROTOCOL):
        raise ValueError("Use the declared development panel")
    result = {}
    eligible = []
    for label in SPEC["variants"]:
        for width in SPEC["windows"]:
            key = f"{label}_{width}_tone"
            passes = True
            scores = {}
            for metric, limit in (("recognition", 2), ("assignment", 1)):
                losses = []
                for corpus in ("cremad", "ravdess"):
                    models = report[corpus][metric]["models"]
                    base = models[SPEC["reference"] + "_tone"]["accuracy"]
                    losses.append(100 * (base - models[key]["accuracy"]))
                scores[metric + "_loss_pp"] = max(losses)
                passes &= max(losses) <= limit
            worst = max(panel[key]["macro"] for panel in report["lexical"].values())
            result[key] = dict(scores, eligible=passes, worst_recall=worst)
            if passes:
                eligible.append((worst, width, key))
    return {"best": min(eligible)[2], "candidates": result}


def heads(path, model, train_sha):
    reference = PROTOCOL.with_name("erasure117.json")
    records = json.loads(reference.read_text())
    if (records["removal"] != digest(PROTOCOL.with_name(SPEC["protocol"]))
            or model.stem != SPEC["model"] or DELAY != SPEC["delay"]):
        raise ValueError("Different lexical projection or timing")
    for variant in SPEC["variants"]:
        key = model.stem.rsplit("_", 1)[0] + "_" + variant
        head_path = path / (key + ".pt")
        if digest(head_path) != records["encoders"][key]["head"]:
            raise ValueError("Tone vocabulary has changed")
        head = torch.load(head_path, weights_only=True, map_location="cpu")
        if (head["encoder_sha"] != digest(model) or head["ami_train"] != train_sha
                or head["lag"] != DELAY or head["removal"] != records["removal"]):
            raise ValueError("Different encoder, teams or alignment")
        for width in SPEC["windows"]:
            yield f"{variant}_{width}_tone", width, head


def lexical(panels, candidates, model):
    data = {}
    train, held = panels[0]
    x, z = panel_data(train, V5), panel_data(held, V5)
    for first, last in panels:
        data[str(len(data))] = {
            "v5": classify(first, last, features(x, first.spans), features(z, last.spans)),
            "duration": classify(first, last, first.length, last.length),
        }
    x, z = panel_data(train, model), panel_data(held, model)
    for key, width, head in candidates:
        a = smoothed_ids(x, width, head)[..., None]
        b = smoothed_ids(z, width, head)[..., None]
        size = len(head["values"])
        for table, (first, last) in zip(data.values(), panels, strict=True):
            table[key] = classify(first, last, features(a, first.spans, size), features(b, last.spans, size))
        print(key, [round(panel[key]["macro"], 4) for panel in data.values()], flush=True)
    for table, (_, last) in zip(data.values(), panels, strict=True):
        paired(table, last.y, last.teams)
    return data


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    panels = []
    for offset in (0, LEXICAL["vocabulary_size"]):
        a = WordPanel("train", skip=offset)
        b = WordPanel("validation", a.vocab)
        if set(a.teams) & set(b.teams):
            raise ValueError("Evaluation meeting overlap")
        panels.append((a, b))
    if set(panels[0][0].vocab) & set(panels[1][0].vocab):
        raise ValueError("Training words overlap")
    candidates = list(heads(args.vocabulary, args.model, a.panel.sha))
    report = {"protocol": digest(PROTOCOL), "split": "validation", "encoder": digest(args.model),
              "train": a.panel.sha, "held": b.panel.sha,
              "lexical": lexical(panels, candidates, args.model)}
    del panels, a, b
    rows, frames, _ = aligned()
    indices = np.flatnonzero([r["split"] in ("train", "validation") for r in rows])
    selected = [rows[i] for i in indices]
    systems = {"v5": extract(V5, rows, frames, indices)["hidden"]}
    hidden, counts = actor_states(selected, frames, indices, args.model)
    for key, width, head in candidates:
        ids = smoothed_ids(hidden[:, DELAY:], width, head)
        systems[key] = histogram(ids, counts - DELAY, len(head["values"]), 0).numpy()
    del hidden
    for corpus in ("cremad", "ravdess"):
        report[corpus] = compare(selected, systems, corpus, "validation")
    report["selection"] = choose(report)
    print(report["selection"]["best"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--vocabulary", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
