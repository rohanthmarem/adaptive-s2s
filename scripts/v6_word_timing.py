import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from e2v_features import V5, digest
from v6_lexical import SPEC as LEXICAL, WordPanel, classify, features, paired
from v6_tone_codes import panel_data
from v6_tone_window import PROTOCOL, heads, smoothed_ids

OFFSETS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)
STUDY = ("base_1_tone", "mean_1_tone", "mean_4_tone", "mean_8_tone", "mean_16_tone")


def interior(panel, ticks, reserve):
    keep = panel.spans[:, 2] + reserve <= ticks
    return SimpleNamespace(spans=panel.spans[keep], y=panel.y[keep], teams=panel.teams[keep], vocab=panel.vocab)


def later(codes, panel, shift, size):
    if shift < 0 or (panel.spans[:, 2] + shift > codes.shape[1]).any():
        raise ValueError("Later observations must remain in the same window")
    return features(codes, panel.spans + np.array([0, shift, shift]), size)


def classify_at(train, held, x, z, size, shift):
    return classify(train, held, later(x, train, shift, size), later(z, held, shift, size))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    a = WordPanel("train")
    b = WordPanel("validation", a.vocab)
    if set(a.teams) & set(b.teams):
        raise ValueError("Training meetings in evaluation panel")
    x, z = panel_data(a, args.model), panel_data(b, args.model)
    width = x.size(1)
    used = {}
    for label, window, model in heads(args.vocabulary, args.model, a.panel.sha):
        if label in STUDY:
            used[label] = (smoothed_ids(x, window, model)[..., None], smoothed_ids(z, window, model)[..., None],
                           len(model["values"]))
    if set(used) != set(STUDY):
        raise ValueError("Missing requested tone windows")
    del x, z
    old, ref = panel_data(a, V5), panel_data(b, V5)
    result = {"encoder": digest(args.model), "protocol": digest(PROTOCOL), "train_sha": a.panel.sha,
              "held_sha": b.panel.sha, "offsets": OFFSETS, "windows": STUDY, "panels": {}}
    for group in ("projection", "other"):
        if group == "other":
            a = WordPanel("train", skip=LEXICAL["vocabulary_size"])
            b = WordPanel("validation", a.vocab)
        train, held = [interior(panel, width, max(OFFSETS)) for panel in (a, b)]
        scores = {"v5": classify_at(train, held, old, ref, None, 0)}
        curves = {}
        for name, (x, z, size) in used.items():
            for shift in OFFSETS:
                scores[f"{name}_{shift}"] = classify_at(train, held, x, z, size, shift)
            curves[name] = [scores[f"{name}_{s}"]["macro"] for s in OFFSETS]
            print(group, name, np.round(curves[name], 3).tolist(), flush=True)
        paired(scores, held.y, held.teams)
        result["panels"][group] = {"train": len(train.y), "held": len(held.y), "curves": curves,
                                   "scores": scores, "n_classes": int(len(np.unique(held.y)))}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--vocabulary", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
