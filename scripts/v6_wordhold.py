import argparse
import json
from pathlib import Path

import torch
from e2v_features import V5, digest
from v6_lexical import SPEC as LEXICAL, WordPanel, classify, paired
from v6_tone_codes import DELAY, encode, panel_data, words

PROTOCOL = Path("experiments/encoder_v6/wordhold_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    excluded = json.loads(PROTOCOL.with_name("lexical117.json").read_text())
    train = WordPanel("train", skip=LEXICAL["vocabulary_size"])
    held = WordPanel("validation", train.vocab)
    if (set(train.teams) & set(held.teams) or set(train.vocab) & excluded["training_counts"].keys()
            or train.panel.sha != excluded["train"] or held.panel.sha != excluded["held"]):
        raise ValueError("Word identity or meeting overlap")
    models = {"duration": classify(train, held, train.length, held.length)}
    result = {"protocol": digest(PROTOCOL), "trained": train.counts, "held": held.counts, "models": models,
              "labels_train_sha": train.panel.sha, "held_sha": held.panel.sha, "codes": {}}
    prior = json.loads((args.vocabulary / "validation.json").read_text())
    if prior["removal"] != digest(PROTOCOL.with_name(SPEC["projection"])):
        raise ValueError("Different removal experiment")
    for name, file in [("v5", V5), *args.model]:
        if name in models:
            raise ValueError("Duplicated model")
        path = Path(file)
        x, y = panel_data(train, path), panel_data(held, path)
        models[name], models[name + "_shifted"] = words(train, held, x, y, None)
        if name == "v5":
            continue
        for label in SPEC["conditions"]:
            key = name + "_" + label
            src = args.vocabulary / f"{key}.pt"
            model = torch.load(src, map_location="cpu", weights_only=True)
            if (digest(src) != prior["encoders"][key]["head"] or model["encoder_sha"] != digest(path)
                    or model["ami_train"] != train.panel.sha or model["lag"] != DELAY):
                raise ValueError("Mismatched projection")
            result["codes"][key] = digest(src)
            a, b = encode(x, model), encode(y, model)
            models[key], models[key + "_shifted"] = words(train, held, a[..., None], b[..., None], len(model["values"]))
        del x, y
    paired(models, held.y, held.teams)
    print(len(train.y), len(held.y), sum(c > 0 for c in held.counts.values()))
    print({k: round(v["macro"], 4) for k, v in models.items()})
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--vocabulary", type=Path, required=True)
    cli.add_argument("--model", action="append", nargs=2, required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
