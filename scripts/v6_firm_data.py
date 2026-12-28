from pathlib import Path

import numpy as np

from scripts import v6_firm_features as sources
from scripts import v6_firm_source as public
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as data
from scripts import v6_reply_report as report
from scripts.v6_firm_rank import DESIGN, SPEC
from scripts.v6_reply import SYSTEM, bridge_path

ROOT = sources.ROOT / "reply"
TRAINING = ROOT / "training.npz"
INPUTS = DESIGN.with_name("firm_adapt_inputs.json")
SEALED = DESIGN.with_name("firm_adapters.json")
BASE = {"small": "paired", "wide": "wide"}


def panel(rows, part):
    train, dev, over = sources.layout(rows)
    if part == "training":
        selected = np.concatenate((np.sort(train.flatten()), over))
        groups = train
    elif part == "val":
        selected = np.sort(dev.flatten())
        groups = dev
    elif part == "override":
        selected = over
        groups = []
    else:
        raise ValueError("Unknown part of the public panel")
    lookup = {int(n): i for i, n in enumerate(selected)}
    clips = []
    choices = {}
    for n in selected:
        r = rows[int(n)]
        if (
            r["ordinal"] != n
            or (r["split"] == "val") != (part == "val")
            or r["override"] != (n in over)
        ):
            raise ValueError("Unexpected public row or split")
        approaches = r["references"]
        options = sorted(approaches.values())
        if choices.setdefault(r["script_id"], options) != options:
            raise ValueError("Multiple sets of responses to the same words")
        clips.append(
            {
                "script_id": r["script_id"],
                "delivery": r["delivery"],
                "history": [{"role": "assistant", "content": r["prior"]}],
                "system_prompt": SYSTEM,
                "script_text": r["text"],
                "target_reply": approaches["plain" if r["override"] else r["delivery"]],
            }
        )
    pairs = [(lookup[int(a)], lookup[int(b)]) for a, b in groups]
    for a, b in pairs:
        left, right = clips[a], clips[b]
        if (
            left["delivery"] != "tentative"
            or right["delivery"] != "firm"
            or any(left[k] != right[k] for k in ("script_id", "history", "script_text"))
            or left["target_reply"] == right["target_reply"]
        ):
            raise ValueError("Invalid contrast on the public panel")
    return {"clips": clips, "pairs": pairs, "choices": choices}, selected


def originals():
    stamp, runs = report.verified_locks()
    paths = {}
    for key, arm in BASE.items():
        group = next(k for k, v in corpus.PLAN["studies"].items() if arm in v)
        paths[key + ".pt"] = bridge_path(group, arm, runs[group])
    return stamp, paths


def fields(parts, waves, stamp, held):
    import torch

    from scripts.v6_detroit_cache import restore

    if len(parts["clips"]) != len(waves):
        raise ValueError("Incorrect prompt count")
    render, encode, stops = data.tokenizer()
    if (
        stamp["tokenizer"] != data.qd.vocabulary_pins()
        or stops != stamp["stops"]
        or stamp["dependencies"] != data.dependencies()
    ):
        raise ValueError("Reply tokenizer or build changed")
    frames = sources.basis(waves)
    counts = (frames["length"] + 3) // 4
    arrays = data.language(parts, counts, render, encode, stops[0], held)
    for a, b in parts["pairs"]:
        if not np.array_equal(arrays["text"][a], arrays["text"][b]):
            raise ValueError("Within-pair words differ")
    if not held:
        del arrays["text"]
    with torch.inference_mode():
        for key in BASE:
            model, sha = restore(key)
            if sha != stamp["encoders"][key]:
                raise ValueError("Acoustic encoder differs from CREMA training")
            states = data.frames.encode(model, frames, data.ENCODERS[key])
            arrays[key] = data.pack(states, frames)
            del model, states
    return arrays


def metadata(stamp, paths):
    deps = [
        Path("scripts/v6_" + n + ".py")
        for n in (
            "firm_data",
            "firm_adapt",
            "local_reply",
            "reply",
            "reply_report",
            "detroit_cache",
        )
    ]
    return {
        "plan": ps.committed(DESIGN),
        "heads": ps.committed(sources.HEADS),
        "public": ps.committed(public.DESIGN.with_name("firm_render.json")),
        "data": ps.digest(TRAINING),
        "tokenizer": stamp["tokenizer"],
        "stops": stamp["stops"],
        "encoders": {k: stamp["encoders"][k] for k in BASE},
        "crema": {k: ps.digest(path) for k, path in paths.items()},
        "code": {p.name: ps.committed(p) for p in deps},
        "rows": 2 * SPEC["design"]["train"] + SPEC["design"]["override"],
    }


def training():
    import torch

    from scripts import v6_firm_adapt as trainer

    torch.set_num_threads(1)
    sources.verified_heads()
    stamp, paths = originals()
    parts, selected = panel(public.examples(), "training")
    waves = sources.signals()
    arrays = fields(parts, [waves[k] for k in selected], stamp, False)
    cfg = trainer.settings(SPEC, corpus.PLAN) | {"stops": stamp["stops"]}
    trainer.validate(trainer.tensors(arrays), cfg)
    ROOT.mkdir(exist_ok=True, parents=True)
    data.audio.publish(TRAINING, arrays)
    info = metadata(stamp, paths)
    ps.write_json(INPUTS, info)
    print(info["rows"], TRAINING.stat().st_size, {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    training()
