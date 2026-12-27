import argparse
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import digest
from v6_data import aligned
from v6_event_probe import Panel
from v6_local_events import WORK
from v6_local_events import aligned as align_panel
from v6_tone_balance import PROTOCOL as BALANCE
from v6_tone_codes import DELAY, actor_states, train_heads
from v6_tone_codes import PROTOCOL as CODES
from v6_tone_decode import PROTOCOL as DECODE
from v6_tone_decode import (
    SPEC,
    code_features,
    conversation,
    fit,
    label_targets,
    posterior,
)

from adaptive_s2s.affect_runtime import AffectRuntime

SHARE = 0.125


def train_indices(rows):
    train = np.flatnonzero([r["split"] == "train" for r in rows])
    if not len(train) or {rows[i]["speaker"] for i in train} & {r["speaker"] for r in rows if r["split"] != "train"}:
        raise ValueError("Training empty or speakers overlap with held speech")
    return train


def coefficients(x, labels, weights, teacher, ami, natural):
    mixture = SPEC["training"]["distilled"]
    a, n = mixture["posteriors"], mixture["conversations"]
    distilled = fit(np.vstack([x, ami]), np.vstack([teacher, natural]),
                    np.r_[weights * a, np.full(len(natural), n / len(natural))])
    supervised = fit(x, labels, weights)
    return torch.lerp(torch.from_numpy(distilled), torch.from_numpy(supervised), SHARE)


@torch.inference_mode()
def pack(path, out):
    torch.set_num_threads(1)
    rows, frames = aligned()[:2]
    ix = train_indices(rows)
    rows = [rows[i] for i in ix]
    states, counts = actor_states(rows, frames, ix, path)
    del frames
    panel = Panel("train")
    runtime = AffectRuntime.load(path)
    ami = align_panel(panel.encode(path, WORK, 48)[0], DELAY)
    ((_, head),) = train_heads(rows, states, counts, np.arange(len(rows)), ami, None, False)
    x = code_features(states, counts, head, 1)
    teacher = posterior(runtime, states, counts)
    labels, weights = label_targets(rows)
    del ami, states
    natural, x_nat = conversation(path, runtime, panel, [("base", 1, head)])
    decoder = coefficients(x, labels, weights, teacher, x_nat["base"], natural)
    bound = dict(head, encoder_sha=digest(path), protocol=digest(CODES), lag=DELAY, ami_train=panel.sha,
                 decoder_protocol=digest(DECODE), blend_protocol=digest(BALANCE), supervised_share=SHARE,
                 objective="balance", window=1, decoder=decoder)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    torch.save(bound, tmp)
    tmp.replace(out)
    print(json.dumps({"sha": digest(out), "encoder": digest(path), "actor_train": len(rows),
                      "ami_windows": len(panel.x), "codes": len(decoder), "share": SHARE}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    pack(args.model, args.out)
