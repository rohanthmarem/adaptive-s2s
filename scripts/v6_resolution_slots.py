import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from inkling_duplex.timed_bridge import validate_mask
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as reply
from scripts import v6_resolution_seal as seal

DESIGN = ps.RESULTS / "resolution_reply_plan.json"
LOCK = ps.RESULTS / "resolution_reply_inputs.json"
ROOT = corpus.ROOT / "resolution"
FAMILIES = (*seal.job.ARMS, "reversed")
WIDTH = reply.ENCODERS["wide"]


def check_slots(values, original, width):
    if (
        values.ndim != 3
        or values.shape[:2] != original.shape[:2]
        or values.shape[-1] != width + 4
        or values.dtype != np.float32
        or not np.array_equal(values[:, :, -4:], original[:, :, -4:])
    ):
        raise ValueError("Changed intervals, clock, quality or width")
    validate_mask(torch.from_numpy(np.ascontiguousarray(values)))


def identity(info, panel, hashes, lengths):
    if (
        not panel["clips"]
        or len(hashes) != len(panel["clips"])
        or len(set(hashes)) != len(hashes)
        or lengths.shape != (len(hashes),)
        or lengths.dtype.kind not in "iu"
        or (lengths <= 0).any()
        or int(lengths.sum()) != info["total_ticks"]
        or int(((lengths + 3) // 4).sum()) != info["slots"]
        or info["order"] != corpus.fingerprint(panel)
        or info["pcm_order"] != corpus.fingerprint(hashes)
    ):
        raise ValueError("Earlier speech panel changed")


class VerifiedEncoder:
    def __init__(self, model, arm):
        self.model = model
        self.arm = arm
        self.worst = 0.0

    def encode_ticks(self, x):
        if self.model.training or x.ndim != 3 or x.shape[1] % 4:
            raise ValueError("Need an aligned frozen encoder")
        expected = self.model.encode(x, condition=self.arm)[0]
        state = None
        parts = []
        at = 0
        for count in itertools.cycle((1, 2, 3, 5, 11)):
            block = x[:, at : at + 4 * count]
            h, state = self.model.encode(block, state, condition=self.arm)
            parts.append(h)
            at += block.shape[1]
            if at == x.shape[1]:
                break
        actual = torch.cat(parts, 1)
        if (
            actual.shape != expected.shape
            or not torch.isfinite(expected).all()
            or not torch.isfinite(actual).all()
        ):
            raise ValueError("Invalid streamed states")
        self.worst = max(self.worst, (actual - expected).abs().max().item())
        if self.worst > 0.00015:
            raise ValueError("Streamed reply features do not match full turns")
        return expected


def sources():
    return {
        "design": ps.committed(DESIGN),
        "extractor": ps.committed(Path("scripts/v6_resolution_slots.py")),
        "inputs": ps.committed(corpus.receipt("inputs")),
        "base": ps.committed(corpus.DESIGN),
        "weights": ps.committed(seal.job.LOCK),
        "loader": ps.committed(Path("scripts/v6_resolution_seal.py")),
        "detail": ps.committed(Path("src/adaptive_s2s/resolution.py")),
    }


def earlier(stamp, split):
    ref = stamp["inputs"][split]["data"]["wide"]
    return audio.load(corpus.ROOT / "inputs" / ref["file"], ref["sha"])["wide"]


def path(split, arm):
    if split not in corpus.PLAN["cohort"] or arm not in FAMILIES:
        raise ValueError("Unexpected slot panel")
    return ROOT / "inputs" / f"{split}_{arm}.npz"


def metadata(stamp):
    if stamp["dependencies"] != reply.dependencies() or stamp["folds"] != ps.digest(corpus.META):
        raise ValueError("Changed parent reply inputs")
    return sources() | {"forms": list(FAMILIES), "width": WIDTH}


def verify():
    stamp = corpus.read("inputs")
    meta = metadata(stamp)
    record = ps.checked(LOCK, ps.committed(LOCK))
    if set(record["parts"]) != set(corpus.PLAN["cohort"]) or record["metadata"] != meta:
        raise ValueError("Mismatch between reply slots and parent")
    for split, items in record["parts"].items():
        original = earlier(stamp, split)
        if set(items) != set(FAMILIES):
            raise ValueError("Missing ablation")
        for arm, entry in items.items():
            data = audio.load(path(split, arm), entry["sha"])
            if (
                entry["file"] != path(split, arm).name
                or set(data) != {"small"}
                or entry["shape"] != {"small": list(data["small"].shape)}
                or not 0 <= entry["chunk_error"] <= 0.00015
            ):
                raise ValueError("Invalid feature provenance")
            check_slots(data["small"], original, WIDTH)
    return record


@torch.inference_mode()
def prepare():
    stamp = corpus.read("inputs")
    meta = metadata(stamp)
    panels = corpus.panels()
    parts = {s: {} for s in panels}
    bases = {}
    for s, panel in panels.items():
        batch, hashes = reply.basis(panel["clips"])
        identity(stamp["inputs"][s], panel, hashes, batch["length"])
        bases[s] = batch
    for arm in FAMILIES:
        model = seal.load_encoder(arm)
        for s, batch in bases.items():
            wrapper = VerifiedEncoder(model, arm)
            values = reply.pack(reply.frames.encode(wrapper, batch, WIDTH), batch)
            check_slots(values, earlier(stamp, s), WIDTH)
            target = path(s, arm)
            h = audio.publish(target, {"small": values})
            parts[s][arm] = {
                "file": target.name,
                "sha": h,
                "shape": {"small": list(values.shape)},
                "chunk_error": wrapper.worst,
            }
            print(s, arm, values.shape, wrapper.worst, flush=True)
            del wrapper
        del model
    if meta != metadata(stamp):
        raise ValueError("Changed during extraction")
    ps.write_json(LOCK, {"metadata": meta, "parts": parts})


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "verify"])
    if parser.parse_args().mode == "prepare":
        prepare()
    else:
        print(verify()["metadata"])
