from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import speech_direction as steering
from scripts import v6_native_code_map as mapping
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_stream as stream

source = mapping.source
corpus = source.corpus
DESIGN = ps.RESULTS / "direction_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
ROOT = corpus.ROOT / "direction"
INPUTS = DESIGN.with_name("direction_inputs.json")
VALUES = ROOT / "direction.npz"
READERS = tuple(PLAN["evidence"]["readers"])
PRIMARY = PLAN["primary"]


def protocol():
    if (
        source.read(DESIGN) != PLAN
        or PLAN["cohort"] != corpus.PLAN["cohort"]
        or PLAN["backbone"] != corpus.PLAN["frozen"]
        or PLAN["decoding"] != corpus.PLAN["decoding"]
        or tuple(PLAN["labels"]) != steering.LABELS
        or tuple(PLAN["choice"]) != steering.CHOICE
        or PRIMARY != "wf_gated"
        or READERS != tuple(mapping.DECISIONS)
        or PLAN["arms"] != list(READERS) + PLAN["evaluation"]["controls"]
        or PLAN["method"]["gain"] != 1
        or PLAN["execution"]["training"]
    ):
        raise ValueError("Changed native speech steering experiment")
    for filename, sha in PLAN["pins"].items():
        if ps.committed(Path(filename)) != sha:
            raise ValueError("Prior controller or speech evidence changed")
    return PLAN


def anchors(stamp, split):
    row = stamp["inputs"][split]["data"]["small"]
    if row["file"] != f"{split}_small.npz":
        raise ValueError("Expected earlier small speech inputs")
    data = audio.load(corpus.ROOT / "inputs" / row["file"], row["sha"])
    if set(data) != {"small"} or row["shape"] != {"small": list(data["small"].shape)}:
        raise ValueError("Changed original speech layout")
    x = data["small"]
    if (
        x.ndim != 3
        or len(x) != PLAN["cohort"][split]["clips"]
        or x.shape[2] != 324
        or x.dtype != np.float32
    ):
        raise ValueError("Expected the original timed speech vectors")
    return torch.from_numpy(x)


def fit(stamp, checkpoint, panel):
    language = source.source_language(stamp, "train")
    pairs = language["pairs"]
    if (
        not np.array_equal(pairs, np.asarray(panel["pairs"]))
        or corpus.fingerprint(panel) != stamp["inputs"]["train"]["order"]
    ):
        raise ValueError("Different training comparisons")
    labels = torch.tensor([steering.LABELS.index(clip["delivery"]) for clip in panel["clips"]])
    if any(clip["split"] != "train" for clip in panel["clips"]):
        raise ValueError("Speaker cue training is restricted to training recordings")
    center, axes = steering.fit(
        checkpoint.bridge, anchors(stamp, "train"), torch.from_numpy(pairs).long(), labels
    )
    steering.SpeechDirection(checkpoint.bridge, center, axes)
    return {"center": center.numpy(), "axes": axes.numpy()}


def project(logits, indices, codes):
    if (
        indices.ndim != 1
        or indices.dtype != np.int64
        or indices.min() < 0
        or indices.max() >= logits.shape[1]
        or len(set(indices.tolist())) != len(indices)
    ):
        raise ValueError("Unaligned evaluation turns")
    scores = logits[:, indices].copy()
    if not np.array_equal(mapping.classify(scores), codes):
        raise ValueError("Different cold-start listener assignments")
    return torch.from_numpy(scores)


def listeners(stamp, panel):
    proof = mapping.freeze()
    packet = audio.load(mapping.CODES, proof["sha"])
    if (
        corpus.fingerprint(panel) != stamp["inputs"]["test"]["order"]
        or ps.digest(corpus.META) != stamp["folds"]
    ):
        raise ValueError("Held speaker panel changed")
    items = [
        row
        for row in json.loads(corpus.META.read_bytes())
        if row["corpus"] == "cremad" and row["fold"] == -1
    ]
    paths = [row["audio_path"] for row in panel["clips"]]
    result = {}
    all_sources = mapping.roots()
    for key, family, name in mapping.reader_paths():
        receipt, locate, controls = all_sources[family]
        old = source.read(receipt)
        reference = old["trajectory"]["cremad"]
        indices = mapping.match(items, paths, reference)
        entry = old["arrays"][name]["cremad"]
        arrays = audio.load(locate(name, "cremad"), entry["sha"])
        logits = mapping.empty_logits(arrays["logits"], controls, reference["n"])
        value = project(logits, indices, packet[key])
        result[key] = steering.posterior(value).numpy()
        if key == PRIMARY:
            result["hard"] = steering.posterior(value, True).numpy()
    if set(result) != {*READERS, "hard"} or not np.array_equal(
        packet["permuted"], mapping.permutation(packet["rows"])
    ):
        raise ValueError("Incomplete probability bank or altered assignment")
    return result


def inventory(values, build):
    if set(values) != {*READERS, "hard", "axes", "center"}:
        raise ValueError("Unexpected data in acoustic conditioning pack")
    n = PLAN["cohort"]["test"]["clips"]
    for name, x in values.items():
        if name in ("axes", "center"):
            shape = (4, 1024) if name == "axes" else (1024,)
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Unknown steering basis")
        else:
            steering.require_posterior(torch.from_numpy(x), n)
    if build:
        audio.publish(VALUES, values)
    digest = ps.digest(VALUES)
    saved = audio.load(VALUES, digest)
    if set(values) != set(saved) or any(
        saved[k].dtype != x.dtype or not np.array_equal(saved[k], x) for k, x in values.items()
    ):
        raise ValueError("Different acoustic conditioning payload")
    return {
        "file": VALUES.name,
        "sha": digest,
        "shape": {k: list(x.shape) for k, x in values.items()},
    }


def prepare(build=False):
    protocol()
    if build and INPUTS.exists():
        raise ValueError("Acoustic steering inputs already sealed")
    stamp = stream.verified()
    checkpoint = stream.checkpoint("small")
    if checkpoint.digest != PLAN["ancestor_sha"]:
        raise ValueError("Wrong small reply model")
    parts = corpus.panels()
    bank = fit(stamp, checkpoint, parts["train"])
    bank.update(listeners(stamp, parts["test"]))
    anchors(stamp, "test")
    source.unique_prompts(source.source_language(stamp, "test"))
    files = [
        DESIGN,
        mapping.READOUT,
        stream.DESIGN,
        Path("scripts/v6_direction_data.py"),
        Path("scripts/v6_native_code_map.py"),
        Path("src/inkling_duplex/speech_direction.py"),
        Path("src/inkling_duplex/timed_bridge.py"),
        Path("src/inkling_duplex/utterance_bridge.py"),
    ]
    receipt = {
        "source": {str(p): ps.committed(p) for p in files},
        "payload": inventory(bank, build),
        "design": ps.committed(DESIGN),
        "parent": checkpoint.digest,
    }
    if build:
        ps.write_json(INPUTS, receipt)
    elif source.read(INPUTS) != receipt:
        raise ValueError("Changed paired speech steering input receipt")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    torch.set_num_threads(1)
    info = prepare(parser.parse_args().build)
    print(len(info["payload"]["shape"]), info["payload"]["sha"])
