from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import speech_centroids as c
from scripts import v6_direction_data as prior

ps = prior.ps
corpus = prior.corpus
DESIGN = ps.RESULTS / "speech_centroids_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
INPUTS = DESIGN.with_name("speech_centroids_inputs.json")
ROOT = corpus.ROOT / "centroids"
TABLE = ROOT / "centroids.npy"


def protocol():
    if (
        prior.source.read(DESIGN) != PLAN
        or PLAN["study"] != "speech_centroids"
        or len(PLAN["pins"]) != 24
        or PLAN["inference"]["bins"] != c.BINS
        or PLAN["inference"]["seconds_per_slot"] != c.SECONDS
        or tuple(PLAN["labels"]) != c.LABELS
        or PLAN["cohort"] != corpus.PLAN["cohort"]
        or PLAN["decoding"] != corpus.PLAN["decoding"]
        or PLAN["backbone"] != corpus.PLAN["frozen"]
        or PLAN["execution"]["training"] is not False
        or any(ps.committed(Path(path)) != sha for path, sha in PLAN["pins"].items())
    ):
        raise ValueError("Changed centroid design or training source")
    return PLAN


def classes(panel, order, count, speakers):
    rows = panel["clips"]
    if (
        corpus.fingerprint(panel) != order
        or len(rows) != count
        or len({r["audio_path"] for r in rows}) != count
        or any(
            r["split"] != "train" or not r["speaker"] or r["delivery"] not in c.LABELS for r in rows
        )
    ):
        raise ValueError("Expected the original unique training recordings")
    mapping = {actor: i for i, actor in enumerate(sorted({r["speaker"] for r in rows}))}
    if len(mapping) != speakers:
        raise ValueError("Different set of training speakers")
    return torch.tensor([c.LABELS.index(r["delivery"]) for r in rows]), torch.tensor(
        [mapping[r["speaker"]] for r in rows]
    )


def archive(path, table, build):
    c.check(table)
    buf = BytesIO()
    np.save(buf, table.numpy(), allow_pickle=False)
    if build:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(buf.getvalue())
    if path.is_symlink() or path.read_bytes() != buf.getvalue():
        raise ValueError("Centroid values or archive differ")
    return {"file": path.name, "sha": ps.digest(path), "shape": list(table.shape)}


def prepare(build=False):
    protocol()
    if build and INPUTS.exists():
        raise FileExistsError("Centroids already sealed")
    stamp = prior.stream.verified()
    panel = corpus.panels()["train"]
    cfg = PLAN["cohort"]["train"]
    targets, actors = classes(
        panel, stamp["inputs"]["train"]["order"], cfg["clips"], cfg["speakers"]
    )
    table = c.fit(prior.anchors(stamp, "train"), targets, actors)
    sources = [
        DESIGN,
        Path("scripts/v6_speech_centroids_data.py"),
        Path("src/inkling_duplex/speech_centroids.py"),
    ]
    trace = {str(p): ps.committed(p) for p in sources}
    records = {
        "source": trace,
        "clips": torch.bincount(targets).tolist(),
        "speakers": [len(actors[targets == i].unique()) for i in range(c.TONES)],
        "table": archive(TABLE, table, build),
        "source_rows": stamp["inputs"]["train"]["order"],
        "source_arrays": stamp["inputs"]["train"]["data"]["small"]["sha"],
    }
    if build:
        ps.write_json(INPUTS, records)
    elif prior.source.read(INPUTS) != records:
        raise ValueError("Centroid preparation did not replay")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    torch.set_num_threads(1)
    result = prepare(parser.parse_args().build)
    print(result["table"], result["clips"], result["speakers"])
