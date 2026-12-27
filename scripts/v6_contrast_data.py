import json
from pathlib import Path

import numpy as np

from scripts import v6_intonation as codec
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_translate_corpus as parent
from scripts import v6_translate_data as data

ROOT = ps.ROOT / "contrast"
DESIGN = ps.RESULTS / "contrast_plan.json"
PLAN = json.loads(DESIGN.read_bytes())


def receipt(stage):
    if stage not in PLAN["locks"]:
        raise ValueError("Unknown contrast experiment")
    return ps.RESULTS / f"contrast_{stage}.json"


def seal(stage, record):
    ps.write_json(receipt(stage), {"plan": ps.committed(DESIGN), "stage": stage, "result": record})


def sealed(stage):
    path = receipt(stage)
    ref = ps.checked(path, ps.committed(path))
    if ref["plan"] != ps.committed(DESIGN) or ref["stage"] != stage:
        raise ValueError("Changed translation protocol")
    return ref["result"]


def dependencies():
    for name, digest in PLAN["parents"].items():
        if ps.committed(ps.RESULTS / (name + ".json")) != digest:
            raise ValueError("A parent experiment changed")
    if (
        any(PLAN[k] != parent.PLAN[k] for k in ("data", "decoding", "frozen"))
        or any(
            PLAN["training"][k] != v for k, v in parent.PLAN["training"].items() if k != "criterion"
        )
        or PLAN["acoustics"]["widths"] != codec.SPEC["widths"]
    ):
        raise ValueError("Inputs or training settings diverge from the prior studies")
    return data.version() | {
        p: ps.committed(Path(p)) for p in [*codec.CODE, "scripts/v6_contrast_data.py"]
    }


def save(name, values):
    return {"name": name, "sha": audio.publish(ROOT / name, values)}


def prepare():
    deps = dependencies()
    base = parent.sealed("inputs")
    qwen = ps.read("qwen_inputs")
    source = codec.sealed("inputs")
    info = ps.read("audio")
    if (
        base["parent_inputs"] != ps.committed(ps.receipt("qwen_inputs"))
        or base["code"] != data.version()
        or base["speakers"] != list(ps.SPEAKERS)
        or qwen["audio"] != ps.committed(ps.receipt("audio"))
    ):
        raise ValueError("Acoustic or translation inputs changed")
    widths = PLAN["acoustics"]["widths"]
    tables = {}
    for speaker in ps.SPEAKERS:
        tables[speaker] = {}
        for name in widths:
            book = codec.load_codec(source, name, speaker)
            tables[speaker][name] = save(f"table_{speaker}_{name}.npz", book.table.state())
            if name == "small":
                tables[speaker]["pq"] = save(f"table_{speaker}_pq.npz", book.learned.table.state())
    packets = {s: {} for s in ps.SPEAKERS}
    for speaker, part in ps.parts():
        rows = ps.meta("scripts", speaker, part, info["files"])
        keys = np.array([r["key"] for r in rows])
        if ps.sha("".join(keys)) != qwen["inputs"][speaker][part]["key_order"]:
            raise ValueError("Unexpected language input order")
        words = base["inputs"]["bytes"][speaker][part]
        pq = np.concatenate(
            [audio.load(parent.ROOT / r["name"], r["sha"])["pq"] for r in words["shards"]]
        )
        packed = {}
        for name in widths:
            values, book = codec.load(source, name, speaker, part)
            raw, packed[name] = codec.unpack(values, keys, book)
            if name == "small" and not np.array_equal(pq, raw):
                raise ValueError("Unmatched acoustic examples")
        if any(not np.array_equal(v[:, :, 4:], packed["small"][:, :, 4:]) for v in packed.values()):
            raise ValueError("Different pitch contours for the same clip")
        packets[speaker][part] = save(f"tokens_{speaker}_{part}.npz", packed)
        print(speaker, part, len(keys), packets[speaker][part]["sha"][:12], flush=True)
    record = {
        "code": deps,
        "language": base["inputs"]["bytes"],
        "acoustic": packets,
        "tables": tables,
        "speakers": base["speakers"],
        "tokenizer": base["tokenizer"],
        "stops": base["stops"],
        "plan": ps.committed(DESIGN),
    }
    ps.write_json(receipt("inputs"), record)


def inputs():
    path = receipt("inputs")
    record = ps.checked(path, ps.committed(path))
    base = parent.sealed("inputs")
    if (
        record["plan"] != ps.committed(DESIGN)
        or record["code"] != dependencies()
        or record["language"] != base["inputs"]["bytes"]
        or any(record[k] != base[k] for k in ("speakers", "tokenizer", "stops"))
    ):
        raise ValueError("Unexpected contrast inputs")
    return record


if __name__ == "__main__":
    prepare()
