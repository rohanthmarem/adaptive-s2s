import json
from pathlib import Path

import numpy as np

from adaptive_s2s.intonation_codes import IntonationCodec, curves
from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_slots as slots

PLAN = ps.RESULTS / "intonation_plan.json"
SPEC = json.loads(PLAN.read_bytes())
ROOT = ps.ROOT / "intonation"
source = slots.source
CODE = [
    "scripts/v6_intonation.py",
    "scripts/v6_prosem.py",
    "scripts/v6_prosem_slots.py",
    "scripts/v6_prosem_audio.py",
    "src/adaptive_s2s/turn_codes.py",
    "src/adaptive_s2s/intonation_codes.py",
    "src/adaptive_s2s/utterance_tokens.py",
]


def receipt(stage):
    if stage not in SPEC["seals"]:
        raise ValueError("Unknown intonation artifact")
    return ps.RESULTS / ("intonation_" + stage + ".json")


def stamp():
    return {
        "plan": ps.committed(PLAN),
        "base": ps.committed(ps.PLAN),
        "audio": ps.committed(ps.receipt("audio")),
        "dev": ps.committed(ps.receipt("dev")),
        "code": {path: ps.committed(Path(path)) for path in CODE},
    }


def seal(stage, result):
    ps.write_json(receipt(stage), {"stamp": stamp(), "stage": stage, "result": result})


def sealed(stage):
    path = receipt(stage)
    record = ps.checked(path, ps.committed(path))
    if record["stamp"] != stamp() or record["stage"] != stage:
        raise ValueError("Intonation input record changed")
    return record["result"]


def packets(codec, codes):
    return np.frombuffer(b"".join(codec.pack(c) for c in codes), np.uint8).reshape(len(codes), 64)


def capture(codec, rows, values):
    keys, frames = rows["keys"], rows["frames"]
    lengths = np.asarray(rows["lengths"])
    if (
        not len(keys)
        or len(set(keys)) != len(keys)
        or lengths.shape != (len(keys),)
        or lengths.dtype.kind not in "iu"
        or np.any(lengths < 4)
        or np.any(lengths % 4)
        or lengths.sum() != len(frames)
        or values.shape != (len(keys), 8, len(codec.table.mean))
    ):
        raise ValueError("Invalid turn boundaries or pooled features")
    learned = codec.learned.table.encode(values)
    tones = np.stack([curves(x) for x in np.split(frames, np.cumsum(lengths)[:-1])])
    mix = np.concatenate((learned[:, :, :4], tones), axis=-1)
    return {"keys": keys, "pq": packets(codec.learned, learned), "mix": packets(codec, mix)}


def unpack(record, keys, codec):
    if (
        set(record) != {"keys", "pq", "mix"}
        or not np.array_equal(record["keys"], keys)
        or any(
            record[k].shape != (len(keys), 64) or record[k].dtype != np.uint8 for k in ("pq", "mix")
        )
    ):
        raise ValueError("Unexpected packet layout or recording order")
    pq = np.stack([codec.learned.unpack(x.tobytes()) for x in record["pq"]])
    mix = np.stack([codec.unpack(x.tobytes()) for x in record["mix"]])
    if not np.array_equal(mix[:, :, :4], pq[:, :, :4]):
        raise ValueError("The shared acoustic groups do not match")
    return pq, mix


def decode(record, keys, codec, mode):
    if mode not in ("pq", "hidden", "mix", "pitch"):
        raise ValueError("Invalid acoustic ablation")
    pq, mix = unpack(record, keys, codec)
    if mode == "pq":
        return codec.learned.table.decode(pq)
    values = codec.table.decode(mix)
    mid = values.shape[-1] // 2
    if mode == "hidden":
        values[:, :, mid:] = 0
    if mode == "pitch":
        values[:, :, :mid] = 0
    return values


def folder(arm, reader):
    if arm not in SPEC["widths"] or reader not in ps.SPEAKERS:
        raise ValueError("Unknown reader or encoder")
    return ROOT / "input" / arm / reader


def parent(arm, dev):
    name = ps.ROOT / "slots" / arm / "inputs.json"
    if ps.digest(name) != dev["probes"][arm]["inputs"]:
        raise ValueError("The previous embeddings changed")
    return slots.record(arm, dev["audio"])


def load_codec(inputs, arm, reader):
    ref = inputs[arm][reader]
    table = ProductVocabulary(**audio.load(folder(arm, reader) / "vocabulary.npz", ref["table"]))
    codec = IntonationCodec(table)
    if codec.wire.identity.hex() != ref["wire"] or len(codec.table.mean) != SPEC["widths"][arm]:
        raise ValueError("The packet vocabulary changed")
    return codec


def load(inputs, arm, reader, part):
    owner = source(reader, part)
    path = folder(arm, owner) / (part + ".npz")
    return audio.load(path, inputs[arm][owner]["files"][part]), load_codec(inputs, arm, owner)


def design(arm, reader, ref, pq, receipt):
    root = folder(arm, reader)
    keys = np.asarray([r["key"] for r in ps.meta("waves", reader, "train", receipt["files"])])
    training = slots.retrieve(ref, reader, "train", keys)
    if arm == "small":
        table = ProductVocabulary(
            **audio.load(ps.ROOT / "slots/pq" / (reader + ".npz"), pq["vocabularies"][reader])
        )
    else:
        table = slots.vocabulary(training)
    if table.mean.shape != (SPEC["widths"][arm],):
        raise ValueError("Invalid encoder width")
    codec = IntonationCodec(table)
    info = {
        "table": audio.publish(root / "vocabulary.npz", table.state()),
        "wire": codec.wire.identity.hex(),
        "files": {},
    }
    for part in ps.SPLITS:
        speaker = source(reader, part)
        raw = audio.restore(speaker, part, receipt)
        order = raw["keys"]
        x = slots.retrieve(ref, speaker, part, order)
        record = capture(codec, raw, x)
        original, entry = unpack(record, order, codec)
        if arm == "small":
            stored = audio.load(
                ps.split_file("slots/pq/ids", speaker, part), pq["artifacts"][speaker][part]["ids"]
            )
            if not np.array_equal(stored["keys"], order) or not np.array_equal(
                stored["codes"], original
            ):
                raise ValueError("The original acoustic IDs did not reproduce")
        if not np.isfinite(codec.table.decode(entry)).all():
            raise ValueError("Invalid delivery values")
        info["files"][part] = audio.publish(root / (part + ".npz"), record)
    return info


def prepare():
    receipt = ps.read("audio")
    dev = ps.read("dev")
    if (
        dev["audio"] != ps.committed(ps.receipt("audio"))
        or SPEC["protocol"]["test_per_reader"] != ps.DATA["splits"]["test"]
    ):
        raise ValueError("Changed split or acoustic archive")
    pq = parent("pq", dev)
    all_inputs = {}
    for arm in SPEC["widths"]:
        ref = parent(arm, dev)
        all_inputs[arm] = {}
        for reader in ps.SPEAKERS:
            saved = design(arm, reader, ref, pq, receipt)
            all_inputs[arm][reader] = saved
            print(arm, reader, saved["wire"][:12], flush=True)
    seal("inputs", all_inputs)


if __name__ == "__main__":
    prepare()
