import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from adaptive_s2s.turn_codes import TurnStream
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_slots as slots
from scripts import v6_turn_codes as wire

PLAN = ps.RESULTS / "turn_parity_plan.json"
SPEC = json.loads(PLAN.read_bytes())
ROOT = ps.ROOT / "turn_parity"
INFERENCE = SPEC["inference"]
CONDITIONS = tuple(INFERENCE["condition_order"])
SIZE = SPEC["encoding"]["bytes"]


def receipt(stage):
    if stage not in SPEC["locks"]:
        raise ValueError("Unknown packet study stage")
    return ps.RESULTS / f"turn_parity_{stage}.json"


def protocol():
    for tag, sha in SPEC["parents"].items():
        if ps.committed(ps.RESULTS / (tag + ".json")) != sha:
            raise ValueError(f"Changed parent {tag}")
    return ps.committed(PLAN)


def seal(stage, report):
    ps.write_json(receipt(stage), report | {"plan": protocol()})


def read(stage):
    path = receipt(stage)
    data = ps.checked(path, ps.committed(path))
    if data["plan"] != protocol():
        raise ValueError("Incompatible packet study version")
    return data


def direction(target):
    source = slots.source(target, "test")
    if source != ps.other(target):
        raise ValueError("The held voice may not supply a codebook")
    return source


def translated(texts, count):
    if any(not t.strip() for t in texts):
        raise ValueError("Missing transcription")
    groups = sorted(set(texts), key=lambda t: ps.sha("v6-transfer-v1|" + t))
    if not 0 < count <= len(groups):
        raise ValueError("Invalid translation subset")
    chosen = set(groups[:count])
    return np.array([t in chosen for t in texts])


def matrix(packets):
    if not packets or any(type(p) is not bytes or len(p) != SIZE for p in packets):
        raise ValueError("Invalid packet sequence")
    return np.frombuffer(b"".join(packets), np.uint8).reshape(-1, SIZE).copy()


def recover(codec, packets):
    if (
        packets.ndim != 2
        or packets.shape[1] != SIZE
        or packets.dtype != np.uint8
        or not len(packets)
    ):
        raise ValueError("Expected byte matrices")
    return wire.unpack([row.tobytes() for row in packets], codec)


def match(first, second):
    if not first or first != second:
        raise ValueError("Packet changed across input chunk sizes")


def validate(codec, record, keys, reference, mask):
    if (
        set(record) != {"keys", "translate", *CONDITIONS}
        or not np.array_equal(keys, record["keys"])
        or len(set(keys)) != len(keys)
        or not np.array_equal(mask, record["translate"])
        or record["translate"].dtype != np.bool_
        or mask.shape != (len(keys),)
        or any(len(record[k]) != len(keys) for k in CONDITIONS)
    ):
        raise ValueError("Paired recording identity mismatch")
    codes = {k: recover(codec, record[k]) for k in CONDITIONS}
    if not np.array_equal(reference, codes["offline"]):
        raise ValueError("Original packet order changed")
    return codes


def target_data(target):
    inputs = ps.read("audio")
    stamp = ps.read("qwen_inputs")
    waves = ps.meta("waves", target, "test", inputs["files"])
    prompts = ps.meta("scripts", target, "test", inputs["files"])
    keys = np.asarray([r["key"] for r in waves])
    item = stamp["inputs"][target]["test"]
    if (
        len(keys) != SPEC["encoding"]["test_rows_per_reader"]
        or not np.array_equal([r["key"] for r in prompts], keys)
        or any(set(r) != {"text", "key"} for r in prompts)
        or item["key_order"] != ps.sha("".join(keys.tolist()))
        or stamp["audio"] != SPEC["parents"]["prosem_audio"]
    ):
        raise ValueError("Unexpected held waveforms or prompts")
    texts = [r["text"] for r in prompts]
    mask = translated(texts, INFERENCE["translation"]["groups"])
    codec = wire.reader(direction(target), stamp)
    original = audio.load(qd.DEST / item["name"], item["sha"])
    ref = original["pq"]
    if ref.dtype != np.uint8 or ref.shape != (len(keys), 8, 8):
        raise ValueError("Unexpected codes")
    return codec, keys, texts, mask, ref, waves


def program():
    names = [
        "scripts/v6_turn_parity.py",
        "scripts/v6_turn_codes.py",
        "src/adaptive_s2s/turn_codes.py",
        "src/adaptive_s2s/affect_runtime.py",
        "src/adaptive_s2s/utterance_tokens.py",
        "src/adaptive_s2s/causal_prosody.py",
        "scripts/v6_prosem.py",
        "scripts/v6_prosem_slots.py",
        "scripts/v6_prosem_audio.py",
    ]
    return {name: ps.committed(Path(name)) for name in names}


def file(target):
    direction(target)
    return ROOT / (target + ".npz")


def loaded(target):
    stamp = read("inputs")
    codec, keys, texts, mask, ref, _ = target_data(target)
    item = stamp["targets"][target]
    if (
        program() != stamp["dependencies"]
        or item["source"] != direction(target)
        or item["vocabulary"] != codec.identity.hex()
    ):
        raise ValueError("Different packet origin")
    records = audio.load(file(target), item["sha"])
    validate(codec, records, keys, ref, mask)
    return records, texts


def capture(runtime, archive, target):
    codec, keys, texts, mask, ref, waves = target_data(target)
    stamp = ps.read("qwen_inputs")
    metadata = ps.checked(wire.VOCAB / "inputs.json", stamp["slots"]["pq"])
    if (
        metadata["vocabularies"] != stamp["vocabularies"]
        or metadata["small"]["encoder"] != ps.digest(Path(wire.SPEC["encoder"]["float"]))
        or metadata["audio"] != stamp["audio"]
    ):
        raise ValueError("Unrecognized float encoder or vocabulary")
    continuous = slots.retrieve(metadata["small"], target, "test", keys)
    if not np.array_equal(codec.table.encode(continuous), ref):
        raise ValueError("Offline reference uses a different codebook or row order")
    stream = TurnStream(runtime, codec)
    widths = SPEC["encoding"]["alternated_blocks"]
    records = {w: [] for w in widths}
    timings = {w: [] for w in widths}
    for i, row in enumerate(waves):
        waveform, n, _ = audio.decode(archive.read(row["file"]))
        for width in widths[::-1] if i % 2 else widths:
            packet, elapsed = wire.measure(stream, waveform[:n], width)
            records[width].append(packet)
            timings[width].append(elapsed)
        if (i + 1) % 250 == 0:
            print(target, i + 1, flush=True)
    match(*records.values())
    data = {
        "keys": keys,
        "translate": mask,
        "offline": matrix([codec.pack(row) for row in ref]),
        "stream": matrix(records[widths[0]]),
    }
    codes = validate(codec, data, keys, ref, mask)
    same = codes["stream"] == ref
    return {
        "source": direction(target),
        "vocabulary": codec.identity.hex(),
        "rows": len(keys),
        "translation_rows": int(mask.sum()),
        "translation_texts": ps.sha(json.dumps(sorted(set(np.asarray(texts)[mask])))),
        "sha": audio.publish(file(target), data),
        "drift": wire.compare(continuous, ref, codes["stream"], codec.table),
        "packet_matches": int(same.all(axis=(1, 2)).sum()),
        "code_matches": int(same.sum()),
        "codes": same.size,
        "replay": wire.stability(*records.values(), codec),
        "time": {str(k): wire.summary(v) for k, v in timings.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    protocol()
    if receipt("inputs").exists():
        raise FileExistsError(receipt("inputs"))
    pins = program()
    if ps.verify_zip() != ps.read("audio")["archive"]:
        raise ValueError("Unexpected source archive")
    runtime, graph = wire.load_encoder()
    with ZipFile(ps.ARCHIVE) as archive:
        targets = {k: capture(runtime, archive, k) for k in ps.SPEAKERS}
    if len({r["translation_texts"] for r in targets.values()}) != 1:
        raise ValueError("Readers have different translation prompts")
    seal("inputs", {"dependencies": pins, "runtime": graph, "targets": targets})


if __name__ == "__main__":
    main()
