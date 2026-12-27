import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from adaptive_s2s.turn_codes import TurnCodec, TurnStream
from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_slots as slots

PLAN = ps.RESULTS / "turn_codes_plan.json"
SPEC = json.loads(PLAN.read_bytes())
VOCAB = ps.ROOT / "slots/pq"
RESULT = ps.RESULTS / "turn_codes_dev.json"


def reader(source, receipt, folder=VOCAB):
    if source not in SPEC["roles"]:
        raise ValueError("Unknown source vocabulary")
    path = folder / (source + ".npz")
    vocab = ProductVocabulary(**audio.load(path, receipt["vocabularies"][source]))
    return TurnCodec(vocab)


def load_encoder():
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    config = SPEC["encoder"]
    path = ps.RESULTS / (config["package"] + ".json")
    hashes = ps.checked(path, ps.committed(path))["inputs"]["live"]
    folder = Path(config["int8"])
    if any(ps.digest(folder / k) != v for k, v in hashes.items()):
        raise ValueError("The int8 graph or its readout changed")
    torch.set_num_threads(1)
    return AffectRuntime.load(folder), hashes


def compare(source, reference, actual, table):
    if (
        source.ndim != 3
        or not len(source)
        or source.shape[1:] != (8, len(table.mean))
        or reference.shape != (len(source), 8, 8)
        or actual.shape != reference.shape
        or not np.isfinite(source).all()
    ):
        raise ValueError("Expected one complete packet per recording")
    approx = table.decode(actual).astype("d").reshape(len(source), -1)
    truth = source.astype("d").reshape(len(source), -1)
    original = table.decode(reference).astype("d").reshape(len(source), -1)
    norm = np.linalg.norm(truth, axis=1)
    same = reference == actual
    return {
        "index_agreement": float(same.mean()),
        "packet_agreement": float(same.all(axis=(1, 2)).mean()),
        "cosine": float(
            np.mean(
                (truth * approx).sum(1) / np.maximum(np.linalg.norm(approx, axis=1) * norm, 1e-12)
            )
        ),
        "reconstruction_error": float(
            np.linalg.norm(truth - approx) / max(np.linalg.norm(truth), 1e-12)
        ),
        "float_reconstruction_error": float(
            np.linalg.norm(truth - original) / max(np.linalg.norm(truth), 1e-12)
        ),
    }


def chunks(i):
    widths = SPEC["replay"]["chunks"]
    return widths[::-1] if i % 2 else widths


def measure(stream, audio16, width):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    for i in range(0, len(audio16), width):
        stream.push(audio16[i : i + width])
    endpoint = time.perf_counter_ns()
    record = stream.finish()
    end = time.perf_counter_ns()
    return record, [
        (end - start) / 1e6,
        (end - endpoint) / 1e6,
        (time.process_time_ns() - cpu) / 1e6,
        len(audio16) / 16_000,
    ]


def unpack(packets, codec):
    return np.stack([codec.unpack(data) for data in packets])


def stability(a, b, codec):
    if not a or len(a) != len(b):
        raise ValueError("Missing paired chunk observation")
    ids = unpack(a, codec) == unpack(b, codec)
    return {
        "trials": len(a),
        "unchanged": sum(x == y for x, y in zip(a, b, strict=True)),
        "matching_ids": int(ids.sum()),
        "total_ids": int(ids.size),
    }


def summary(samples):
    matrix = np.array(samples)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != 4
        or not np.isfinite(matrix).all()
        or np.any(matrix <= 0)
        or np.any(matrix[:, 0] < matrix[:, 1])
    ):
        raise ValueError("Invalid microphone timing")
    return {
        name: {
            "sum": float(values.sum()),
            "p50": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
        }
        for name, values in zip(SPEC["replay"]["timings"], matrix.T, strict=True)
    }


def reference_codes(receipt, inputs, speaker, keys, codec):
    metadata = ps.checked(VOCAB / "inputs.json", receipt["slots"]["pq"])
    if (
        metadata["vocabularies"] != receipt["vocabularies"]
        or metadata["small"]["encoder"] != ps.digest(Path(SPEC["encoder"]["float"]))
        or metadata["audio"] != ps.digest(ps.receipt("audio"))
        or len(keys) != inputs["inputs"][speaker]["dev"]["rows"]
    ):
        raise ValueError("Inconsistent reference inputs")
    files = metadata["artifacts"][speaker]["dev"]
    baseline = audio.load(ps.split_file("slots/pq/ids", speaker, "dev"), files["ids"])
    continuous = slots.retrieve(metadata["small"], speaker, "dev", keys)
    ids = baseline["codes"]
    if (
        not np.array_equal(baseline["keys"], keys)
        or len(ids) != len(continuous)
        or not np.array_equal(codec.table.encode(continuous), ids)
    ):
        raise ValueError("The development code stream changed")
    for record in ids:
        if not np.array_equal(record, codec.unpack(codec.pack(record))):
            raise ValueError("Wire format changed a reference id")
    return continuous, ids


def evaluate(runtime, archive, stamp, inputs, speaker):
    waves = ps.meta("waves", speaker, "dev", inputs["files"])
    codec = reader(speaker, stamp)
    keys = [w["key"] for w in waves]
    source, ids = reference_codes(stamp, inputs, speaker, keys, codec)
    stream = TurnStream(runtime, codec)
    first, second = chunks(0)
    rows = {first: [], second: []}
    times = {first: [], second: []}
    for i, wave in enumerate(waves):
        pcm, n, _ = audio.decode(archive.read(wave["file"]))
        for size in chunks(i):
            packet, timing = measure(stream, pcm[:n], size)
            rows[size].append(packet)
            times[size].append(timing)
        if (i + 1) % 100 == 0:
            print(speaker, i + 1, len(waves), flush=True)
    return {
        "identity": codec.identity.hex(),
        "replay": stability(rows[first], rows[second], codec),
        "chunks": {
            str(size): {
                "payload_sha": hashlib.sha256(b"".join(packets)).hexdigest(),
                "drift": compare(source, ids, unpack(packets, codec), codec.table),
                "timing": summary(times[size]),
            }
            for size, packets in rows.items()
        },
    }


def audit():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    pins = {
        name: ps.committed(Path(name))
        for name in (
            "scripts/v6_turn_codes.py",
            "src/adaptive_s2s/turn_codes.py",
            "src/adaptive_s2s/affect_runtime.py",
            "src/adaptive_s2s/affect_onnx.py",
            "src/adaptive_s2s/utterance_tokens.py",
            "src/adaptive_s2s/causal_prosody.py",
            "scripts/v6_prosem_audio.py",
        )
    }
    stamp = ps.read("qwen_inputs")
    inputs = ps.read("audio")
    if ps.verify_zip() != inputs["archive"] or stamp["audio"] != ps.committed(ps.receipt("audio")):
        raise ValueError("Unverified waveforms")
    runtime, graph = load_encoder()
    result = {
        "inputs": ps.committed(ps.receipt("qwen_inputs")),
        "plan": ps.committed(PLAN),
        "source": pins,
        "runtime": graph,
    }
    with ZipFile(ps.ARCHIVE) as archive:
        result["development"] = {
            speaker: evaluate(runtime, archive, stamp, inputs, speaker) for speaker in ps.SPEAKERS
        }
    ps.write_json(RESULT, result)
    for speaker, data in result["development"].items():
        print(speaker, data["replay"], data["chunks"]["512"]["drift"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="step", required=True)
    commands.add_parser("audit")
    writer = commands.add_parser("encode", help="Encode one mono turn after its endpoint")
    writer.add_argument("audio", type=Path)
    writer.add_argument("--out", type=Path, required=True)
    writer.add_argument(
        "--source",
        choices=ps.SPEAKERS,
        required=True,
        help="Use the vocabulary of the bridge training split",
    )
    options = parser.parse_args()
    if options.step == "audit":
        audit()
        return
    codec = reader(options.source, ps.read("qwen_inputs"))
    runtime, _ = load_encoder()
    wave, n, _ = audio.decode(options.audio.read_bytes())
    data, stats = measure(TurnStream(runtime, codec), wave[:n], 512)
    codec.unpack(data)
    with options.out.open("xb") as file:
        file.write(data)
    print(
        json.dumps(
            {
                "bytes": len(data),
                "vocabulary": codec.identity.hex(),
                **dict(zip(SPEC["replay"]["timings"], stats, strict=True)),
            }
        )
    )


if __name__ == "__main__":
    main()
