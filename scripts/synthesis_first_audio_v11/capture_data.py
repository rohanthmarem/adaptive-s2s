from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from .capture_io import COUNT, ROOT, key, require, verify


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    text: str
    code: int


def metadata(source):
    import pyarrow.parquet as pq

    columns = source["source_columns"]
    names = [f"data/validation-{i:05d}.parquet" for i in range(2)]
    require([part["path"] for part in source["files"]] == names, "Unexpected shard schedule")
    rows = []
    for part in source["files"]:
        path = ROOT / source["storage"] / part["path"]
        require(part["split"] == "validation" and path.stat().st_size == part["bytes"], "Changed shard")
        verify(path, part["sha256"])
        with pq.ParquetFile(path, pre_buffer=False, buffer_size=65536) as table:
            require(table.metadata.num_rows == part["examples"], "Missing validation records")
            for batch in table.iter_batches(batch_size=32, columns=columns, use_threads=False):
                require(set(batch.schema.names) == set(columns), "Missing validation columns")
                for row in batch.to_pylist():
                    require(
                        row["split"] == "validation" and all(
                            isinstance(value, str) and value and value == value.strip() for value in row.values()
                        ),
                        "Invalid validation metadata",
                    )
                    rows.append(row)
    rows.sort(key=lambda row: (row["utterance_id"], row["audio_sha256"]))
    hashes = [row["audio_sha256"] for row in rows]
    order = hashlib.sha256(b"".join(bytes.fromhex(sha) for sha in hashes)).hexdigest()
    require(len(rows) == len(set(hashes)) == COUNT and order == source["order"], "Changed physical order")
    require(len({r["utterance_id"] for r in rows}) == source["pairs"], "Changed validation count")
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        require(
            all(left[f] == right[f] for f in ("utterance_id", "family_id", "text")),
            "Unpaired wording or family",
        )
    return rows


def language(source):
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from scripts import v6_delivery_data as data

    frozen = data.FROZEN
    require(
        frozen["revision"] == source["decoder"]["model_revision"]
        and frozen["model"] == "Qwen/Qwen3.5-0.8B"
        and data.PLAN["decoding"]["max_new_tokens"] == source["decoder"]["max_new_tokens"]
        and data.PLAN["decoding"]["method"] == "mlx_float16_greedy"
        and data.PLAN["decoding"]["batch"] == 1,
        "Changed production decoder",
    )
    snapshot = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3.5-0.8B" / "snapshots" / frozen["revision"]
    tokenizer = data.reply.qd.TOKENIZER
    for name, expected in source["tokenizer"].items():
        verify(tokenizer / name, expected)
    for name, expected in source["weights"].items():
        verify(snapshot / name, expected)
    verify(snapshot / "config.json", source["tokenizer"]["config.json"])
    vocab = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, token=False)
    stops = [vocab.convert_tokens_to_ids(s) for s in data.PLAN["decoding"]["stopping"]]
    require(
        stops == source["stops"] == source["decoder"]["stops"]
        and set(stops).issubset(vocab.all_special_ids)
        and list(resolve_audio_token_ids(vocab)) == frozen["audio_start_pad_end"]
        and vocab.pad_token_id == frozen["pad"],
        "Changed stopping or audio controls",
    )
    return vocab, snapshot


def predictions(source):
    import numpy as np

    from scripts import v6_delivery_data as data
    from scripts import v6_delivery_pool as pool
    from scripts import v6_delivery_probe as probe
    from scripts import v6_delivery_turn as turn
    from scripts.synthesis_first_audio_v11.guard import read

    arm = source["decoder"]["arm"]
    trained = read(data.receipt("pool_dev"))["runs"]
    require(
        arm == "continued.all.32677.pooled"
        and trained[arm]["sha256"] == source["decoder"]["classifier_sha256"]
        and trained[arm]["features"]["validation"] == source["decoder"]["features_sha256"]
        and trained[arm]["dimension"] == source["features"]["dim"],
        "Unregistered pooled readout",
    )
    classifier = pool.classifier(arm, trained)
    path = pool.path(arm.removesuffix(".pooled"), "validation")
    verify(path, source["decoder"]["features_sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        require(arrays.files == ["hidden"], "Unexpected validation payload")
        hidden = arrays["hidden"]
    require(
        hidden.shape == (COUNT, trained[arm]["dimension"]) and hidden.dtype == np.float32,
        "Wrong validation matrix",
    )
    codes = []
    for i in range(COUNT):
        posterior = probe.probabilities(classifier, hidden[i:i + 1])[0]
        weights = turn.weights_for(None, "hard", lambda _, q=posterior: q)
        codes.append(int(weights.argmax()))
    return codes


def schedule(source, rows, vocab, codes):
    import numpy as np

    from inkling_duplex.spoken_history import pack_dialogue
    from scripts import v6_delivery_data as data

    prompts = data.ROOT / "language/validation.npz"
    verify(prompts, source["decoder"]["prompt_archive_sha256"])
    with np.load(prompts, allow_pickle=False) as inputs:
        reference = inputs["audio"]
    require(
        reference.dtype == np.int32 and reference.shape == (COUNT, source["prompts"]["max_prompt"]),
        "Unexpected prompt archive",
    )
    requests = {}
    turns = []
    common = key({
        "decoder": source["decoder"], "tokenizer": source["tokenizer"], "weights": source["weights"],
        "runtime": source["runtime"], "special_ids": sorted(vocab.all_special_ids),
    })
    for row, code, padded in zip(rows, codes, reference, strict=True):
        packed = pack_dialogue(
            vocab, data.PLAN["system"], (), row["text"], code, "audio", data.TRAINING["max_prompt"],
        )
        ids = packed.ids
        require(
            packed.codes == (code,) and packed.exchanges == 0
            and padded.tolist() == list(ids) + [data.FROZEN["pad"]] * (len(padded) - len(ids)),
            "Packed validation prompt drift",
        )
        uid = key([common, ids, code])
        request = Request(ids, row["text"], code)
        first = requests.setdefault(uid, request)
        require(first.prompt == ids and first.code == code, "Request key collision")
        turns.append((uid, {k: row[k] for k in ("utterance_id", "family_id", "audio_sha256")} | {"code": code}))
    counts = Counter(uid for uid, _ in turns)
    index = {
        "requests": [{"key": uid, "count": counts[uid]} for uid in requests],
        "rows": [uid for uid, _ in turns],
        "order": source["order"],
    }
    return requests, turns, index


def requested_bridge(source):
    import torch

    from inkling_duplex.delivery_tokens import DeliveryTokens

    path = ROOT / source["storage"] / "runs/requested" / source["bridge"]["job"] / "table.pt"
    verify(path, source["decoder"]["table_sha256"])
    return DeliveryTokens.restore(torch.load(path, map_location="cpu", weights_only=True)).requires_grad_(False)


def prepare(source):
    actual = {name: version(name) for name in source["runtime"]}
    require(actual == source["runtime"], "Changed capture runtime")

    import pyarrow as pa
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows = metadata(source)
    vocab, snapshot = language(source)
    codes = predictions(source)
    requests, turns, index = schedule(source, rows, vocab, codes)
    return requests, turns, index, vocab, snapshot, requested_bridge(source)
