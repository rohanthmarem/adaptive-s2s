import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_translate_corpus as cut
from scripts import v6_turn_parity as study
from scripts import v6_turn_reply as call

LIMIT = cut.PLAN["decoding"]["max_new_tokens"]
PAD = qd.CFG["pad"]
WIDTH = study.INFERENCE["batch_max"] // 2
MODES = {"intent": "intent", "translation": "translate"}
VOCAB_SIZE = 248320


def mask_for(task, record):
    if task == "translation":
        return record["translate"]
    if task != "intent":
        raise ValueError("Unknown language control")
    return np.ones(len(record["keys"]), dtype=np.bool_)


def batches(task, record, texts, vocab, prefix):
    groups = defaultdict(list)
    for i in np.flatnonzero(mask_for(task, record)):
        arms = [
            call.prepare(vocab, prefix, record[name][i].tobytes(), texts[i], MODES[task], "audio")
            for name in study.CONDITIONS
        ]
        tokens = arms[0][0]
        if any(
            not torch.equal(t, tokens) or f["zero"] or f["bridge"] is not prefix.bridge
            for t, f in arms
        ):
            raise ValueError("Paired calls must have an identical prompt and bridge")
        groups[tokens.size(1)].append((int(i), tokens, torch.cat([f["slots"] for _, f in arms])))
    for n in sorted(groups):
        group = groups[n]
        for j in range(0, len(group), WIDTH):
            rows, tokens, values = zip(*group[j : j + WIDTH], strict=True)
            yield list(rows), torch.cat(tokens).repeat_interleave(2, dim=0), torch.cat(values)


def publish(path, keys, signature, pred):
    sha = audio.publish(path, {**pred, "keys": keys})
    ps.write_json(path.with_suffix(".json"), {"signature": signature, "sha": sha})


def restore(path, keys, signature):
    marker = json.loads(path.with_suffix(".json").read_bytes())
    if marker["signature"] != signature:
        raise ValueError("Different input packets, language model or batch")
    data = audio.load(path, marker["sha"])
    if not np.array_equal(data.pop("keys"), keys):
        raise ValueError("Inconsistent keys in saved prediction")
    return data


def align(keys, mask, blocks):
    selected = np.flatnonzero(mask)
    if not blocks or not len(selected):
        raise ValueError("Empty packet selection")
    rows = np.concatenate([x for x, _ in blocks])
    order = np.argsort(rows)
    fields = set(blocks[0][1])
    if not np.array_equal(rows[order], selected) or any(
        set(pred) != fields or any(len(a) != len(ids) for a in pred.values())
        for ids, pred in blocks
    ):
        raise ValueError("Wrong packet prediction coverage")
    arrays = {k: np.concatenate([pred[k] for _, pred in blocks])[order] for k in fields}
    return {"keys": keys[selected], **arrays}


def validate(task, pred, offline, stream, stops):
    n = len(offline)
    if not n or stream.shape != offline.shape:
        raise ValueError("Mismatched paired records")
    if task == "intent":
        if set(pred) != {"native", "scores"}:
            raise ValueError("Unexpected classifier fields")
        tokens, scores = pred["native"], pred["scores"]
        if (
            tokens.shape != (n, 2)
            or tokens.dtype.kind not in "iu"
            or np.any(tokens < 0)
            or np.any(tokens >= VOCAB_SIZE)
            or scores.shape != (n, 2, len(ps.LABELS))
            or scores.dtype.kind != "f"
            or not np.isfinite(scores).all()
            or np.any(
                np.isin(tokens, qd.CFG["choices"])
                & (np.asarray(qd.CFG["choices"])[scores.argmax(2)] != tokens)
            )
        ):
            raise ValueError("Invalid native or constrained results")
        decisions = (tokens, scores.argmax(2))
    elif task == "translation":
        if set(pred) != {"generated", "lengths"} or not stops:
            raise ValueError("Unexpected generation fields")
        ids, lengths = pred["generated"], pred["lengths"]
        if (
            ids.shape != (n, 2, LIMIT)
            or lengths.shape != (n, 2)
            or lengths.dtype.kind not in "iu"
            or ids.dtype.kind not in "iu"
            or not np.all((lengths > 0) & (lengths <= LIMIT))
            or ids.min() < 0
            or ids.max() >= VOCAB_SIZE
        ):
            raise ValueError("Invalid greedy output")
        stopped = np.isin(ids, stops)
        columns = np.arange(LIMIT)
        if (
            np.any(stopped & (columns < lengths[..., None] - 1))
            or np.any(
                (lengths < LIMIT)
                & ~np.take_along_axis(stopped, (lengths - 1)[..., None], axis=-1)[..., 0]
            )
            or np.any((columns >= lengths[..., None]) & (ids != PAD))
        ):
            raise ValueError("Invalid stopping boundary")
        decisions = (ids, lengths)
    else:
        raise ValueError("Unknown task")
    same = (offline == stream).all(1)
    if any(not np.array_equal(v[same, 0], v[same, 1]) for v in decisions):
        raise ValueError("Different predictions from identical packets in the same batch")


def provenance(task):
    study.read("inputs")
    parent = (
        ps.receipt("qwen_predictions") if task == "intent" else cut.receipt("bytes_predictions")
    )
    dependencies = [
        "scripts/v6_turn_parity_infer.py",
        "scripts/v6_turn_reply.py",
        "scripts/v6_prosem_qwen_gpu.py",
        "src/inkling_duplex/acoustic_generation.py",
        "src/inkling_duplex/utterance_bridge.py",
        "src/inkling_duplex/turn_language.py",
        "src/inkling_duplex/qwen_audio_runtime.py",
        "src/inkling_duplex/qwen_audio_bridge.py",
    ]
    return {
        "task": task,
        "plan": study.protocol(),
        "inputs": ps.committed(study.receipt("inputs")),
        "parent": ps.committed(parent),
        "weights": call.WEIGHTS,
        "dependencies": {p: ps.committed(Path(p)) for p in dependencies},
        "tokenizer": qd.vocabulary_pins(),
    }


def path_for(task, target):
    return study.ROOT / task / (target + ".npz")


@torch.inference_mode()
def decode(lm, prefix, task, tokens, values, stops):
    n = len(tokens) // 2
    if task == "intent":
        scores, native = call.qa.decide(lm, tokens, qd.CFG, prefix.bridge, values, False, True)
        return {"scores": scores.numpy().reshape(n, 2, -1), "native": native.numpy().reshape(n, 2)}
    generated, lengths = call.greedy_tokens(
        lm, tokens, PAD, stops, LIMIT, bridge=prefix.bridge, slots=values, zero=False
    )
    return {
        "generated": generated.numpy().reshape(n, 2, LIMIT),
        "lengths": lengths.numpy().reshape(n, 2),
    }


def signature(pins, source):
    return ps.sha(json.dumps([pins, source, torch.__version__], sort_keys=True))


def run(task, seconds):
    import transformers
    from transformers import AutoTokenizer

    start = time.monotonic()
    torch.set_num_threads(1)
    pins = provenance(task)
    stops = cut.sealed("inputs")["stops"] if task == "translation" else []
    folder = call.snapshot()
    if json.loads((folder / "config.json").read_bytes())["text_config"]["vocab_size"] != VOCAB_SIZE:
        raise ValueError("Different language head")
    vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    lm = None
    runtime = {
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "precision": "float16",
    }
    targets = {}
    for target in ps.SPEAKERS:
        selected, texts = study.loaded(target)
        keys = selected["keys"]
        mask = mask_for(task, selected)
        source = study.direction(target)
        prefix = call.projector(MODES[task], source)
        binding = signature(pins | runtime, source)
        blocks = []
        for ix, (rows, tokens, values) in enumerate(batches(task, selected, texts, vocab, prefix)):
            path = path_for(task, target).with_suffix("") / f"{ix:04d}.npz"
            if path.with_suffix(".json").is_file():
                data = restore(path, keys[rows], binding)
            else:
                if seconds and time.monotonic() - start >= seconds:
                    print("Paused", target, ix, flush=True)
                    return
                if lm is None:
                    lm = call.language(folder)
                data = decode(lm, prefix, task, tokens, values, stops)
                validate(task, data, selected["offline"][rows], selected["stream"][rows], stops)
                publish(path, keys[rows], binding, data)
            blocks.append((rows, data))
            if ix % 20 == 0:
                print(target, ix, len(rows), round(time.monotonic() - start, 2), flush=True)
        arrays = align(keys, mask, blocks)
        validate(
            task,
            {k: v for k, v in arrays.items() if k != "keys"},
            selected["offline"][mask],
            selected["stream"][mask],
            stops,
        )
        targets[target] = {
            "rows": int(mask.sum()),
            "sha": audio.publish(path_for(task, target), arrays),
            "source": source,
            "batches": len(blocks),
            "order": ps.sha("".join(keys[mask].tolist())),
        }
    study.seal(task + "_predictions", {"pins": pins, "runtime": runtime, "targets": targets})
    print("Sealed", task, round(time.monotonic() - start, 3))


def predictions(task, target):
    stamp = study.read(task + "_predictions")
    if stamp["pins"] != provenance(task):
        raise ValueError("Language prediction protocol changed")
    entry = stamp["targets"][target]
    arrays = audio.load(path_for(task, target), entry["sha"])
    record, _ = study.loaded(target)
    mask = mask_for(task, record)
    keys = arrays.pop("keys")
    if (
        not np.array_equal(record["keys"][mask], keys)
        or entry["source"] != study.direction(target)
        or entry["rows"] != len(keys)
        or entry["order"] != ps.sha("".join(keys.tolist()))
    ):
        raise ValueError("Prediction order changed")
    stops = cut.sealed("inputs")["stops"] if task == "translation" else []
    validate(task, arrays, record["offline"][mask], record["stream"][mask], stops)
    return arrays, mask, (record["offline"][mask] == record["stream"][mask]).all(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=MODES)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("Expected a positive time budget")
    run(args.task, args.seconds)
