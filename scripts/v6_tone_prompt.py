import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


PLAN = Path("experiments/encoder_v6/tone_prompt_plan.json")
TRAIN = Path("out/encoder_v6/tone/train_tone.npz")
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TOKENIZER = Path("out/encoder_v6/qwen/0.8B") / REVISION
ARMS = ("original", "spoken", "task", "one_sentence")
ROWS = ("neutral", "happy", "sad", "angry", "zero")
SYSTEMS = {
    "original": "You are a helpful assistant. Respond directly to the user.",
    "spoken": "You are a helpful assistant. Reply briefly and naturally, as if speaking to the user.",
    "task": (
        "You are a helpful assistant. Complete the user's request directly. "
        "Include only necessary details, then stop."
    ),
    "one_sentence": "You are a helpful assistant. Answer the user in one complete sentence.",
}
QUERIES, WIDTH, CAP = 12, 256, 192
TRAIN_SHAPE = (271, 224)
STOPS = (248046, 248044)
START = 248045
VOCAB = 248320
TRACE_COUNTS = {"issued": 10800, "capped": 55, "empty": 0}


def _array(value, shape, dtype=np.int64):
    if type(value) is not np.ndarray or value.dtype != dtype or value.shape != shape:
        raise ValueError(f"Expected a dense {np.dtype(dtype)} array of shape {shape}")


def _sha(value):
    return hashlib.sha256(value.astype("<i8", copy=False).tobytes(order="C")).hexdigest()


def _parts(tokenizer):
    end, pad = STOPS
    markers = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
    if (
        [tokenizer.convert_tokens_to_ids(t) for t in markers] != [START, end, pad]
        or tokenizer.pad_token_id != pad
        or tokenizer.eos_token_id != end
    ):
        raise ValueError("Unexpected chat markers")

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    user = "\n<|im_start|>user\n"
    assistant = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    middle, tail = encode(user), encode(assistant)
    prefixes = []
    for arm in ARMS:
        system = SYSTEMS[arm]
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": ""}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        first = "<|im_start|>system\n" + system + "<|im_end|>"
        prefix = encode(first)
        if (
            rendered != first + user + assistant
            or encode(rendered) != prefix + middle + tail
            or prefix[:1] != (START,)
            or prefix[-1:] != (end,)
            or prefix.count(end) != 1
            or tail[:1] != (end,)
        ):
            raise ValueError("Chat boundaries or no-thinking prefill changed")
        prefixes.append(prefix)
    if len(set(prefixes)) != len(ARMS):
        raise ValueError("Indistinguishable prompt variants")
    return prefixes, middle, tail


def _layout(ids):
    pad = ids == -1
    stops = (ids == STOPS[0]) | (ids == STOPS[1])
    if (
        ids.min() < -1
        or ids.max() >= VOCAB
        or pad[..., 0].any()
        or not np.array_equal(pad[..., 1:], (pad | stops)[..., :-1])
    ):
        raise ValueError("Each row must end at its first stop or exhaust the cap")
    return (~(pad | stops)).sum(-1), stops.any(-1)


def _reference_sha(targets):
    _array(targets, (QUERIES, 4, CAP))
    sizes, stopped = _layout(targets)
    if (
        not stopped.all()
        or (sizes == 0).any()
        or ((targets >= STOPS[1]) & (targets != STOPS[0])).any()
        or any((targets[:, i] == targets[:, j]).all(-1).any() for i, j in combinations(range(4), 2))
    ):
        raise ValueError("Expected four distinct lexical references ending with im_end")
    return _sha(targets)


def _seal(data, targets):
    if not isinstance(data, dict) or set(data) != {"prompts", "lengths"}:
        raise ValueError("Unexpected prompt exports")
    prompts, lengths = data["prompts"], data["lengths"]
    _array(prompts, (len(ARMS), QUERIES, WIDTH))
    _array(lengths, (len(ARMS), QUERIES))
    if (
        lengths.min() < 1
        or lengths.max() > WIDTH
        or lengths[0].max() > TRAIN_SHAPE[1]
        or prompts.min() < -1
        or prompts.max() >= VOCAB
        or not np.array_equal(prompts == -1, np.arange(WIDTH) >= lengths[..., None])
        or (prompts == STOPS[1]).any()
        or not ((prompts == STOPS[0]).sum(-1) == 2).all()
        or not ((prompts == START).sum(-1) == 3).all()
        or len(np.unique(prompts.reshape(-1, WIDTH), axis=0)) != len(ARMS) * QUERIES
    ):
        raise ValueError("Incomplete, aliased or malformed prompts")
    return {
        "arms": list(ARMS),
        "rows": list(ROWS),
        "reference_order": list(ROWS[:-1]),
        "queries": QUERIES,
        "original_sha256": _sha(prompts[0, :, : TRAIN_SHAPE[1]]),
        "prompts_sha256": _sha(prompts),
        "lengths_sha256": _sha(lengths),
        "references_sha256": None if targets is None else _reference_sha(targets),
        "prompt_tokens": dict(zip(ARMS, lengths.sum(-1).tolist(), strict=True)),
        "max_prompt": int(lengths.max()),
    }


def build(prompts, tokenizer, *, targets=None):
    _array(prompts, TRAIN_SHAPE)
    prefixes, middle, tail = _parts(tokenizer)
    original = prefixes[0]
    packed = np.full((len(ARMS), QUERIES, WIDTH), -1, dtype=np.int64)
    lengths = np.empty(packed.shape[:2], dtype=np.int64)
    for query, row in enumerate(prompts[:QUERIES]):
        n = int((row >= 0).sum())
        active = tuple(row[:n].tolist())
        suffix = active[len(original) :]
        user = suffix[len(middle) : -len(tail)]
        if (
            active[: len(original)] != original
            or not (row[n:] == -1).all()
            or not user
            or min(user) < 0
            or max(user) >= STOPS[1]
            or suffix != middle + user + tail
        ):
            raise ValueError("Original system, user boundary or assistant prefill changed")
        for i, prefix in enumerate(prefixes):
            size = len(prefix) + len(suffix)
            if size > WIDTH:
                raise ValueError("Prompt does not fit without clipping")
            packed[i, query, :size] = prefix + suffix
            lengths[i, query] = size
    if not np.array_equal(packed[0, :, : TRAIN_SHAPE[1]], prompts[:QUERIES]):
        raise ValueError("Original prompt replay failed")
    data = {"prompts": packed, "lengths": lengths}
    return data, _seal(data, targets)


def verify_inputs(data, targets, seal):
    if targets is None or _seal(data, targets) != seal:
        raise ValueError("Prompt, reference or order drift")
    return True


def _registration():
    from scripts.v6_prosem import committed

    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    if (
        committed(PLAN) != hashlib.sha256(raw).hexdigest()
        or any(committed(Path(k)) != v for k, v in plan["pins"].items())
        or plan["systems"] != SYSTEMS
        or plan["arms"] != list(ARMS)
        or plan["decode"]["order"] != list(ROWS)
        or plan["decode"]["stops"] != list(STOPS)
        or plan["decode"]["cap"] != CAP
        or plan["width"] != WIDTH
        or plan["revision"] != REVISION
        or plan["comparison"]["primary"] != ["spoken", "original"]
        or plan["comparison"]["secondary"] != [[name, "original"] for name in ARMS[2:]]
        or plan["promote"] is not False
    ):
        raise ValueError("Changed prompt registration")
    inputs = json.loads(PLAN.with_name("tone_readout_inputs.json").read_bytes())
    trace = json.loads(PLAN.with_name("tone_stop_trace_plan.json").read_bytes())
    receipt = json.loads(PLAN.with_name("tone_stop_trace.json").read_bytes())
    readout = json.loads(PLAN.with_name("tone_readout_plan.json").read_bytes())
    renderer = json.loads(PLAN.with_name("sympatheia_lengths_plan.json").read_bytes())
    training = inputs["files"]["train"]
    if (
        trace["population"] != plan["population"]
        or trace["decode"] != plan["decode"]
        or receipt["job"] != plan["anchor"]["job"]
        or receipt["audit"]["passed"] is not True
        or receipt["model_sha"] != trace["population"]["model_sha256"]
        or receipt["context_sha"] != trace["population"]["context_sha256"]
        or receipt["audit"]["generated_tokens"] != TRACE_COUNTS["issued"]
        or receipt["audit"]["at_cap"] != TRACE_COUNTS["capped"]
        or receipt["audit"]["empty"] != TRACE_COUNTS["empty"]
        or readout["labels"] != list(ROWS[:-1])
        or readout["backbone"]["revision"] != REVISION
        or renderer["system"] != SYSTEMS["original"]
        or renderer["prompt"] != TRAIN_SHAPE[1]
        or trace["population"]["split"] != "train"
        or trace["population"]["n"] != QUERIES
        or trace["population"]["selection"] != "first_n_original_order"
        or training["file"] != TRAIN.name
        or training["sha"] != trace["population"]["train_sha256"]
        or inputs["tokenizer"] != plan["tokenizer"]
        or inputs["stops"] != list(STOPS)
        or inputs["cap"] != CAP
    ):
        raise ValueError("Unexpected source population or decoding protocol")
    return plan


def prepare():
    plan = _registration()
    digest = plan["population"]["train_sha256"]
    with TRAIN.open("rb") as stream:
        if TRAIN.is_symlink() or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Unmatched training archive")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as rows:
            if sorted(rows.files) != ["prompts", "shuffled", "targets"]:
                raise ValueError("Unexpected training members")
            prompts = rows["prompts"]
            targets = rows["targets"]
            _array(targets, (TRAIN_SHAPE[0], 4, CAP))
    for name, expected in plan["tokenizer"].items():
        path = TOKENIZER / name
        with path.open("rb") as stream:
            if path.is_symlink() or hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Unmatched tokenizer")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, local_files_only=True, trust_remote_code=False
    )
    return build(prompts, tokenizer, targets=targets[:QUERIES])


def _metrics(ids):
    sizes, stopped = _layout(ids)
    control = ((ids >= STOPS[1]) & (ids != STOPS[0]) & (ids != STOPS[1])).any(-1)
    success = stopped & (sizes > 0) & ~control
    triples = repeats = 0
    for row, size in zip(ids.reshape(-1, CAP), sizes.ravel(), strict=True):
        content = row[:size].tolist()
        n = max(0, len(content) - 2)
        triples += n
        repeats += n - len(set(zip(content, content[1:], content[2:])))
    return success, {
        "paths": int(sizes.size),
        "issued": int((ids >= 0).sum()),
        "stopped": int(stopped.sum()),
        "im_end": int((ids == STOPS[0]).sum()),
        "endoftext": int((ids == STOPS[1]).sum()),
        "capped": int((~stopped).sum()),
        "empty": int((sizes == 0).sum()),
        "control": int(control.sum()),
        "lexical_stop": int(success.sum()),
        "short_lexical_stop": int((success & (sizes < 8)).sum()),
        "mean_length": float(sizes.mean()),
        "median_length": float(np.median(sizes)),
        "trigrams": triples,
        "repeated_trigrams": repeats,
        "trigram_repetition": repeats / max(1, triples),
    }


def _paired(now, base):
    after, current = now
    before, original = base
    diff = after.sum(-1) - before.sum(-1)
    return {
        "paths": int(after.size),
        "gained": int((after & ~before).sum()),
        "lost": int((before & ~after).sum()),
        "both": int((before & after).sum()),
        "neither": int((~before & ~after).sum()),
        "query_wins": int((diff > 0).sum()),
        "query_losses": int((diff < 0).sum()),
        "query_ties": int((diff == 0).sum()),
        "lexical_stop_rate_delta": int(diff.sum()) / after.size,
        "short_count_delta": current["short_lexical_stop"] - original["short_lexical_stop"],
        "length_delta": current["mean_length"] - original["mean_length"],
        "trigram_repetition_delta": current["trigram_repetition"] - original["trigram_repetition"],
    }


def audit(generated, *, original=None):
    _array(generated, (len(ARMS), QUERIES, len(ROWS), CAP))
    sizes, stopped = _layout(generated[0])
    counts = {
        "issued": int((generated[0] >= 0).sum()),
        "capped": int((~stopped).sum()),
        "empty": int((sizes == 0).sum()),
    }
    parity = None
    if original is not None:
        _array(original, (QUERIES, len(ROWS), CAP))
        _layout(original)
        parity = int((original == generated[0]).all(-1).sum())
    results, comparisons = {}, {}
    groups = {"context": slice(0, 4), "zero": slice(4, 5)}
    reference = {k: _metrics(generated[0, :, s]) for k, s in groups.items()}
    for i, name in enumerate(ARMS):
        sample = generated[i]
        views = {k: _metrics(sample[:, s]) for k, s in groups.items()} if i else reference
        ok = views["context"][0]
        content = np.where(np.isin(sample, STOPS), -1, sample)
        results[name] = {
            **{k: v[1] for k, v in views.items()},
            "lexical_stops_by_code": dict(zip(ROWS[:-1], ok.sum(0).tolist(), strict=True)),
            "all_four": int(ok.all(-1).sum()),
            "identical_context_pairs": sum(
                int((content[:, j] == content[:, k]).all(-1).sum())
                for j, k in combinations(range(4), 2)
            ),
            "identical_to_zero": int((content[:, :4] == content[:, 4:]).all(-1).sum()),
        }
        if i:
            pairs = {k: _paired(views[k], reference[k]) for k in groups}
            comparisons[name] = pairs | {
                "context_minus_zero_delta": (
                    pairs["context"]["lexical_stop_rate_delta"]
                    - pairs["zero"]["lexical_stop_rate_delta"]
                )
            }
    return {
        "scope": "training_only",
        "promote": False,
        "queries": QUERIES,
        "paths": int(generated.size // CAP),
        "trace_counts": counts,
        "trace_counts_match": counts == TRACE_COUNTS,
        "trace_identical_paths": parity,
        "arms": results,
        "primary": "spoken",
        "vs_original": comparisons,
    }


def compare(data, targets, seal, generated, *, original=None, teacher=None):
    verify_inputs(data, targets, seal)
    report = audit(generated, original=original)
    reference, _ = _layout(targets)
    lengths, _ = _layout(generated[:, :, :4])
    report["reference_mean_length"] = float(reference.mean())
    for i, name in enumerate(ARMS):
        delta = lengths[i] - reference
        report["arms"][name]["mean_abs_length_error"] = float(np.abs(delta).mean())
    if teacher is not None:
        _array(teacher, (len(ARMS), QUERIES, 4), np.float64)
        if not np.isfinite(teacher).all() or (teacher > 0).any():
            raise ValueError("Expected finite nonpositive matched per-reference mean log probabilities")
        report["matched_logp"] = {
            name: {
                "mean": float(teacher[i].mean()),
                "delta": float((teacher[i] - teacher[0]).mean()),
            }
            for i, name in enumerate(ARMS)
        }
    return report
