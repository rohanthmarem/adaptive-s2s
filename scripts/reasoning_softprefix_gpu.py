import argparse
import gc
import hashlib
import json
import math
import os
import resource
import signal
import sys
import time
from pathlib import Path


FITS = ("g960", "continued384", "g8", "timing", "shuffled")
CONDITIONS = (*FITS, "text", "fixed_swap", "no_content")
PACKS = {
    "train_language.npz": {"text", "audio", "target", "pairs"},
    "test_language.npz": {"text", "audio", "candidates", "rule_text", "rule_audio"},
    "train_proxy.npz": {"continued"},
    "test_proxy.npz": {"continued"},
    "train_features.npz": {"g960", "valid", "g8"},
    "test_features.npz": {"g960", "valid", "g8"},
    "fixed_swap.npz": {"g960", "valid", "audio", "candidates"},
}
SOURCES = {
    "reasoning_softprefix_gpu.py", "inkling_duplex/reasoning_softprefix.py",
    "inkling_duplex/acoustic_generation.py", "v6_reply_reduction.py", "plan.json",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def verify_files(root, source):
    require(set(source["files"]) == SOURCES | set(PACKS)
            and source["study"] == "softprefix"
            and source["trainer"] == source["files"]["reasoning_softprefix_gpu.py"],
            "Unexpected worker inventory")
    for name, expected in source["files"].items():
        path = root / name
        require(path.resolve() == root.resolve() / name and path.is_file()
                and digest(path) == expected, "Changed worker input")
    return json.loads((root / "plan.json").read_bytes())


def peak_bytes():
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return cpu * (1 if sys.platform == "darwin" else 1024)


def watch(stop):
    end = time.monotonic() + stop - time.time()

    def alarm(signum, frame):
        if time.time() >= stop or time.monotonic() >= end:
            raise TimeoutError("Reserved soft prefix work interval expired")
        if peak_bytes() > 5 * 1024**3:
            raise MemoryError("Worker CPU memory cap exceeded")

    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)


def entry():
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--study", required=True, choices=["softprefix"])
    cli.add_argument("--source", required=True)
    args = cli.parse_args()
    root = Path("/content")
    path = root / "source.json"
    require(digest(path) == args.source, "Unverified worker manifest")
    signature = json.loads(path.read_bytes())
    start, stop = signature["allocated"], signature["stop"]
    require(signature["job"] == args.job and 0 < stop - start <= 6960
            and start <= time.time() < stop, "Wrong study or clock block")
    watch(stop)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_OFFLINE="0")
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    plan = verify_files(root, signature)
    sys.path.insert(0, str(root))
    return root, signature, args.source, plan


if __name__ == "__main__":
    request = entry()

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex import reasoning_softprefix as speech
from inkling_duplex.acoustic_generation import greedy_tokens, sequence_log_probabilities

if __package__:
    from scripts import v6_reply_reduction as audit
else:
    import v6_reply_reduction as audit


def numeric(path):
    fields = PACKS[path.name]
    with np.load(path, allow_pickle=False) as raw:
        require(len(raw.files) == len(fields) and set(raw.files) == fields, "Unexpected data field")
        arrays = {k: raw[k] for k in raw.files}
    tensors = {}
    for key, array in arrays.items():
        dtype = np.float32 if key in {"g960", "continued", "g8"} else (
            np.bool_ if key == "valid" else np.int64 if key == "pairs" else np.int32
        )
        require(array.dtype == dtype and array.size and np.isfinite(array).all(), "Bad array type")
        value = torch.from_numpy(array)
        tensors[key] = value.long() if dtype == np.int32 else value
    return tensors


def sequences(ids, ndim):
    used = ids != speech.PAD
    require(ids.ndim == ndim and ids.dtype == torch.long and (ids >= 0).all()
            and used[..., 0].all() and not (used[..., 1:] & ~used[..., :-1]).any(),
            "Expected finite right-padded sequences")
    return used.sum(-1)


def check_prompt(ids, counts=None):
    require((sequences(ids, 2) <= 224).all(), "Prompt too long")
    if counts is None:
        require(not any((ids == tag).any() for tag in (speech.START, speech.AUDIO, speech.END)),
                "Audio marker in text bypass")
        return
    index = torch.arange(ids.size(1))[None]
    left = (ids == speech.START).long().argmax(1)[:, None]
    right = left + counts[:, None] + 2
    require((right < ids.size(1)).all() and torch.equal(ids == speech.START, index == left)
            and torch.equal(ids == speech.END, index == right)
            and torch.equal(ids == speech.AUDIO, (index > left) & (index < right)),
            "Prompt and masked prefix disagree")


def check_data(data, split, cfg):
    ref = cfg["cohort"]["test" if split == "fixed" else split]
    size = ref["pairs"] * 2 if split == "fixed" else ref["clips"]
    require(all(len(v) == size for k, v in data.items() if k != "pairs"), "Misaligned clip rows")
    x, m = data["g960"], data["valid"]
    counts = speech.Slots(x, m).counts()
    duration = x[..., -3]
    ticks = (duration / 0.08).round().long()
    require(not x[~m].any() and torch.equal(m, duration > 0)
            and torch.allclose(duration, ticks * 0.08, atol=1e-6, rtol=0)
            and (ticks[:, :-1][m[:, 1:]] == 4).all()
            and (ticks[m] >= 1).all() and (ticks[m] <= 4).all()
            and torch.allclose(x[..., -4], duration.cumsum(1).masked_fill(~m, 0), atol=1e-6, rtol=0),
            "Invalid complete-tick mask")
    check_prompt(data["audio"], counts)
    if split != "fixed":
        proxy, scores = data["continued"], data["g8"]
        require(int(counts.sum()) == ref["slots"] and int(ticks.sum()) == ref["ticks"]
                and proxy.shape == (*m.shape, 388) and scores.shape == (*m.shape, 8)
                and not proxy[~m].any() and not scores[~m].any()
                and torch.allclose(x[..., -4:], proxy[..., -4:], atol=1e-5, rtol=0),
                "Missing feature or mismatched clock")
        check_prompt(data["text"])
    if split == "train":
        pairs = data["pairs"]
        require(pairs.shape == (ref["pairs"], 2) and (pairs >= 0).all() and (pairs < size).all()
                and len(torch.unique(pairs)) == size and len(torch.unique(pairs[:, 1])) == len(pairs)
                and torch.equal(data["text"][pairs[:, 0]], data["text"][pairs[:, 1]])
                and (data["target"][pairs[:, 0]] != data["target"][pairs[:, 1]]).any(1).all(),
                "Invalid matched training pairs")
        targets = data["target"]
    else:
        targets = data["candidates"]
        require(targets.ndim == 3 and targets.size(1) == 5
                and all(len(t.unique(dim=0)) == 5 for t in targets), "Expected every candidate")
        if split == "test":
            for kind in ("text", "audio"):
                rules = data["rule_" + kind]
                require(rules.ndim == 3 and rules.size(1) == 2
                        and (rules[:, 0] != rules[:, 1]).any(1).all(), "Missing rule counterfactual")
                check_prompt(rules.flatten(0, 1), counts.repeat_interleave(2) if kind == "audio" else None)
            for context in data["text"].unique(dim=0):
                same = targets[(data["text"] == context).all(1)]
                require(torch.equal(same, same[0].expand_as(same)), "Inconsistent reference order")
    lengths = sequences(targets, 2 if split == "train" else 3)
    require((lengths >= 2).all() and (lengths <= 64).all()
            and torch.equal(targets == speech.STOP, torch.arange(targets.size(-1)) == lengths[..., None] - 1)
            and not any((targets == tag).any() for tag in (speech.START, speech.AUDIO, speech.END)),
            "Incorrect answer boundary")


def load_data(root, split, cfg):
    data = {}
    names = ["fixed_swap.npz"] if split == "fixed" else [
        f"{split}_{suffix}.npz" for suffix in ("language", "proxy", "features")
    ]
    for name in names:
        data.update(numeric(root / name))
    check_data(data, split, cfg)
    return data


def spaces(data, arm, model=None):
    if arm == "text":
        return None
    require(arm in CONDITIONS, "Unregistered comparison arm")
    x = data["g960"]
    mask = data["valid"]
    if arm in ("continued384", "g8", "timing", "no_content"):
        x = x.clone()
        x[..., :-4] = 0
        if arm == "g8":
            x[..., :8] = data["g8"]
        if arm == "continued384":
            x[..., :384] = data["continued"][..., :-4]
        if arm == "no_content":
            x[..., :-4][mask] = model.center[:-4].detach().cpu()
    return speech.Slots(x, mask)


def order_and_swap(size, cfg):
    order = torch.randperm(size, generator=torch.Generator().manual_seed(cfg["order_seed"]))
    permutation = torch.randperm(size, generator=torch.Generator().manual_seed(328218))
    swapped = torch.zeros(size, dtype=torch.bool)
    swapped[permutation[:size // 2]] = True
    return order, swapped


def examples(data, slots, indices, swaps):
    pairs = data["pairs"][indices]
    rows = pairs.flatten().repeat_interleave(2)
    assignment = torch.where(swaps[indices, None], pairs.flip(1), pairs)
    targets = assignment[:, [0, 1, 1, 0]].flatten()
    return data["audio"][rows], data["target"][targets], slots.take(rows)


def logp(lm, model, inputs):
    prompts, targets, slots = inputs
    return sequence_log_probabilities(lm, prompts, targets, speech.PAD, model, slots, chunk=64)


def objective(values):
    own, foil = values[::2], values[1::2]
    return (F.softplus(-4 * (own - foil)) / 4 - 0.25 * own).mean()


def initialize(lm, slots, cfg):
    torch.manual_seed(cfg["seed"])
    device = lm.get_input_embeddings().weight.device
    model = speech.SoftPrefix.from_training(slots).to(device)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == 635136
            and sum(p.numel() for p in model.parameters()) + model.noisy_token.numel() == 636160,
            "Different bridge capacity")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    return model, optimizer


def update(lm, model, optimizer, data, slots, batch, swap, cfg):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in batch.split(cfg["micro_pairs"]):
        score = logp(lm, model, examples(data, slots, part, swap))
        weighted = objective(score) * (len(part) / len(batch))
        weighted.backward()
        total += float(weighted.detach())
    require(all(p.grad is not None for p in model.parameters())
            and all(p.grad is None and not p.requires_grad for p in lm.parameters()),
            "Missing gradient or unfrozen language parameters")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
    require(float(norm) > 0 and math.isfinite(total), "Degenerate training update")
    optimizer.step()
    return total


def batches(prompts):
    lengths = (prompts != speech.PAD).sum(1)
    return [(rows, int(size)) for size in lengths.unique(sorted=True)
            for rows in torch.where(lengths == size)[0].split(8)]


def text_only(data):
    unique, inverse = data["text"].unique(dim=0, sorted=True, return_inverse=True)
    rows = torch.stack([torch.where(inverse == i)[0][0] for i in range(len(unique))])
    grouped = {k: data[k][rows] for k in ("text", "rule_text", "candidates")}
    require(all(torch.equal(v[inverse], data[k]) for k, v in grouped.items()),
            "Text bypass must be delivery blind")
    return grouped, inverse


def schedule(test, fixed):
    forward, rules, ranks = 0, 0, 0
    for arm in CONDITIONS:
        data = fixed if arm == "fixed_swap" else test
        if arm == "text":
            data, _ = text_only(test)
        key = "text" if arm == "text" else "audio"
        forward += len(batches(data[key]))
        ranks += math.ceil(len(data[key]) * 5 / 8)
        if arm in (*FITS, "text"):
            rules += len(batches(data["rule_" + key].flatten(0, 1)))
    return {"max_steps": 40 * forward + 8 * rules, "rank_batches": ranks,
            "generations": forward, "command_generations": rules}


def predict_tokens(lm, model, prompts, slots, limit, reverse=False):
    values = torch.empty((len(prompts), limit), dtype=torch.long)
    lengths = torch.empty(len(prompts), dtype=torch.long)
    groups = batches(prompts)
    for ids, size in reversed(groups) if reverse else groups:
        tokens, n = greedy_tokens(lm, prompts[ids, :size], speech.PAD, (speech.STOP, speech.PAD),
                                  limit, model, None if slots is None else slots.take(ids))
        values[ids] = tokens.cpu()
        lengths[ids] = n.cpu()
    return values, lengths


@torch.no_grad()
def predict(lm, model, data, arm, reverse):
    if arm == "text":
        data, inverse = text_only(data)
    key = "text" if arm == "text" else "audio"
    prompts = data[key]
    slots = spaces(data, arm, model)
    tokens, lengths = predict_tokens(lm, model, prompts, slots, 40, reverse)
    out = {"tokens": tokens, "lengths": lengths}
    candidates = data["candidates"]
    scores = torch.empty(candidates.shape[:2])
    chunks = torch.arange(scores.numel()).split(8)
    for idx in reversed(chunks) if reverse else chunks:
        row, column = idx // 5, idx % 5
        block = prompts[row], candidates[row, column], None if slots is None else slots.take(row)
        scores[row, column] = logp(lm, model, block).cpu()
    out["scores"] = scores
    if arm in (*FITS, "text"):
        controls = data["rule_" + key].flatten(0, 1)
        crossed = None if slots is None else slots.take(torch.arange(len(prompts)).repeat_interleave(2))
        words, sizes = predict_tokens(lm, model, controls, crossed, 8, reverse)
        out["rule_tokens"] = words.reshape(len(prompts), 2, 8)
        out["rule_lengths"] = sizes.reshape(len(prompts), 2)
    return {k: (v[inverse] if arm == "text" else v).numpy() for k, v in out.items()}


def usage():
    torch.cuda.synchronize()
    reserved = torch.cuda.max_memory_reserved()
    cpu = peak_bytes()
    require(cpu <= 5 * 1024**3 and reserved <= 12 * 1024**3, "Worker memory cap exceeded")
    return {"peak_cpu_bytes": cpu, "peak_reserved_bytes": reserved,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def frozen(path, cfg):
    from transformers import Qwen3_5ForCausalLM

    require(path.name == cfg["revision"] and all(
        digest(path / name) == sha for name, sha in cfg["files"].items()
    ), "Untrusted frozen model")
    import tempfile

    with tempfile.TemporaryDirectory() as temp:
        for name in cfg["files"]:
            (Path(temp) / name).symlink_to((path / name).resolve())
        lm, info = Qwen3_5ForCausalLM.from_pretrained(
            temp, dtype=torch.float16, local_files_only=True, output_loading_info=True,
            attn_implementation="sdpa",
        )
    require(not info["missing_keys"] and not info["mismatched_keys"]
            and type(lm).__name__ == cfg["architecture"]
            and sum(p.numel() for p in lm.parameters()) == cfg["parameters"],
            "Unrecognized Qwen checkpoint")
    lm.requires_grad_(False).eval().cuda()
    require(audit.model_hash(lm) == cfg["body"], "Loaded language parameters changed")
    return lm


def train_sample(data):
    indices, size = max(batches(data["audio"]), key=lambda pair: (len(pair[0]), pair[1]))
    require(len(indices) == 8, "Missing complete train-only decode batch")
    return indices, data["audio"][indices, :size]


@torch.no_grad()
def wiring(lm, model, train, full):
    indices, prompt = train_sample(train)
    sample = full.take(indices)
    expanded = F.pad(sample.values, (0, 0, 0, 1))
    valid = F.pad(sample.valid, (0, 1))
    clean = speech.Slots(expanded, valid)
    noisy = speech.Slots(expanded.masked_fill(~valid[..., None], 17), valid)
    provider = lm.get_input_embeddings()
    ids = prompt.to(provider.weight.device)
    base = provider(ids)
    x = model.inject(ids, base, clean.to(ids.device))
    y = model.inject(ids, base, noisy.to(ids.device))
    require(torch.equal(x, y) and torch.equal(x[ids != speech.AUDIO], base[ids != speech.AUDIO])
            and not torch.equal(x[ids == speech.AUDIO], base[ids == speech.AUDIO]),
            "Valid speech or untouched word embedding parity failed")
    started = time.perf_counter()
    actual = logp(lm, model, (prompt, train["target"][indices], sample))
    usage()
    rank_seconds = time.perf_counter() - started
    other = spaces(train, "no_content", model).take(indices)
    alternate = logp(lm, model, (prompt, train["target"][indices], other))
    effect = float((actual - alternate).abs().max())
    require(math.isfinite(effect) and effect > 1e-6, "No active speech effect in the frozen LM")
    started = time.perf_counter()
    tokens, lengths = predict_tokens(lm, model, prompt, clean, 40)
    usage()
    decode_seconds = time.perf_counter() - started
    again, used = predict_tokens(lm, model, prompt, noisy, 40, True)
    require(torch.equal(tokens, again) and torch.equal(lengths, used),
            "Masked padding changed full-vocabulary greedy decoding")
    control, control_n = predict_tokens(lm, model, prompt, other, 40)
    return {"rank_seconds": rank_seconds, "decode_seconds": decode_seconds,
            "decode_steps": int(lengths.max()), "active_logp_max_abs": effect,
            "greedy_changes_training": int(((tokens != control).any(1) | (lengths != control_n)).sum()),
            "padding_and_words_equal": True, "greedy_replay_equal": True}


def preflight(lm, data, cfg, workload, setup, stop):
    started = time.perf_counter()
    options = cfg["fit"]
    slots = spaces(data, "g960")
    model, opt = initialize(lm, slots, options)
    order, swapped = order_and_swap(len(data["pairs"]), options)
    batch = order[:options["pair_batch"]]
    swaps = torch.zeros_like(swapped)

    @torch.no_grad()
    def cost():
        scores = [logp(lm, model, examples(data, slots, part, swaps))
                  for part in batch.split(options["micro_pairs"])]
        return float(objective(torch.cat(scores)))

    initial = cost()
    started_steps = time.perf_counter()
    for _ in range(2):
        update(lm, model, opt, data, slots, batch, swaps, options)
    usage()
    per_update = (time.perf_counter() - started_steps) / 2
    final = cost()
    require(0 <= final < initial and math.isfinite(initial), "Failed train-only wiring check")
    detail = wiring(lm, model.eval(), data, slots)
    require(audit.model_hash(lm) == cfg["model"]["body"], "Preflight changed the frozen body")
    inference = (workload["max_steps"] * detail["decode_seconds"] / detail["decode_steps"]
                 + workload["rank_batches"] * detail["rank_seconds"])
    estimate = 1.2 * (170 * per_update + 2 * inference + setup)
    return detail | {"initial_loss": initial, "final_loss": final, "update_seconds": per_update,
                     "forecast_remaining": estimate, "available_remaining": stop - time.time(),
                     "seconds": time.perf_counter() - started, **usage()}


def fit(lm, data, arm, cfg, out):
    started = time.perf_counter()
    slots = spaces(data, arm)
    model, optimizer = initialize(lm, slots, cfg)
    initial = audit.hash_tensors(model.named_parameters())
    order, swapped = order_and_swap(len(data["pairs"]), cfg)
    if arm != "shuffled":
        swapped.zero_()
    losses = []
    for batch in order.split(cfg["pair_batch"]):
        losses.append(update(lm, model, optimizer, data, slots, batch, swapped, cfg))
        usage()
        if len(losses) % 10 == 0:
            print("steps", arm, len(losses), flush=True)
    require(len(losses) == cfg["steps"] and all(torch.isfinite(v).all() for v in model.parameters()),
            "Incomplete fit")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = out / f"{arm}.pt"
    with path.open("xb") as handle:
        torch.save({"plan": speech.PLAN_SHA, "arm": arm, "state": state}, handle)
    return {"initial": initial, "order": audit.hash_tensors([("order", order)]),
            "swaps": int(swapped.sum()), "steps": len(losses), "checkpoint": digest(path),
            "mean_step_loss": sum(losses) / len(losses), "seconds": time.perf_counter() - started,
            **usage()}


def parity(first, second):
    require(set(first) == set(second) and all(first[k].shape == second[k].shape
            and first[k].dtype == second[k].dtype for k in first), "Changed replay layout")
    for key in first.keys() - {"scores"}:
        require(np.array_equal(first[key], second[key]), "Greedy replay differs")
    a, b = first["scores"].astype(np.float64), second["scores"].astype(np.float64)
    gap = float(np.abs(a - b).max())
    require(gap <= 1e-5 and np.array_equal(
        a[:, :, None] - a[:, None, :] > 1e-6, b[:, :, None] - b[:, None, :] > 1e-6
    ), "Reference margins changed in replay")
    return gap


def evaluate(lm, test, fixed, trained, out, reverse):
    details = {}
    for arm in reversed(CONDITIONS) if reverse else CONDITIONS:
        start = time.perf_counter()
        weight = "g960" if arm in ("no_content", "fixed_swap") else arm
        model = None if arm == "text" else speech.load_prefix(
            out / f"{weight}.pt", trained[weight]["checkpoint"], arm=weight
        ).cuda()
        data = fixed if arm == "fixed_swap" else test
        prediction = predict(lm, model, data, arm, reverse)
        tag = "replay" if reverse else "prediction"
        with (out / f"{arm}_{tag}.npz").open("xb") as stream:
            np.savez(stream, **prediction)
        info = {"seconds": time.perf_counter() - start, **usage()}
        if reverse:
            with np.load(out / f"{arm}_prediction.npz", allow_pickle=False) as first:
                info["score_max_abs"] = parity(dict(first), prediction)
        details[arm] = info
        print(tag, arm, round(info["seconds"], 3), flush=True)
    return details


def run(root, source, source_sha, cfg):
    from huggingface_hub import snapshot_download
    import transformers

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for module, name in (
        (speech, "inkling_duplex/reasoning_softprefix.py"),
        (sys.modules[greedy_tokens.__module__], "inkling_duplex/acoustic_generation.py"),
        (audit, "v6_reply_reduction.py"),
    ):
        require(Path(module.__file__).resolve() == root / name
                and digest(root / name) == source["files"][name], "Unexpected imported implementation")
    device = torch.cuda.get_device_name()
    require(source["files"]["plan.json"] == speech.PLAN_SHA
            and torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and tuple(cfg["fit"]["arms"]) == FITS and tuple(cfg["evaluation"]["predictions"]) == CONDITIONS
            and "T4" in device.split() and torch.cuda.device_count() == 1
            and transformers.__version__ == cfg["model"]["transformers"],
            "Incompatible registered environment")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(12 * 1024**3 / total)
    out = root / "results"
    out.mkdir(exist_ok=True)
    require(not any(out.iterdir()), "Results directory is occupied")
    model = cfg["model"]
    train = load_data(root, "train", cfg)
    snapshot = Path(snapshot_download(
        model["repo"], revision=model["revision"], allow_patterns=list(model["files"]),
        token=False, max_workers=1,
    ))
    lm = frozen(snapshot, model)
    stamp = {
        "job": source["job"], "source": source_sha, "plan": speech.PLAN_SHA, "device": device,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "body": model["body"], "setup_seconds": time.time() - source["allocated"],
        "deterministic": torch.are_deterministic_algorithms_enabled(), "threads": torch.get_num_threads(),
        "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    started = time.perf_counter()
    try:
        probe = preflight(lm, train, cfg, source["workload"], stamp["setup_seconds"], source["stop"])
    except BaseException as exc:
        write(out / "failure.json", stamp | {
            "stage": "preflight", "error": type(exc).__name__,
            "preflight_seconds": time.perf_counter() - started,
            "elapsed_seconds": time.time() - source["allocated"],
        })
        raise
    write(out / "preflight.json", stamp | {"probe": probe})
    print("preflight", round(probe["seconds"], 3), round(probe["forecast_remaining"]), flush=True)
    require(0 < probe["forecast_remaining"] < source["stop"] - time.time(),
            "Projected schedule exceeds the remaining time")
    gc.collect()
    torch.cuda.empty_cache()
    trained = {}
    for arm in FITS:
        trained[arm] = fit(lm, train, arm, cfg["fit"], out)
        require(all(trained[arm][k] == trained["g960"][k] for k in ("initial", "order"))
                and trained[arm]["swaps"] == (202 if arm == "shuffled" else 0)
                and audit.model_hash(lm) == model["body"], "Unmatched fits or frozen body changed")
        print("fit", arm, round(trained[arm]["seconds"], 3), flush=True)
    del train
    write(out / "fits.json", stamp | {"arms": trained})
    verify_files(root, source)
    test, fixed = load_data(root, "test", cfg), load_data(root, "fixed", cfg)
    require(schedule(test, fixed) == source["workload"], "Unregistered inference schedule")
    first = evaluate(lm, test, fixed, trained, out, False)
    require(audit.model_hash(lm) == model["body"], "Prediction changed the frozen body")
    del lm, test, fixed
    gc.collect()
    torch.cuda.empty_cache()
    restore_start = time.perf_counter()
    verify_files(root, source)
    lm = frozen(snapshot, model)
    test, fixed = load_data(root, "test", cfg), load_data(root, "fixed", cfg)
    reload_seconds = time.perf_counter() - restore_start
    second = evaluate(lm, test, fixed, trained, out, True)
    require(audit.model_hash(lm) == model["body"], "Replay changed the frozen body")
    files = {p.name: digest(p) for p in sorted(out.iterdir())}
    elapsed = time.time() - source["allocated"]
    require(0 < elapsed < 6960 and time.time() < source["stop"], "Late study completion")
    write(out / "complete.json", stamp | {
        "predictions": first, "replay": second, "reload_seconds": reload_seconds,
        "wall_seconds": elapsed, "outputs": files, "body_after": model["body"], **usage(),
    })
    print("verified full replay", source["job"], round(elapsed, 3), flush=True)


if __name__ == "__main__":
    try:
        run(*request)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
