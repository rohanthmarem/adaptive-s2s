from __future__ import annotations

import hashlib
import json
import resource
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import torch

import decode_qwen_pair as trial
from decode_kernels.analysis import valid
from decode_qwen_pair_stats import ARMS, PROMPTS, order


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def pread(io, shard, keys):
    original = io.safe_open
    count = []

    def serial(path, **kwargs):
        valid(Path(path).resolve() == shard.resolve() and kwargs["framework"] == "pt"
              and str(kwargs.get("device", "cpu")) == "cpu", "unexpected_shard")
        stream = original(path, **(kwargs | {"backend": "pread"}))
        valid(set(stream.keys()) == keys, "shard_index_coverage")
        count.append(len(keys))
        return stream

    with patch.object(io, "safe_open", serial):
        yield count
    valid(io.safe_open is original and count, "pread_restoration_or_coverage")


def signature(module):
    h = hashlib.sha256()
    seen = {}
    size = names = 0
    for name, p in module.named_parameters(remove_duplicate=False):
        valid(p.device.type == "cpu" and not p.requires_grad and p.numel() > 0, "unfrozen_parameter")
        address = p.data_ptr()
        if address not in seen:
            view = p.detach().contiguous().reshape(-1).view(torch.uint8)
            h.update(memoryview(view.numpy()))
            size += p.nbytes
            seen[address] = name
        names += 1
        h.update(json.dumps([name, seen[address], list(p.shape), str(p.dtype)]).encode())
    valid(names > 0, "empty_parameters")
    return dict(names=names, tensors=len(seen), bytes=size, sha256=h.hexdigest())


def coverage(model, adapter):
    return {"base": signature(model), "ordered": signature(adapter)}


def inputs(spec):
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    folder = Path(spec["vocab_dir"])
    valid(folder.name == spec["revision"], "vocab_revision")
    for name, expected in spec["vocab_sha256"].items():
        valid(digest(folder / name) == expected, "vocab_" + name)
    vocab = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in spec["stopping"]]
    valid(None not in stops and len(set(stops)) == 2 and vocab.pad_token_id == spec["pad"]
          and list(resolve_audio_token_ids(vocab)) == spec["audio_start_pad_end"], "vocabulary")
    data = json.loads(Path(spec["prompts"]).read_bytes())
    rows = []
    for i, row in enumerate(data["dialogues"]):
        valid(row["mode"] == ("ordered" if i % 2 else "bare"), "adapter_order")
        history = [{"role": "assistant", "text": row["assistant"]}] if "assistant" in row else []
        ids = render_audio_prompt(vocab, system_prompt=data["system"], history=history,
                                  user_text=row["user"], num_audio_tokens=0)
        valid(1 < len(ids) <= spec["max_prompt"] and spec["pad"] not in ids, "prompt_capacity")
        rows.append(torch.tensor([ids], dtype=torch.long))
    valid(len(rows) == PROMPTS and len({stamp(x.tolist()) for x in rows}) == PROMPTS, "prompt_inventory")
    return rows, stops


def load(spec):
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM, modeling_utils

    from inkling_duplex.reply_lora import ReplyAdapters

    wall, cpu = perf_counter(), process_time()
    expected = spec["snapshot_sha256"]
    folder = Path(snapshot_download(
        spec["model"], revision=spec["revision"], allow_patterns=list(expected),
        local_files_only=True, token=False,
    ))
    valid(folder.name == spec["revision"], "snapshot_revision")
    for name, value in expected.items():
        valid(digest(folder / name) == value, "snapshot_" + name)
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())["weight_map"]
    shard = folder / spec["shard"]
    valid(set(index.values()) == {shard.name} and digest(spec["lora"]) == spec["lora_sha256"],
          "unexpected_weights")
    report = {"asset_checks_s": perf_counter() - wall, "asset_cpu_s": process_time() - cpu}
    wall, cpu = perf_counter(), process_time()
    original = modeling_utils.safe_open
    with pread(modeling_utils, shard, set(index)) as reads:
        model, info = Qwen3_5ForCausalLM.from_pretrained(
            folder, local_files_only=True, attn_implementation="sdpa",
            dtype=torch.float16, output_loading_info=True,
        )
    valid(modeling_utils.safe_open is original and not info["missing_keys"] and not info["mismatched_keys"]
          and not info.get("error_msgs") and not info.get("conversion_errors"), "model_loading")
    model.eval().requires_grad_(False)
    kinds = list(model.config.layer_types)
    valid(len(kinds) == len(model.model.layers) == 24 and kinds.count("linear_attention") == 18
          and kinds.count("full_attention") == 6 and model.config._attn_implementation == "sdpa"
          and model.dtype == torch.float16 and model.device.type == "cpu", "qwen_geometry_or_kernel")
    valid(all(p.dtype == torch.float16 for p in model.parameters()), "model_precision")
    valid(trial.conv.qwen.causal_conv1d_update is trial.conv.STOCK, "load_changed_kernel")
    report.update(load_s=perf_counter() - wall, load_cpu_s=process_time() - cpu, reads=reads,
                  layer_types=kinds, missing=0, mismatches=0, unexpected=len(info["unexpected_keys"]),
                  load_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall, cpu = perf_counter(), process_time()
    settings = json.loads(Path(spec["lora_plan"]).read_bytes())["train"]
    adapter = ReplyAdapters(model, settings)
    adapter.load_export(torch.load(spec["lora"], map_location="cpu", weights_only=True)["adapters"])
    adapter.eval().requires_grad_(False)
    valid(len(adapter.names) == 96 and all(p.dtype == torch.float32 for p in adapter.parameters()),
          "adapter_coverage")
    report.update(adapter_s=perf_counter() - wall, adapter_cpu_s=process_time() - cpu,
                  adapter_layers=len(adapter.names))
    return model, adapter, report


@contextmanager
def conditioned(model, adapter, index):
    valid(not hasattr(model, "_reply_adapters_connected"), "adapter_leaked")
    with adapter.connected(model) if index % 2 else nullcontext():
        valid(bool(getattr(model, "_reply_adapters_connected", False)) == bool(index % 2), "adapter_state")
        yield
    valid(not hasattr(model, "_reply_adapters_connected"), "adapter_restore")


def run(spec, emit):
    from transformers import modeling_utils

    start, cpu = perf_counter(), process_time()
    prompts, stops = inputs(spec)
    pad, limit = spec["pad"], spec["limit"]
    hashes = [stamp(p.tolist()) for p in prompts]
    emit("inputs", dict(prompt_lengths=[p.shape[1] for p in prompts], prompt_sha256=hashes,
                        stops=stops, wall_s=perf_counter() - start, cpu_s=process_time() - cpu))
    original = modeling_utils.safe_open
    model, adapter, loaded = load(spec)
    initial = coverage(model, adapter)
    emit("loaded", loaded | {"parameters": initial})
    with torch.inference_mode():
        warmup = []
        for arm in ARMS:
            with trial.implementation(arm):
                tokens, used = trial.greedy_tokens(model, prompts[0], pad, stops, 4)
                warmup.append(tokens[0, :used.item()].tolist())
        valid(warmup[0] == warmup[1], "warmup_parity")
        emit("warm", {"tokens": len(warmup[0])})
        expected = []
        for i, arms in order(0):
            with conditioned(model, adapter, i):
                emit("activity", ["audit", i])
                ids, details = trial.audit(model, prompts[i], stops, limit)
                for arm in arms:
                    with trial.implementation(arm):
                        valid(modeling_utils.safe_open is original, "hf_loader_not_restored")
                        normal = trial.ordinary(model, prompts[i], pad, stops, limit)
                    valid(normal == ids, f"hf_ids_{arm}_{i}")
                expected.append(ids)
                emit("audit", details | {"index": i, "ids_sha256": stamp(ids), "hf_matches": list(arms)})
        valid(expected[0][:4] == warmup[0], "warmup_replay")
        for mirror in (0, 1):
            for i, arms in order(mirror):
                with conditioned(model, adapter, i):
                    for arm in arms:
                        emit("activity", ["measure", mirror, i, arm])
                        valid(modeling_utils.safe_open is original, "loader_not_restored")
                        with trial.implementation(arm):
                            ids, row = trial.measured(model, prompts[i], pad, stops, limit)
                        valid(ids == expected[i], f"timed_ids_{mirror}_{i}_{arm}")
                        emit("row", row | dict(index=i, mirror=mirror, arm=arm, ids_sha256=stamp(ids),
                                               native_threads=trial.conv.threads()))
    valid(coverage(model, adapter) == initial and [stamp(p.tolist()) for p in prompts] == hashes,
          "parameter_or_prompt_mutation")
    valid(modeling_utils.safe_open is original and trial.conv.qwen.causal_conv1d_update is trial.conv.STOCK
          and not hasattr(model, "_reply_adapters_connected"), "final_restore")
    emit("restored", dict(identical_parameters=True, identical_prompts=True, stock=True, pread_removed=True))
