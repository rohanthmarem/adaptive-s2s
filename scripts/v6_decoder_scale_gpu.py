import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import torch

if __package__:
    from scripts import v6_decoder_device as hardware
    from scripts import v6_reply_gpu as gpu
else:
    import v6_decoder_device as hardware
    import v6_reply_gpu as gpu


def configure(base, plan):
    model = plan["backbone"]
    if (
        base["arms"] != gpu.ARMS
        or plan["arms"] != ["paired", "shuffled", "timing"]
        or plan["controls"] != ["text", "constant", "init"]
        or model["embedding_dimension"] != 4096
        or model["vocabulary"] != 248320
        or model["attention"] != "sdpa"
        or model["compute"] != "bfloat16"
        or model["weights"] != "nf4_double"
        or model["device"] != "L4"
        or model["libraries"]["transformers"] != base["frozen"]["transformers"]
    ):
        raise ValueError("Unexpected 9B training protocol")
    training = plan["training"]
    if (
        base["training"]["seed"] != training["seed"]
        or base["training"]["selection"] != training["selection"]
        or (training["micro_pairs"], training["vocab_chunk"], training["batch"]) != (1, 32, 4)
    ):
        raise ValueError("Decoder study budget mismatch")
    settings = deepcopy(base)
    settings["frozen"].update(
        {k: model[k] for k in ("model", "revision", "embedding_dimension", "weights")}
    )
    settings["training"].update({k: training[k] for k in ("micro_pairs", "vocab_chunk")})
    settings["decoding"]["batch"] = training["batch"]
    settings["studies"] = {plan["study"]: list(plan["arms"])}
    settings["controls"] = {plan["study"]: list(plan["controls"])}
    return settings


def check_snapshot(folder, spec, tokens):
    if folder.name != spec["revision"]:
        raise ValueError("Changed model revision")
    index = "model.safetensors.index.json"
    expected = spec["model_files"] | {
        name: tokens["metadata"][name] for name in ("config.json", index)
    }
    if any(gpu.qa.digest(folder / key) != digest for key, digest in expected.items()):
        raise ValueError("Model shard verification failed")
    mapping = json.loads((folder / index).read_bytes())["weight_map"]
    if set(mapping.values()) != set(spec["model_files"]):
        raise ValueError("Unexpected checkpoint shard list")
    config = json.loads((folder / "config.json").read_bytes())["text_config"]
    if (
        config["hidden_size"] != spec["embedding_dimension"]
        or config["vocab_size"] != spec["vocabulary"]
        or config["num_hidden_layers"] != spec["blocks"]
        or config["attention_dropout"] != 0
    ):
        raise ValueError("Incompatible architecture")
    return expected


def quantized_model(spec, tokens, compute):
    from bitsandbytes.nn import Linear4bit
    from huggingface_hub import snapshot_download
    from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM

    folder = Path(
        snapshot_download(
            spec["model"],
            revision=spec["revision"],
            allow_patterns=[*spec["model_files"], "config.json", "model.safetensors.index.json"],
            max_workers=2,
        )
    )
    evidence = check_snapshot(folder, spec, tokens)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[compute]
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        attn_implementation=spec["attention"],
        dtype=dtype,
        quantization_config=quant,
        device_map={"": 0},
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info.get("error_msgs"):
        raise ValueError("Incomplete frozen language weights")
    model.eval().requires_grad_(False)
    modules = [layer for layer in model.modules() if isinstance(layer, Linear4bit)]
    matrix = model.get_input_embeddings().weight
    if (
        matrix.shape != (spec["vocabulary"], spec["embedding_dimension"])
        or matrix.dtype != dtype
        or any(layer.compute_dtype != dtype for layer in modules)
        or len(modules) < spec["blocks"]
        or any(p.device.type != "cuda" for p in model.parameters())
        or any(
            layer.weight.quant_type != "nf4"
            or layer.weight.quant_state is None
            or not layer.weight.quant_state.nested
            for layer in modules
        )
    ):
        raise ValueError("Missing quantized CUDA language layers")
    return model, {
        "hashes": evidence,
        "four_bit_layers": len(modules),
        "bytes": model.get_memory_footprint(),
        "ignored_count": len(info.get("unexpected_keys", ())),
    }


def run(job, study, root, out, source):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import accelerate
    import bitsandbytes
    import transformers

    started = time.perf_counter()
    if gpu.qa.digest(root / "source.json") != source:
        raise ValueError("Changed run manifest")
    signature = json.loads((root / "source.json").read_bytes())
    hashes = signature["files"]
    if signature["study"] != study or any(gpu.qa.digest(root / k) != v for k, v in hashes.items()):
        raise ValueError("Decoder scale input digest failure")
    plan, base, tokens, manifest = [
        json.loads((root / name).read_bytes())
        for name in ("scale.json", "plan.json", "tokens.json", "inputs.json")
    ]
    settings = configure(base, plan)
    spec = plan["backbone"]
    device = torch.cuda.get_device_name()
    compute = hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    versions = {
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }
    if (
        study != plan["study"]
        or versions != spec["libraries"]
        or hashes["plan.json"] != manifest["design"]
        or hashes["scale.json"] != tokens["design"]
        or tokens["tokenizer"] != spec["tokenizer_sha256"]
        or hashes["inputs.json"] != plan["base"]["reply_inputs"]
        or hashes["plan.json"] != plan["base"]["reply_plan"]
    ):
        raise ValueError("Incompatible training environment")
    info = {
        "job": job,
        "source": source,
        "inputs": hashes["inputs.json"],
        "plan": hashes["scale.json"],
        "study": study,
        "versions": versions,
        "torch": str(torch.__version__),
        "device": device,
        "hardware": signature["hardware"],
    }
    print(info, flush=True)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Run requires a new output folder")
    model, info["model"] = quantized_model(spec, tokens, compute)
    info["load_seconds"] = time.perf_counter() - started
    print("loaded", info["model"]["bytes"], round(info["load_seconds"], 1), flush=True)
    info.update(gpu.experiment(model, settings, manifest, root, out, study))
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Language parameters received gradients")
    info["outputs"] = {x.name: gpu.qa.digest(x) for x in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--job", required=True)
    args.add_argument("--study", choices=["language"], required=True)
    args.add_argument("--source", required=True)
    parsed = args.parse_args()
    run(parsed.job, parsed.study, Path("/content"), Path("/content/results"), parsed.source)
