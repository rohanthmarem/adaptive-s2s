import argparse
import hashlib
import json
import math
from pathlib import Path

from policy_reply_pilot import EXP, ROOT, read, save, sha

CACHE = Path.home() / ".cache/huggingface/hub"
EXPORT = ROOT / "out/phase4c_converged/tinker_mini/paired"
CHECKPOINTS = {
    "Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
RESULT = EXP / "adapters.json"


def header(path, dtype):
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 1_000_000:
            raise ValueError("Invalid metadata bound")
        raw = stream.read(length)
    tensors = json.loads(raw)
    tensors.pop("__metadata__", None)
    offset = 0
    width = {"BF16": 2, "F32": 4}[dtype]
    for tensor in sorted(tensors.values(), key=lambda t: t["data_offsets"]):
        size = math.prod(tensor["shape"]) * width
        if tensor["dtype"] != dtype or tensor["data_offsets"] != [offset, offset + size] or size <= 0:
            raise ValueError("Noncontiguous or unexpected tensor metadata")
        offset += size
    if not offset or path.stat().st_size != 8 + length + offset:
        raise ValueError("Data length mismatch")
    return tensors, {
        "file_bytes": path.stat().st_size, "metadata_bytes_read": length + 8, "dtype": dtype,
        "header_sha256": hashlib.sha256(raw).hexdigest(), "tensor_count": len(tensors), "parameters": offset // width,
    }


def local_qwen(name, revision):
    folder = CACHE / f"models--Qwen--{name}" / "snapshots" / revision
    config = read(folder / "config.json")
    tensors, summary = header(folder / "model.safetensors", "BF16")
    if config["model_type"] != "qwen2":
        raise ValueError("Unrecognized model type")
    layers = config["num_hidden_layers"]
    qv = [
        tensors[f"model.layers.{layer}.self_attn.{target}_proj.weight"]["shape"]
        for layer in range(layers) for target in ("q", "v")
    ]
    if any(len(shape) != 2 or shape[1] != config["hidden_size"] for shape in qv):
        raise ValueError("Wrong query or value projection shape")
    return summary | {
        "revision": revision, "layers": layers, "hidden": config["hidden_size"],
        "tokenizer_files": {p: sha(folder / p) for p in ("tokenizer.json", "tokenizer_config.json", "config.json")},
        "proposed_qv_rank4_parameters": 4 * sum(map(sum, qv)), "fit_or_generation_verified": False,
    }


def previous_adapter():
    folder = EXPORT / "peft"
    config = read(folder / "adapter_config.json")
    tensors, metadata = header(folder / "adapter_model.safetensors", "F32")
    rank = config["r"]
    projections = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")
    expected = {
        f"language_model.layers.{layer}.attn.{module}.lora_{side}.weight"
        for layer in range(24) for side in ("A", "B") for module in projections
    }
    if set(tensors) != expected or any(
        tensor["shape"][int(".lora_B." in key)] != rank for key, tensor in tensors.items()
    ):
        raise ValueError("Unexpected shared-layer adapter shapes")
    run = read(EXPORT / "summary.json")
    conversion = run["gguf_conversion"]
    converted = EXPORT / "inkling2-mini-phase4-paired-lora-f16.gguf"
    if conversion["tensor_count"] != len(expected) or conversion["rank"] != rank or run["rank"] != rank:
        raise ValueError("Rank or exported tensor count changed")
    if run["model"] != "thinkingmachines/Inkling-2-Mini:peft:65536:free":
        raise ValueError("Unexpected model")
    return metadata | {
        "training_backend": run["platform"], "requested_model": run["model"],
        "sft_records": len(run["sft_losses"]), "r": rank, "alpha": config["lora_alpha"],
        "config_modules": config["target_modules"], "header_attention_modules": list(projections),
        "physical_layers": 24, "conversion_report": conversion["status"],
        "gguf_type": conversion["gguf_arch"], "gguf_bytes": converted.stat().st_size,
        "loaded_or_retested": False,
    }


def audit():
    gguf = [ROOT / "out/decode/models/Inkling-2-Mini-UD-Q2_K_XL.gguf"]
    gguf.extend((CACHE / "models--unsloth--Inkling-2-Mini-GGUF/snapshots").glob("*/*.gguf"))
    return {
        "method_sha256": sha(Path(__file__)),
        "inspection": "metadata_and_file_lengths_only_no_tensor_values_no_integrity_claim",
        "inkling": {
            "gguf_inference_bytes": {f.name: f.stat().st_size for f in gguf},
            "hf_cache_inkling_model_safetensors": len(list(CACHE.glob("models--*Inkling*/snapshots/*/model*.safetensors"))),
            "historical_phase4_export": previous_adapter(),
        },
        "independent_local_alternative": {name: local_qwen(name, rev) for name, rev in CHECKPOINTS.items()},
        "new_training_runs": 0,
        "sources": [
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
            "https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/",
            "https://mattermost.com/blog/post-training-inkling-2-mini-on-your-own-mac/",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
            "https://qwen.readthedocs.io/en/v2.5/training/SFT/llama_factory.html",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("audit", "verify"))
    args = parser.parse_args()
    result = audit()
    if args.stage == "verify":
        if result != read(RESULT):
            raise ValueError("Changed checkpoint inventory")
    else:
        save(RESULT, result)
    print(RESULT.name, sha(RESULT))


if __name__ == "__main__":
    main()
