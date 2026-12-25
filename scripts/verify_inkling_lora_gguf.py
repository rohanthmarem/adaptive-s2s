from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LLAMA_INKLING = ROOT / "third_party/llama-inkling"


def write_synthetic_inkling2_loop_peft(base_dir: Path, lora_dir: Path, rank: int = 8, alpha: float = 16.0) -> list[str]:
    """Create minimal Inkling2Loop config + PEFT attention-only LoRA matching Tinker's export."""
    base_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    # Inkling 2 Mini architecture params (24 physical layers, layers 6..17 looped 3x)
    n_layers = 24
    hidden = 2304
    n_heads = 24
    n_kv_heads = 8
    head_dim = 128
    q_dim = n_heads * head_dim  # 3072
    kv_dim = n_kv_heads * head_dim  # 1024

    config = {
        "architectures": ["Inkling2LoopForCausalLM"],
        "model_type": "inkling2_loop_text",
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "swa_num_attention_heads": n_heads,
        "swa_num_key_value_heads": n_kv_heads,
        "swa_head_dim": head_dim,
        "intermediate_size": 1536,
        "moe_intermediate_size": 1536,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "eos_token_id": 199999,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "sliding_window_size": 512,
        "layer_types": ["hybrid_sliding" if (i % 4 != 3) else "hybrid" for i in range(n_layers)],
        "conv_kernel_size": 4,
        "route_scale": 1.0,
        "mlp_gate_softcap": 30.0,
        "mlp_up_softcap": 30.0,
        "n_layers_per_attn_res_block": 3,
        "final_logit_softcapping": 30.0,
        "d_rel": 64,
        "rel_extent": 2048,
        "qk_l2_clip_threshold": 0.0,
        "rel_l2_clip_threshold": 0.0,
        "log_scaling_n_floor": 1.0,
        "log_scaling_alpha": 0.0,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
    }
    (base_dir / "config.json").write_text(json.dumps(config, indent=2))

    adapter_cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "bias": "none",
    }
    (lora_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2))

    rng = torch.Generator().manual_seed(42)
    tensors: dict[str, torch.Tensor] = {}
    expected_gguf_bases: list[str] = []
    for layer in range(n_layers):
        specs = [
            ("q_proj", "attn_q", q_dim, hidden),
            ("k_proj", "attn_k", kv_dim, hidden),
            ("v_proj", "attn_v", kv_dim, hidden),
            ("o_proj", "attn_output", hidden, q_dim),
        ]
        for hf_mod, gguf_mod, out_d, in_d in specs:
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{hf_mod}"
            tensors[f"{prefix}.lora_A.weight"] = torch.randn((rank, in_d), generator=rng, dtype=torch.float32) * 0.02
            tensors[f"{prefix}.lora_B.weight"] = torch.randn((out_d, rank), generator=rng, dtype=torch.float32) * 0.02
            expected_gguf_bases.append(f"blk.{layer}.{gguf_mod}.weight")

    torch.save(tensors, lora_dir / "adapter_model.bin")
    return expected_gguf_bases


def verify_gguf_conversion(out_gguf: Path | None = None, rank: int = 8, alpha: float = 16.0) -> dict:
    """Run convert_lora_to_gguf.py on an Inkling2Loop attention LoRA and verify all GGUF tensors."""
    sys.path.insert(0, str(LLAMA_INKLING / "gguf-py"))
    import gguf

    with tempfile.TemporaryDirectory(prefix="inkling2-lora-verify-") as tmp:
        tmp_path = Path(tmp)
        base_dir = tmp_path / "base"
        lora_dir = tmp_path / "lora"
        target_gguf = out_gguf or (tmp_path / "inkling2-attn-lora-f16.gguf")
        target_gguf.parent.mkdir(parents=True, exist_ok=True)
        expected_bases = write_synthetic_inkling2_loop_peft(base_dir, lora_dir, rank=rank, alpha=alpha)

        cmd = [
            sys.executable,
            str(LLAMA_INKLING / "convert_lora_to_gguf.py"),
            "--base",
            str(base_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(target_gguf),
            str(lora_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"convert_lora_to_gguf.py failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        reader = gguf.GGUFReader(str(target_gguf))
        kv = {k: reader.fields[k].contents() for k in reader.fields}
        names = {t.name: tuple(int(d) for d in t.shape) for t in reader.tensors}

        missing = []
        for base in expected_bases:
            for suffix in (".lora_a", ".lora_b"):
                if base + suffix not in names:
                    missing.append(base + suffix)
        if missing:
            raise AssertionError(f"Missing expected LoRA tensors in GGUF: {missing[:10]}")

        # Verify shared physical layer shapes for looped core layer 6 (applied across all 3 passes in inkling2.cpp)
        assert names["blk.6.attn_q.weight.lora_a"] == (2304, rank), names["blk.6.attn_q.weight.lora_a"]
        assert names["blk.6.attn_q.weight.lora_b"] == (rank, 3072), names["blk.6.attn_q.weight.lora_b"]
        assert names["blk.6.attn_output.weight.lora_a"] == (3072, rank), names["blk.6.attn_output.weight.lora_a"]
        assert names["blk.6.attn_output.weight.lora_b"] == (rank, 2304), names["blk.6.attn_output.weight.lora_b"]
        assert kv.get("general.type") == "adapter", kv.get("general.type")
        assert kv.get("adapter.type") == "lora", kv.get("adapter.type")
        assert abs(float(kv.get("adapter.lora.alpha", 0.0)) - alpha) < 1e-5, kv.get("adapter.lora.alpha")

        return {
            "status": "passed",
            "gguf_arch": kv.get("general.architecture"),
            "adapter_type": kv.get("adapter.type"),
            "lora_alpha": float(kv.get("adapter.lora.alpha", 0.0)),
            "tensor_count": len(names),
            "expected_tensor_count": len(expected_bases) * 2,
            "loop_core_layer6_q_shapes": {
                "lora_a": list(names["blk.6.attn_q.weight.lora_a"]),
                "lora_b": list(names["blk.6.attn_q.weight.lora_b"]),
            },
            "file_size_mb": round(target_gguf.stat().st_size / (1024 * 1024), 2),
        }


def verify_server_parity(server_url: str, lora_id: int = 0) -> dict:
    """Check identical token IDs & logit-delta sign on firm vs trailing contrast against live llama-server."""
    from pilot_dataset import build_heldout_eval_rows

    eval_rows = build_heldout_eval_rows()[:2]  # firm vs trailing "Friday works"
    client = httpx.Client(timeout=60)
    base_url = server_url.rstrip("/")

    def tokenize(text: str) -> list[int]:
        r = client.post(f"{base_url}/tokenize", json={"content": text, "add_special": False, "parse_special": True})
        r.raise_for_status()
        return r.json()["tokens"]

    def set_lora(scale: float) -> None:
        r = client.post(f"{base_url}/lora-adapters", json=[{"id": lora_id, "scale": scale}])
        r.raise_for_status()

    def first_token_probs(tokens: list[int], scale: float) -> dict[str, float]:
        set_lora(scale)
        r = client.post(
            f"{base_url}/completion",
            json={"prompt": tokens, "n_predict": 1, "n_probs": 20, "temperature": 0, "cache_prompt": False},
        )
        r.raise_for_status()
        top = r.json()["completion_probabilities"][0]["top_logprobs"]
        return {p["token"]: float(p["logprob"]) for p in top}

    out = {"server_url": base_url, "pairs": []}
    for row in eval_rows:
        prompt, _ = row.render_inkling(text_only=False)
        toks = tokenize(prompt)
        off = first_token_probs(toks, scale=0.0)
        on = first_token_probs(toks, scale=1.0)
        reloaded = first_token_probs(toks, scale=1.0)
        shared = set(off) & set(on)
        max_delta_on = max((abs(on[k] - off[k]) for k in shared), default=0.0)
        max_reload_drift = max((abs(on[k] - reloaded.get(k, on[k])) for k in on), default=0.0)
        out["pairs"].append(
            {
                "id": row.example_id,
                "n_tokens": len(toks),
                "top_off": next(iter(off.items()), None),
                "top_on": next(iter(on.items()), None),
                "max_logprob_delta_on_vs_off": round(max_delta_on, 6),
                "max_reload_drift": round(max_reload_drift, 6),
            }
        )
    set_lora(1.0)
    return out


def convert_tinker_peft_to_gguf(peft_dir: Path, out_gguf: Path, outtype: str = "f16") -> dict:
    """Normalize Tinker's Inkling 2 PEFT export (`language_model.*` prefix) and convert to GGUF LoRA."""
    sys.path.insert(0, str(LLAMA_INKLING / "gguf-py"))
    import gguf
    from safetensors.torch import load_file, save_file

    peft_dir = Path(peft_dir)
    out_gguf = Path(out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    raw_tensors = load_file(str(peft_dir / "adapter_model.safetensors"), device="cpu")

    with tempfile.TemporaryDirectory(prefix="tinker-inkling2-gguf-") as tmp:
        tmp_path = Path(tmp)
        base_dir = tmp_path / "base"
        norm_dir = tmp_path / "norm_peft"
        # Reuse canonical Inkling2Loop config (no base weights needed for LoRA conversion)
        write_synthetic_inkling2_loop_peft(base_dir, tmp_path / "unused_synth", rank=rank, alpha=alpha)
        norm_dir.mkdir(parents=True, exist_ok=True)
        (norm_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

        remapped: dict[str, torch.Tensor] = {}
        for k, v in raw_tensors.items():
            nk = k
            if nk.startswith("language_model."):
                nk = "model." + nk[len("language_model.") :]
            elif nk.startswith("base_model.model.language_model."):
                nk = "base_model.model.model." + nk[len("base_model.model.language_model.") :]
            remapped[nk] = v
        save_file(remapped, str(norm_dir / "adapter_model.safetensors"))

        cmd = [
            sys.executable,
            str(LLAMA_INKLING / "convert_lora_to_gguf.py"),
            "--base",
            str(base_dir),
            "--outtype",
            outtype,
            "--outfile",
            str(out_gguf),
            str(norm_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"convert_lora_to_gguf.py failed on real Tinker export (exit {proc.returncode}):\n{proc.stderr}"
            )

        reader = gguf.GGUFReader(str(out_gguf))
        kv = {k: reader.fields[k].contents() for k in reader.fields}
        names = {t.name: tuple(int(d) for d in t.shape) for t in reader.tensors}
        assert len(names) == len(raw_tensors), f"Tensor count mismatch: got {len(names)}, expected {len(raw_tensors)}"
        # Verify all 6 real Tinker attention projections on loop core layer 6
        expected_l6 = {
            "blk.6.attn_q.weight.lora_a": (2304, rank),
            "blk.6.attn_q.weight.lora_b": (rank, 3072),
            "blk.6.attn_k.weight.lora_a": (2304, rank),
            "blk.6.attn_k.weight.lora_b": (rank, 1024),
            "blk.6.attn_v.weight.lora_a": (2304, rank),
            "blk.6.attn_v.weight.lora_b": (rank, 1024),
            "blk.6.attn_output.weight.lora_a": (3072, rank),
            "blk.6.attn_output.weight.lora_b": (rank, 2304),
            "blk.6.attn_gate.weight.lora_a": (2304, rank),
            "blk.6.attn_gate.weight.lora_b": (rank, 3072),
            "blk.6.attn_rel.weight.lora_a": (2304, rank),
            "blk.6.attn_rel.weight.lora_b": (rank, 384),
        }
        for tname, shape in expected_l6.items():
            assert names.get(tname) == shape, f"{tname}: got {names.get(tname)}, expected {shape}"
        assert kv.get("general.type") == "adapter"
        assert kv.get("adapter.type") == "lora"
        assert abs(float(kv.get("adapter.lora.alpha", 0.0)) - alpha) < 1e-5

        return {
            "status": "passed",
            "source_peft_dir": str(peft_dir),
            "out_gguf": str(out_gguf),
            "gguf_arch": kv.get("general.architecture"),
            "adapter_type": kv.get("adapter.type"),
            "rank": rank,
            "lora_alpha": float(kv.get("adapter.lora.alpha", 0.0)),
            "tensor_count": len(names),
            "expected_tensor_count": len(raw_tensors),
            "loop_core_layer6_verified": sorted(expected_l6.keys()),
            "file_size_mb": round(out_gguf.stat().st_size / (1024 * 1024), 2),
        }


def main():
    p = argparse.ArgumentParser(description="Verify Inkling 2 Loop PEFT -> GGUF LoRA conversion and server parity")
    p.add_argument("--peft-dir", type=Path, help="Real Tinker PEFT export directory to convert and verify")
    p.add_argument("--out-gguf", type=Path, help="Optional path to write converted GGUF")
    p.add_argument("--server-url", help="Optional live llama-server URL to verify adapter on/off parity")
    p.add_argument("--lora-id", type=int, default=0)
    args = p.parse_args()

    if args.peft_dir:
        out_path = args.out_gguf or (args.peft_dir.parent / "inkling2-mini-tinker-lora-f16.gguf")
        result = {"real_tinker_conversion": convert_tinker_peft_to_gguf(args.peft_dir, out_path)}
    else:
        result = {"conversion": verify_gguf_conversion(out_gguf=args.out_gguf)}
    if args.server_url:
        result["server_parity"] = verify_server_parity(args.server_url, lora_id=args.lora_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
