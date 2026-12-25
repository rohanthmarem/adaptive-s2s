import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import merge_lora

assert merge_lora.base_key("transformer.layers.3.self_attn.in_projs.0") == "transformer.layers.3.self_attn.in_proj_weight"
assert merge_lora.base_key("transformer.layers.3.self_attn.out_projs.0") == "transformer.layers.3.self_attn.out_proj.weight"
assert merge_lora.base_key("transformer.layers.3.gating.linear_in") == "transformer.layers.3.gating.linear_in.weight"
assert merge_lora.base_key("linears.4") == "linears.4.weight"

torch.manual_seed(0)
base = {"transformer.layers.0.self_attn.in_proj_weight": torch.randn(6, 4, dtype=torch.bfloat16), "linears.0.weight": torch.randn(3, 4, dtype=torch.bfloat16),
        "norm.alpha": torch.ones(4)}
down, up = torch.randn(2, 4), torch.randn(6, 2)
adapter = {"transformer.layers.0.self_attn.in_projs.0.lora_A.weight": down, "transformer.layers.0.self_attn.in_projs.0.lora_B.weight": up}
merged, pairs = merge_lora.merge(base, adapter, 2.0)
expected = (base["transformer.layers.0.self_attn.in_proj_weight"].float() + 2.0 * up @ down).to(torch.bfloat16)
assert torch.equal(merged["transformer.layers.0.self_attn.in_proj_weight"], expected) and len(pairs) == 1
assert torch.equal(merged["linears.0.weight"], base["linears.0.weight"]) and merged["norm.alpha"] is base["norm.alpha"]
for bad in ({"transformer.layers.0.self_attn.in_projs.0.lora_A.weight": down},
            {"ghost.lora_A.weight": down, "ghost.lora_B.weight": up},
            {"linears.0.lora_A.weight": down, "linears.0.lora_B.weight": up}):
    try:
        merge_lora.merge(base, bad, 2.0)
        raise AssertionError(f"merge accepted a bad adapter: {sorted(bad)}")
    except ValueError:
        pass
print("PASS: LoRA merge maps moshi-finetune adapter names onto PersonaPlex weight names, adds scaling * B @ A in the base dtype, and rejects incomplete, unknown or misshapen adapters")
