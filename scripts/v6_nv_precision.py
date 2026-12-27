import hashlib
import json

ACCELERATORS = ("L4", "G4", "A100", "T4")


def resources(accelerator, design):
    if accelerator not in ACCELERATORS:
        raise ValueError("Unsupported width accelerator")
    base = design.read_bytes()
    if accelerator == "T4":
        fallback = json.loads(design.with_name("nv_width_fallback.json").read_bytes())
        if (
            fallback["base_sha256"] != hashlib.sha256(base).hexdigest()
            or fallback["gpu"] != accelerator
        ):
            raise ValueError("Fallback is bound to a different trial")
        return fallback
    train = json.loads(base)["train"]
    return {
        "gpu": accelerator,
        "amp": train["amp"],
        "activation_recompute_ticks": train["activation_recompute_ticks"],
        "replay_after_nonfinite_gradients": 0,
        "minimum_gib": 21,
        "cold_evaluation": False,
    }
