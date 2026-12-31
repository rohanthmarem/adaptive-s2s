import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_reply_lora_late16_cmd_v2_gpu as base
    from scripts import v6_reply_reduction as audit
else:
    import v6_reply_lora_late16_cmd_v2_gpu as base
    import v6_reply_reduction as audit

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

STUDY = "reply_lora_late16_confirm"
FITTED_ARMS = base.FITTED_ARMS
EXTERNAL_PANELS = ("ravdess", "rohanth")
CORE_PACKS = dict(base.PACKS)
EXTERNAL_PACK_FIELDS = {
    "language": {"text", "audio", "candidates"},
    "late16": {"slots", "valid"},
    "fixed_swap_late16": {"slots", "valid", "audio", "candidates"},
}
CODE_FILES = {
    "v6_reply_lora_confirm_gpu.py",
    "v6_reply_lora_late16_cmd_v2_gpu.py",
    "plan.json",
    "v6_reply_reduction.py",
    "adaptive_s2s/audio_hnet.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/utterance_bridge.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/reply_lora.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_files(plan):
    names = set(CODE_FILES) | set(CORE_PACKS)
    for panel in plan["external_panels"]:
        names.add(f"{panel}_language.npz")
        names.add(f"{panel}_late16.npz")
        names.add(f"{panel}_fixed_swap_late16.npz")
    for seed in plan["seeds"]["reused"]:
        for arm in FITTED_ARMS:
            names.add(f"seed_{int(seed)}_{arm}.pt")
    return names


def verify_files(root, signature):
    require(
        signature.get("study") == STUDY
        and signature.get("trainer") == signature["files"].get("v6_reply_lora_confirm_gpu.py"),
        "Unexpected P116 worker inventory",
    )
    plan_path = root / "plan.json"
    require(plan_path.is_file() and digest(plan_path) == signature["files"]["plan.json"], "Changed plan.json")
    plan = json.loads(plan_path.read_bytes())
    want = expected_files(plan)
    require(set(signature["files"]) == want, f"File inventory mismatch: {sorted(set(signature['files']) ^ want)}")
    for name, expected in signature["files"].items():
        path = root / name
        require(
            path.resolve() == root.resolve() / name and path.is_file() and digest(path) == expected,
            f"Changed worker input: {name}",
        )
    base.assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    require(
        float(plan["training"].get("clock_drop_prob", 0.0)) == 0.0
        and not plan["training"].get("clock_drop_arms", []),
        "P116 requires symmetric arms with clock dropout disabled",
    )
    return plan


def load_external_panel(root, panel):
    out = {}
    for suffix, fields in EXTERNAL_PACK_FIELDS.items():
        path = root / f"{panel}_{suffix}.npz"
        with np.load(path, allow_pickle=False) as raw:
            require(set(raw.files) == fields, f"Unexpected fields in {path.name}")
            part = {}
            for key in fields:
                arr = raw[key]
                if key == "slots":
                    part[key] = torch.from_numpy(arr.astype(np.float32, copy=False))
                elif key == "valid":
                    part[key] = torch.from_numpy(arr.astype(np.bool_, copy=False))
                else:
                    part[key] = torch.from_numpy(arr.astype(np.int64, copy=False))
        out[suffix] = part
    main = dict(out["language"])
    main["late16"] = out["late16"]["slots"]
    main["valid"] = out["late16"]["valid"]
    swap = dict(out["fixed_swap_late16"])
    swap["text"] = swap["audio"]
    return main, swap


def seed_plan(plan, seed):
    cloned = copy.deepcopy(plan)
    cloned["training"]["seed"] = int(seed)
    cloned["lora"]["seed"] = int(seed)
    return cloned


def evaluate_panel_seed(model, decode_fn, panel_name, main_data, swap_data, ckpt_paths, plan, out, seed, include_commands):
    lora_cfg = plan["lora"]
    cmd_cfg = plan["command_control"]
    stops = tuple(plan["model"]["stops"])
    prefix = f"seed_{int(seed)}_{panel_name}"
    produced = []
    commands = {}

    def save_pred(arm_name, pred):
        fname = f"{prefix}_{arm_name}.npz"
        np.savez(out / fname, **pred)
        produced.append(fname)
        if "rule_tokens" in pred:
            commands[arm_name] = base.score_commands(
                decode_fn,
                pred["rule_tokens"],
                pred["rule_lengths"],
                cmd_cfg["words"],
                stops,
                cmd_cfg["strip_punctuation"],
            )
        print("predicted", fname, flush=True)

    for arm in FITTED_ARMS:
        joint = base.Joint.restore(model, lora_cfg, ckpt_paths[arm])
        with joint.adapters.connected(model):
            save_pred(
                arm,
                base.predict_condition(
                    model,
                    main_data,
                    plan,
                    bridge=joint,
                    slots=base.arm_slots(main_data, arm),
                    include_commands=include_commands,
                ),
            )
            save_pred(
                f"text_{arm}",
                base.predict_condition(
                    model,
                    main_data,
                    plan,
                    bridge=None,
                    slots=None,
                    include_commands=include_commands,
                ),
            )
            if arm == "late16":
                save_pred(
                    "fixed_swap_late16",
                    base.predict_condition(
                        model,
                        swap_data,
                        plan,
                        bridge=joint,
                        slots=swap_data["slots"],
                        include_commands=False,
                    ),
                )
        del joint
    return produced, commands


def experiment(model, decode_fn, root, plan, out):
    datasets = base.load_all_data(root, plan)
    external = {name: load_external_panel(root, name) for name in plan["external_panels"]}
    model_cfg = plan["model"]
    kinds = [block.block_type for block in model.model.layers]
    expected_block = ["linear_attention"] * 3 + ["full_attention"]
    require(
        not model.training
        and all(not p.requires_grad for p in model.parameters())
        and len(kinds) == model_cfg["blocks"]
        and kinds == expected_block * model_cfg["full"],
        "Unexpected frozen model layout or gradient state",
    )

    cmd_preflight, preflight_tokens, preflight_lengths = base.preflight_command_check(
        model, decode_fn, datasets["test"], plan
    )
    print("preflight_command", cmd_preflight["both"], cmd_preflight["clips"], round(cmd_preflight["both_rate"], 4), flush=True)

    base.configure_determinism(plan["training"]["seed"], plan["training"].get("cublas_workspace_config", ":4096:8"))
    wiring = base.smoke(model, datasets["train"], plan)
    print("wiring", round(wiring["initial"], 5), round(wiring["final"], 5), wiring["gradient_paths"], flush=True)

    base_text = {}
    cremad_text = base.predict_condition(model, datasets["test"], plan, bridge=None, slots=None, include_commands=False)
    cremad_text["rule_tokens"] = preflight_tokens
    cremad_text["rule_lengths"] = preflight_lengths
    np.savez(out / "cremad_text.npz", **cremad_text)
    base_text["cremad"] = "cremad_text.npz"
    print("predicted cremad_text.npz", flush=True)

    for panel_name, (main_data, _) in external.items():
        pred = base.predict_condition(model, main_data, plan, bridge=None, slots=None, include_commands=False)
        fname = f"{panel_name}_text.npz"
        np.savez(out / fname, **pred)
        base_text[panel_name] = fname
        print("predicted", fname, flush=True)

    seed_records = {}
    for seed in plan["seeds"]["all"]:
        s = int(seed)
        s_plan = seed_plan(plan, s)
        base.configure_determinism(s, s_plan["training"].get("cublas_workspace_config", ":4096:8"))
        ckpts = {}
        fits = {}
        reused = s in [int(x) for x in plan["seeds"]["reused"]]
        for arm in FITTED_ARMS:
            ckpt_name = f"seed_{s}_{arm}.pt"
            if reused:
                ckpts[arm] = root / ckpt_name
                fits[arm] = {"reused": True, "source_sha": digest(ckpts[arm])}
            else:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                val_trace, info = base.fit_arm(
                    model,
                    datasets["train"],
                    datasets["val"],
                    datasets["train_command"],
                    arm,
                    s_plan,
                    out / ckpt_name,
                )
                np.save(out / f"seed_{s}_{arm}_val.npy", val_trace, allow_pickle=False)
                ckpts[arm] = out / ckpt_name
                fits[arm] = info | {
                    "reused": False,
                    "seconds": time.perf_counter() - start,
                    "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                }
                print("fitted", s, arm, round(fits[arm]["seconds"], 1), "best_checkpoint", info["best_checkpoint"], flush=True)

        cremad_files, cremad_cmds = evaluate_panel_seed(
            model,
            decode_fn,
            "cremad",
            datasets["test"],
            datasets["fixed_swap_late16"],
            ckpts,
            s_plan,
            out,
            s,
            include_commands=True,
        )
        ext_files = {}
        for panel_name, (main_data, swap_data) in external.items():
            files, _ = evaluate_panel_seed(
                model,
                decode_fn,
                panel_name,
                main_data,
                swap_data,
                ckpts,
                s_plan,
                out,
                s,
                include_commands=False,
            )
            ext_files[panel_name] = files
        seed_records[str(s)] = {
            "seed": s,
            "reused": reused,
            "fits": fits,
            "cremad_files": cremad_files,
            "cremad_commands": cremad_cmds,
            "external_files": ext_files,
        }

    require(all(p.grad is None for p in model.parameters()), "Mutated backbone parameters")
    body_after = audit.model_hash(model)
    require(body_after == wiring["body"], "Frozen backbone hash changed")
    return {
        "preflight_command": cmd_preflight,
        "wiring": wiring,
        "base_text": base_text,
        "seeds": seed_records,
        "layout": kinds,
        "body_after": body_after,
    }


def run(job, study, source_sha, root, out):
    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    started = time.perf_counter()
    marker = root / "source.json"
    require(digest(marker) == source_sha, "Source manifest digest mismatch")
    signature = json.loads(marker.read_bytes())
    require(study == STUDY and signature["job"] == job, "Job or study mismatch")
    plan = verify_files(root, signature)
    device = torch.cuda.get_device_name()
    require(
        plan["runtime"]["gpu"] in device and transformers.__version__ == plan["model"]["transformers"],
        "Incompatible Colab GPU or transformers version",
    )
    out.mkdir(exist_ok=True)
    require(not any(out.iterdir()), "Expected empty output directory")
    lm, tokenizer = base.load_frozen_model_and_tokenizer(plan["model"])

    def decode_fn(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    info = {
        "job": job,
        "study": study,
        "source": source_sha,
        "plan": signature["files"]["plan.json"],
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "load_seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in lm.parameters()),
    }
    print(info, flush=True)
    completed = False
    try:
        outcome = experiment(lm, decode_fn, root, plan, out)
        completed = True
    finally:
        if not completed:
            exc_type, exc_val, _ = sys.exc_info()
            (out / "failure.json").write_text(
                json.dumps(
                    info
                    | {
                        "error": exc_type.__name__ if exc_type is not None else "UnknownError",
                        "message": str(exc_val) if exc_val is not None else "",
                        "seconds": time.perf_counter() - started,
                    },
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
    info.update(outcome)
    info["outputs"] = {p.name: digest(p) for p in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    parsed = parser.parse_args()
    run(parsed.job, parsed.study, parsed.source, Path("/content"), Path("/content/results"))
