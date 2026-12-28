import argparse
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_action_gpu as base
    from scripts.v6_reply_reduction import model_hash
else:
    import v6_action_gpu as base
    from v6_reply_reduction import model_hash


def settings(plan, manifest):
    return (
        plan["training"]
        | plan["decoding"]
        | {"pad": plan["frozen"]["pad"], "stop": manifest["stops"][0]}
    )


def comparison(old, new, protocol):
    maximum = protocol["guards"]["cross_process_base"]["max_abs_per_sequence"]
    if (
        old.shape != new.shape
        or old.ndim != 2
        or not len(old)
        or old.shape[1] != 3
        or any(
            t.dtype != torch.float32 or not torch.isfinite(t).all() or (t[:, :2] > 0).any()
            for t in (old, new)
        )
    ):
        raise ValueError("Invalid validation scores")
    largest = float((old - new).abs().max())
    if (
        largest > maximum
        or not torch.equal(old[:, 2], new[:, 2])
        or not torch.equal((old[:, 0] - old[:, 1]).sign(), (new[:, 0] - new[:, 1]).sign())
    ):
        raise ValueError("Changed likelihood, margin, or ranking after restoration")
    return {
        "max_diff": largest,
        "bitwise": torch.equal(old.view(torch.int32), new.view(torch.int32)),
    }


def ce_check(values, reference, beta, protocol):
    observed = base.metrics(values, beta)
    limit = protocol["guards"]["cross_process_ce"]["max_ce_objective_abs"]
    if reference.keys() != observed.keys() or not all(
        abs(val - reference[key]) <= (limit if key in {"positive_ce", "softplus"} else 0)
        for key, val in observed.items()
    ):
        raise ValueError("Original last epoch disagrees with restored checkpoint")
    return observed


@contextmanager
def deterministic(active):
    original = torch.are_deterministic_algorithms_enabled()
    warnings = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(active, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(original, warn_only=warnings)


def experiment(model, plan, manifest, root, out, protocol, prior):
    cfg = settings(plan, manifest)
    if ["base", "ce", *protocol["fits"]] != plan["generation"]:
        raise ValueError("Unexpected continuation arms")
    path = root / "recovered"
    for key in ("ce.pt", "base_dev.npy"):
        if base.qa.digest(path / key) != prior["assets"][key]:
            raise ValueError("Changed checkpoint or validation file")
    saved = torch.from_numpy(np.load(path / "base_dev.npy", allow_pickle=False))
    if list(saved.shape) != protocol["guards"]["cross_process_base"]["shape"]:
        raise ValueError("Incomplete baseline")
    train, dev = [base.read(root, key, manifest, plan) for key in ("train", "dev")]
    torch.manual_seed(cfg["seed"])
    weights = {}
    expected = model_hash(model)

    def verify(label, reference=None):
        value = model_hash(model)
        if (
            label in weights
            or expected != value
            or getattr(model, "_reply_adapters_connected", False)
            or any(p.grad is not None or p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Changed frozen language parameters")
        if reference is not None:
            current = base.evaluate(model, dev, cfg)
            if not comparison(reference, current, protocol)["bitwise"]:
                raise ValueError("Nondeterministic development replay after " + label)
        weights[label] = value

    verify("initial")
    with deterministic(False):
        legacy = torch.stack([base.evaluate(model, dev, cfg) for _ in range(2)])
        drift = [comparison(saved, values, protocol) for values in legacy]
    np.save(out / "legacy_dev.npy", legacy.numpy(), allow_pickle=False)
    verify("legacy")
    print("legacy", drift, flush=True)
    arms = {}
    generated = {}
    with deterministic(True):
        control = base.evaluate(model, dev, cfg)
        relative = comparison(saved, control, protocol)
        verify("before_wiring", control)
        wiring = base.smoke(model, train, cfg, plan)
        verify("after_wiring", control)
        np.save(out / "base_dev.npy", control.numpy(), allow_pickle=False)
        shutil.copyfile(path / "ce.pt", out / "ce.pt")
        if base.qa.digest(out / "ce.pt") != prior["assets"]["ce.pt"]:
            raise ValueError("Corrupt copy of checkpoint")
        ce = base.restore(model, plan, out / "ce.pt")
        with ce.connected(model):
            predictions = base.evaluate(model, dev, cfg)
            if not comparison(predictions, base.evaluate(model, dev, cfg), protocol)["bitwise"]:
                raise ValueError("Inconsistent restored checkpoint")
        verify("after_ce", control)
        history = prior["ce_history"]
        current = ce_check(predictions, history[-1]["dev"], cfg["beta"], protocol)
        arms["ce"] = {"from_history": history, "validation": [current], "retrained": False}
        np.save(out / "ce_dev.npy", predictions.numpy(), allow_pickle=False)
        del ce
        print("preserved", current, "baseline", relative, flush=True)
        for key in protocol["fits"]:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            result = base.fit(model, train, dev, key, cfg, plan, out, control)
            verify("after_" + key, control)
            arms[key] = result | {
                "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
            }
        held = base.read(root, "stress", manifest, plan)
        for name in plan["generation"]:
            args = (model, held, cfg, plan["contexts"], manifest["stops"], out / (name + ".npz"))
            if name == "base":
                generated[name] = base.predict(*args)
            else:
                adapter = base.restore(model, plan, out / (name + ".pt"))
                with adapter.connected(model):
                    generated[name] = base.predict(*args)
                del adapter
            verify("generated_" + name, control)
            print("generated", name, generated[name], flush=True)
        verify("final", control)
    return {
        "integrity": {"weights": weights, "legacy": drift, "base": relative},
        "wiring": wiring,
        "base": base.metrics(control, cfg["beta"]),
        "arms": arms,
        "generated": generated,
    }


def run(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    import transformers

    start = time.perf_counter()
    marker = root / "source.json"
    signature = json.loads(marker.read_bytes())
    files = signature["files"]
    if (
        study != "action_continue"
        or signature["study"] != study
        or base.qa.digest(marker) != source
        or signature["trainer"] != files["v6_action_continue_gpu.py"]
        or torch.cuda.is_initialized()
    ):
        raise ValueError("Invalid continuation setup or CUDA already initialized")
    for key, sha in files.items():
        if Path(key).is_absolute() or ".." in Path(key).parts or base.qa.digest(root / key) != sha:
            raise ValueError("Unexpected model dependency")
    manifest, plan, prior, protocol = [
        json.loads((root / name).read_bytes())
        for name in ("inputs.json", "plan.json", "failure.json", "continuation.json")
    ]
    device = torch.cuda.get_device_name()
    if (
        manifest["design"] != files["plan.json"]
        or protocol["frozen_plan"] != files["plan.json"]
        or prior["job"] != protocol["failed_job"]
        or plan["accelerator"] not in device
        or plan["frozen"]["transformers"] != transformers.__version__
        or plan["frozen"]["weights"] != "float16"
        or any(files[k] != v for k, v in prior["setup"]["files"].items())
    ):
        raise ValueError("Mismatched plan, source, runtime or failed run")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty output folder")
    info = {
        "job": job,
        "study": study,
        "source": source,
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "design": manifest["design"],
        "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "parent": prior["job"],
    }
    print(info, flush=True)
    model = base.qa.load_model(plan["frozen"], manifest)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    info["load_seconds"] = time.perf_counter() - start
    info.update(experiment(model, plan, manifest, root, out, protocol, prior))
    info["outputs"] = {p.name: base.qa.digest(p) for p in sorted(out.iterdir())}
    info["seconds"] = time.perf_counter() - start
    if info["seconds"] > plan["wall_bound"]:
        raise TimeoutError("Exceeded continuation budget")
    (out / "complete.json").write_text(
        json.dumps(info, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    print("complete", job, round(info["seconds"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for option in ("job", "study", "source"):
        cli.add_argument("--" + option, required=True)
    args = cli.parse_args()
    run(args.job, args.study, args.source, Path.cwd(), Path.cwd() / "results")
