import argparse
import json
import os
import time
from pathlib import Path

import torch

if __package__:
    from scripts import v6_tone_rollout_gpu as roll
else:
    import v6_tone_rollout_gpu as roll


parent = roll.parent
branch = roll.branch
STUDY = "tone_branch_development"
ARMS = ("branch", "rotated")
PARTS = ("dev", "initial")
PUBLIC = {
    "inputs.json",
    "settings.json",
    "context.pt",
    "branch.pt",
    "rotated.pt",
    "dev_tone.npz",
    "initial_tone.npz",
}
FILES = PUBLIC | (roll.FILES - roll.PUBLIC) | {"v6_tone_branch_gpu.py"}
ARTIFACTS = {"teacher.npz", "paths.npz"}
DEV = {
    "file": "dev_tone.npz",
    "sha": "3dde47cd3d472bf4474bdbd597f25dc10688d6b10cf968259c96b8a8caeda372",
    "shapes": {"prompts": [73, 224], "targets": [73, 4, 192]},
}


def restore(path, sha, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    result = branch.ToneBranch()
    expected = result.state_dict()
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.shape != expected[k].shape
            or not torch.isfinite(t).all()
            for k, t in state.items()
        )
    ):
        raise ValueError("Invalid branch parameters")
    result.load_state_dict(state, strict=True)
    if parent.audit.model_hash(result) != sha:
        raise ValueError("Controller identity mismatch")
    return result.to(device).eval().requires_grad_(False)


def configuration(root, signature, study):
    files = signature["files"]
    root = root.resolve()
    if (
        study != STUDY
        or signature["study"] != study
        or set(files) != FILES
        or files[Path(__file__).name] != signature["trainer"]
        or files["context.pt"] != roll.ANCHOR
        or files["settings.json"] != roll.CONFIG_SHA
        or files["dev_tone.npz"] != DEV["sha"]
        or files["initial_tone.npz"] != roll.INPUTS["initial"]["sha"]
        or any(
            (root / k).resolve() != root / k or parent.qa.digest(root / k) != v
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed blind replay manifest")
    plan = json.loads((root / "settings.json").read_bytes())
    meta = json.loads((root / "inputs.json").read_bytes())
    if (
        set(meta) != {"stops", "files", "cap", "ordinary_exclusions", "states"}
        or meta["files"] != {"dev": DEV, "initial": roll.INPUTS["initial"]}
        or set(meta["states"]) != set(ARMS)
    ):
        raise ValueError("Unexpected evaluation payload")
    states = meta.pop("states")
    meta.update(files=roll.INPUTS)
    return plan, roll.settings(plan, meta) | {"states": states}


def prepare(root, cfg, device):
    _, support = parent.initial(parent.tensors(root, roll.INPUTS["initial"]), cfg)
    dev = parent.tensors(root, DEV)
    parent.validate(dev, "dev", cfg)
    if len(dev["prompts"]) != 73 or not roll.ordinary(cfg, "cpu")[support].all():
        raise ValueError("Invalid development queries or support")
    state = torch.load(root / "context.pt", map_location="cpu", weights_only=True)
    layer = parent.restore(state, "context", cfg, device).eval().requires_grad_(False)
    controls = {arm: restore(root / (arm + ".pt"), cfg["states"][arm], device) for arm in ARMS}
    return layer, controls, dev, support


@torch.no_grad()
def correct(sites, controls):
    if tuple(controls) != ARMS:
        raise ValueError("Missing control arm")
    anchor = sites["anchor"]
    codes = torch.arange(4, device=anchor.device)[None, :, None].expand_as(anchor)
    out = {"context": anchor.double()}
    for arm, model in controls.items():
        shift = model(sites["hidden"], sites["embeddings"], codes, sites["valid"])
        out[arm] = branch.adjust_scores(
            anchor, sites["lengths"], sites["slot"], sites["logp"], shift, sites["valid"]
        )
        out[arm + "_delta"] = shift
    return out


def decide(site, head, hidden, logits, mask, codes, controls, live, tokens, step):
    actions = tokens[:16].view(4, 4)
    if ((actions != actions[:1]) & live).any():
        raise ValueError("Anchor changed before its first eligible step")
    selection = branch.first_eligible(logits[:4, None, :], mask, live[:, None], offset=step)
    active = selection.step >= 0
    if not active.any():
        return
    if (active & (selection.ids[:, 0] != actions[0])).any():
        raise ValueError("Wrong anchor token")
    record = roll.packed(head, hidden[:4], selection)
    for i, (arm, model) in enumerate(controls.items(), 1):
        shift = model(record["hidden"], record["embeddings"], codes, selection.valid)
        slot = branch.choose(selection.ids, selection.logp, shift, selection.valid)
        record[arm + "_delta"] = shift
        record[arm + "_choices"] = slot
        choice = selection.ids.gather(-1, slot[:, None]).squeeze(-1)
        actions[i].copy_(torch.where(active, choice, actions[i]))
    for name, value in record.items():
        site[name].copy_(torch.where(active.view(4, *([1] * (value.ndim - 1))), value, site[name]))


@torch.no_grad()
def greedy(model, layer, controls, prompt, support, cfg):
    if tuple(controls) != ARMS:
        raise ValueError("Missing control arm")
    head = model.get_output_embeddings()
    embedding = model.get_input_embeddings()
    device = head.weight.device
    support = support.to(device)
    mask = roll.ordinary(cfg, device)
    codes = torch.arange(4, device=device)
    prompt = prompt[prompt >= 0].to(device)
    x = embedding(prompt[None].expand(17, -1))
    stops = torch.tensor(cfg["stops"], device=device)
    done = torch.zeros(17, dtype=torch.bool, device=device)
    emitted = torch.full((17, cfg["cap"]), -1, dtype=torch.long, device=device)
    site = roll.empty_sites(head)
    for arm in ARMS:
        site[arm + "_choices"] = torch.zeros_like(codes)
        site[arm + "_delta"] = torch.zeros_like(site["logp"])
    state = None
    for step in range(cfg["cap"]):
        out = model.model(inputs_embeds=x, cache=state, use_cache=True)
        state = out.cache
        if state is None:
            raise ValueError("Missing autoregressive cache")
        h = out.last_hidden_state[:, -1]
        z = head(h).float()
        z[:16, support] += torch.cat([layer(g)[codes, codes] for g in h[:16].split(4)])
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite response logits")
        tokens = z.argmax(-1)
        if step < branch.WINDOW:
            live = ~done[:4] & (site["step"] < 0)
            decide(site, head, h, z, mask, codes, controls, live, tokens, step)
        emitted[:, step] = tokens.masked_fill(done, -1)
        done |= (tokens[:, None] == stops).any(-1)
        if done.all():
            break
        x = embedding(tokens[:, None])
    if not torch.equal(emitted[:4], emitted[12:16]):
        raise ValueError("Duplicate context trajectory changed")
    for i, name in enumerate(("context", *ARMS)):
        site[name] = emitted[i * 4 : i * 4 + 4]
    return {k: t.cpu() for k, t in site.items()}


def collect(model, layer, controls, prompts, support, cfg):
    samples = []
    for i, prompt in enumerate(prompts, 1):
        result = greedy(model, layer, controls, prompt, support, cfg)
        samples.append(result)
        if i % 5 == 0 or i == len(prompts):
            print("predictions", i, len(prompts), flush=True)
    return {k: torch.stack([row[k] for row in samples]) for k in samples[0]}


def experiment(model, cfg, root, out):
    head = parent.cache.tied(model)
    device = head.weight.device
    if tuple(head.weight.shape) != (cfg["vocab"], cfg["width"]):
        raise ValueError("Incorrect output matrix")
    layer, controls, dev, support = prepare(root, cfg, device)
    modules = {"base": model, "context": layer, **controls}
    states = {a: parent.audit.model_hash(v) for a, v in modules.items()}
    if states["base"] != roll.MODEL or any(states[a] != cfg["states"][a] for a in ARMS):
        raise ValueError("Frozen state mismatch")
    before = {a: parent.stamp(v) for a, v in modules.items()}
    fidelity = parent.cache.fidelity(
        model, dev["prompts"][0], dev["targets"][0], cfg["prefix_hidden_relative_l2"]
    )
    sites, stats = roll.teacher(model, layer, dev, support, cfg)
    corrected = correct({k: v.to(device) for k, v in sites.items()}, controls)
    roll.serialize(sites | corrected, out / "teacher.npz")
    print("teacher", stats, flush=True)
    del sites, corrected
    if device.type == "cuda":
        torch.cuda.empty_cache()
    start = parent.clock(device)
    predictions = collect(model, layer, controls, dev["prompts"], support, cfg)
    elapsed = parent.clock(device) - start
    roll.serialize(predictions, out / "paths.npz")
    if any(
        before[k] != parent.stamp(m) or states[k] != parent.audit.model_hash(m)
        for k, m in modules.items()
    ):
        raise ValueError("An intervention changed the model state")
    if {p.name for p in out.iterdir()} != ARTIFACTS:
        raise ValueError("Unexpected development outputs")
    return {
        "teacher": stats,
        "fidelity": fidelity,
        "model_sha": states["base"],
        "states": states,
        "context_sha": roll.ANCHOR,
        "unchanged": True,
        "queries": len(predictions["step"]),
        "paths": len(predictions["step"]) * 12,
        "generation_seconds": elapsed,
        "duplicate_anchor": True,
    }


def run(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import transformers

    start = time.perf_counter()
    marker = root / "source.json"
    if parent.qa.digest(marker) != source:
        raise ValueError("Unmatched source receipt")
    signature = json.loads(marker.read_bytes())
    plan, cfg = configuration(root, signature, study)
    device = torch.cuda.get_device_name()
    parent.hardware.check(signature["hardware"], device, torch.cuda.is_bf16_supported())
    if "T4" not in device or transformers.__version__ != plan["backbone"]["transformers"]:
        raise ValueError("Unmatched decoder environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Prior intervention outputs")
    model = parent.qa.load_model(plan["backbone"], signature)
    info = {
        "job": job,
        "study": study,
        "source": source,
        "plan": signature["design"],
        "inputs": signature["files"]["inputs.json"],
        "hardware": signature["hardware"],
        "device": device,
        "load_seconds": time.perf_counter() - start,
        "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    info.update(experiment(model, cfg, root, out))
    info["outputs"] = {p.name: parent.qa.digest(p) for p in sorted(out.iterdir())}
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["seconds"] = time.perf_counter() - start
    (out / "complete.json").write_text(
        json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("complete", job, round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
