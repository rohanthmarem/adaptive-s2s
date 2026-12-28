import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.reply_lora import ReplyAdapters
from inkling_duplex.word_bridge import StressBridge, loss, scores

ALIASES = {
    "plan.json",
    "inputs.json",
    "train.npz",
    "dev.npz",
    "v6_scope_gpu.py",
    "inkling_duplex/reply_lora.py",
    "inkling_duplex/word_bridge.py",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(data, count, cfg):
    if set(data) != {"ids", "cues", "labels"}:
        raise ValueError("Unregistered training fields")
    ids, x, y = data["ids"], data["cues"], data["labels"]
    if (
        ids.ndim != 3
        or ids.shape[:2] != (count, 12)
        or not count
        or not 0 < ids.shape[2] <= cfg["maximum"]
        or ids.dtype != np.int32
        or x.shape != (count, 12, 5)
        or x.dtype != np.float32
        or y.shape != (count, 12)
        or y.dtype != np.int64
        or ids.min() < 0
        or not np.isfinite(x).all()
        or np.abs(x).max() > 6
        or not np.array_equal(ids[:, ::2], ids[:, 1::2])
        or not np.all(x == np.tile(x[:, :2], (1, 6, 1)))
        or not np.all(np.any(x[:, 0] != x[:, 1], axis=1))
        or not np.all(np.sort(y, axis=1) == np.repeat([0, 1, 2], 4))
        or not np.all(y[:, 0:8:2] != y[:, 1:8:2])
        or not np.all(y[:, 8::2] == y[:, 9::2])
    ):
        raise ValueError("Invalid paired speech curriculum")
    a, mid, b = (ids == i for i in cfg["audio_start_pad_end"])
    pad = ids == cfg["pad"]
    if (
        mid[..., 0].any()
        or mid[..., -1].any()
        or not np.all(mid.sum(-1) == 5)
        or not np.array_equal(a, np.roll(mid, -1, -1))
        or not np.array_equal(b, np.roll(mid, 1, -1))
        or pad[..., 0].any()
        or (pad[..., :-1] & ~pad[..., 1:]).any()
    ):
        raise ValueError("Invalid word token alignment")


def read(root, source, study):
    path = root / "source.json"
    if digest(path) != source:
        raise ValueError("Changed deployment manifest")
    signed = json.loads(path.read_bytes())
    files = signed["files"]
    if (
        set(files) != ALIASES
        or signed["study"] != study
        or study != "scope"
        or signed["trainer"] != files["v6_scope_gpu.py"]
        or digest(Path(__file__)) != signed["trainer"]
        or any(digest(root / k) != expected for k, expected in files.items())
    ):
        raise ValueError("Changed deployment inputs")
    plan = json.loads((root / "plan.json").read_bytes())
    meta = json.loads((root / "inputs.json").read_bytes())
    if (
        meta["plan"] != files["plan.json"]
        or meta["tokenizer"] != plan["tokenizer"]
        or any(files[f"{k}.npz"] != meta["splits"][k]["digest"] for k in ("train", "dev"))
        or any(files[k] != plan["pins"]["src/" + k] for k in files if "/" in k)
    ):
        raise ValueError("Unexpected data or bridge signature")
    data = {}
    for part in ("train", "dev"):
        with np.load(root / f"{part}.npz", allow_pickle=False) as archive:
            data[part] = dict(archive)
        validate(data[part], plan["synthesis"][part], plan["frozen"])
    return plan, data


def batch(data, idx, arm, device):
    if arm not in ("salience", "text"):
        raise ValueError("Unknown training arm")
    ids, cues, labels = (
        torch.as_tensor(data[k][idx], device=device).flatten(0, 1)
        for k in ("ids", "cues", "labels")
    )
    return ids.long(), cues if arm == "salience" else torch.zeros_like(cues), labels


@torch.no_grad()
def evaluate(model, project, data, plan, arm):
    project.eval()
    device = next(project.parameters()).device
    choices = torch.tensor(plan["frozen"]["choices"], device=device)
    arrays = {"loss": [], "greedy": [], "choices": []}
    for group in range(len(data["ids"])):
        ids, cues, y = batch(data, [group], arm, device)
        full = scores(model, ids, project, cues)
        arrays["loss"].append(F.cross_entropy(full, choices[y], reduction="none").cpu().numpy())
        arrays["greedy"].append(full.argmax(1).cpu().numpy())
        arrays["choices"].append(full[:, choices].cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in arrays.items()}


def create(model, plan):
    adapter = ReplyAdapters(model, plan["train"])
    bridge = StressBridge(plan["frozen"]).to(next(model.parameters()).device)
    return adapter, bridge


def restore(model, path, plan, arm):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["arm"] != arm or arm not in plan["train"]["arms"] or state["cfg"] != plan["frozen"]:
        raise ValueError("Different word bridge settings")
    adapter, bridge = create(model, plan)
    adapter.load_export(state["adapter"])
    current = bridge.state_dict()
    weights = state["bridge"]
    if current.keys() != weights.keys() or any(
        v.dtype != torch.float32 or v.shape != current[k].shape or not torch.isfinite(v).all()
        for k, v in weights.items()
    ):
        raise ValueError("Invalid stress bridge export")
    bridge.load_state_dict(weights, strict=True)
    return adapter.eval(), bridge.eval()


class ProjectionActivity:
    def __init__(self, adapter):
        self.adapter = adapter
        self.counts = np.zeros(len(adapter.names), dtype=np.int64)
        self.last = 0

    def record(self):
        branches = self.adapter.branches
        if any(branch.a.grad is None or branch.b.grad is None for branch in branches):
            raise ValueError("Disconnected projection")
        checks = (
            torch.stack(
                [
                    torch.stack(
                        (
                            torch.isfinite(branch.a.grad).all(),
                            torch.isfinite(branch.b.grad).all(),
                            branch.b.grad.ne(0).any(),
                        )
                    )
                    for branch in branches
                ]
            )
            .cpu()
            .numpy()
        )
        if not checks[:, :2].all():
            raise ValueError("Invalid projection gradient")
        hits = checks[:, 2]
        self.counts += hits
        self.last = int(hits.sum())

    def result(self):
        if not self.counts.all():
            silent = [
                name for name, n in zip(self.adapter.names, self.counts, strict=True) if not n
            ]
            raise ValueError(f"Silent projections throughout epoch {silent}")
        return {"minimum": int(self.counts.min()), "last": self.last}


def train_epoch(model, train, arm, plan, adapter, project, opt, epoch):
    cfg = plan["train"]
    device = next(project.parameters()).device
    choice = torch.tensor(plan["frozen"]["choices"], device=device)
    order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(train["ids"]))
    project.train()
    activity = ProjectionActivity(adapter)
    total = 0.0
    for start in range(0, len(order), cfg["batch_groups"]):
        groups = order[start : start + cfg["batch_groups"]]
        opt.zero_grad(set_to_none=True)
        for group in groups:
            ids, cues, y = batch(train, [group], arm, device)
            full = scores(model, ids, project, cues)
            value = loss(full, y, choice, cfg["assignment_weight"])
            (value / len(groups)).backward()
            total += float(value.detach())
        activity.record()
        torch.nn.utils.clip_grad_norm_(
            [*adapter.parameters(), *project.parameters()], cfg["clip"], error_if_nonfinite=True
        )
        opt.step()
    return total / len(order), activity.result()


def fit(model, train, dev, plan, arm, path):
    if path.exists() or arm not in plan["train"]["arms"]:
        raise ValueError("Unknown or previously completed training arm")
    cfg = plan["train"]
    if cfg["micro_groups"] != 1 or len(train["ids"]) % cfg["batch_groups"]:
        raise ValueError("Unexpected group schedule")
    projectors, bridge = create(model, plan)
    opt = torch.optim.AdamW(
        [
            {"params": bridge.parameters(), "lr": cfg["bridge_lr"]},
            {"params": projectors.parameters(), "lr": cfg["lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    training = []
    participation = []
    dev_losses = []
    best = None
    with projectors.connected(model):
        for epoch in range(cfg["epochs"]):
            risk, activity = train_epoch(model, train, arm, plan, projectors, bridge, opt, epoch)
            participation.append(activity)
            validation = evaluate(model, bridge, dev, plan, arm)
            ce = float(validation["loss"].mean(dtype=np.float64))
            if not np.isfinite([ce, risk]).all():
                raise FloatingPointError("Nonfinite fitting risk")
            if best is None or ce < dev_losses[best]:
                best = epoch
                selected = validation
                state = {
                    "arm": arm,
                    "cfg": plan["frozen"],
                    "adapter": projectors.export(),
                    "bridge": {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()},
                }
            training.append(risk)
            dev_losses.append(ce)
            print(arm, epoch + 1, round(risk, 6), round(ce, 6), activity, flush=True)
    with path.open("xb") as stream:
        torch.save(state, stream)
    replica, reader = restore(model, path, plan, arm)
    with replica.connected(model):
        replay = evaluate(model, reader, dev, plan, arm)
    error = float(np.abs(replay["choices"] - selected["choices"]).max())
    if (
        not np.array_equal(replay["greedy"], selected["greedy"])
        or error > 0.0001
        or not np.array_equal(replay["choices"].argmax(1), selected["choices"].argmax(1))
        or not np.allclose(replay["loss"], selected["loss"], rtol=0, atol=0.0001)
    ):
        raise ValueError("Changed development readout after reload")
    y = dev["labels"].ravel()
    tokens = np.asarray(plan["frozen"]["choices"])
    return {
        "epoch": best + 1,
        "train_loss": training,
        "dev_loss": dev_losses,
        "steps": cfg["epochs"] * len(train["ids"]) // cfg["batch_groups"],
        "coverage": len(projectors.names),
        "activity": participation,
        "reload_error": error,
        "greedy_correct": int(np.count_nonzero(selected["greedy"] == tokens[y])),
        "choice_correct": int(np.count_nonzero(selected["choices"].argmax(1) == y)),
        "invalid": int((~np.isin(selected["greedy"], tokens)).sum()),
    }


def language(plan, local=False):
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    cfg = plan["frozen"]
    root = Path(
        snapshot_download(
            cfg["model"],
            revision=cfg["revision"],
            local_files_only=local,
            allow_patterns=[
                "*.safetensors",
                "model.safetensors.index.json",
                "config.json",
                "generation_config.json",
            ],
        )
    )
    if (
        root.name != cfg["revision"]
        or digest(root / "config.json") != plan["tokenizer"]["config.json"]
    ):
        raise ValueError("Incompatible model configuration or revision")
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32 if local else torch.float16,
        output_loading_info=True,
    )
    if (
        loading["missing_keys"]
        or loading["mismatched_keys"]
        or len(model.model.layers) != 24
        or model.get_input_embeddings().weight.size(1) != cfg["embedding_dimension"]
    ):
        raise ValueError("Incomplete language model")
    model = model.eval().requires_grad_(False)
    return model if local else model.cuda()


def run(job, study, root, out, source):
    import transformers

    started = time.perf_counter()
    plan, data = read(root, source, study)
    cfg = plan["train"]
    device = torch.cuda.get_device_name()
    if (
        cfg["hardware"] not in device.split()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != cfg["workspace"]
        or transformers.__version__ != plan["frozen"]["transformers"]
    ):
        raise ValueError("Invalid T4 training environment")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty result folder")
    model = language(plan)
    info = {
        "job": job,
        "study": study,
        "plan": digest(root / "plan.json"),
        "source": source,
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "arms": {},
    }
    print(info, flush=True)
    for arm in cfg["arms"]:
        info["arms"][arm] = fit(model, data["train"], data["dev"], plan, arm, out / f"{arm}.pt")
        print("complete", arm, info["arms"][arm], flush=True)
    info["outputs"] = {p.name: digest(p) for p in sorted(out.iterdir())}
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["seconds"] = time.perf_counter() - started
    (out / "complete.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"]), flush=True)


def execute_worker(cmd):
    env = os.environ | {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
        code = child.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--study", choices=["scope"], required=True)
    cli.add_argument("--source", required=True)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.worker:
        run(args.job, args.study, Path("/content"), Path("/content/results"), args.source)
    else:
        execute_worker([sys.executable, "-u", __file__, *sys.argv[1:], "--worker"])
