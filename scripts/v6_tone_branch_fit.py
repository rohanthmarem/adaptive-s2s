import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import tone_branch as branch
from scripts import v6_prosem as ps
from scripts import v6_reply_reduction as audit
from scripts import v6_tone_branch_data as training
from scripts import v6_tone_rollout_gpu as rollout

DESIGN = ps.RESULTS / "tone_branch_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
OUT = DESIGN.with_name("tone_branch_fit.json")
ARMS = ("branch", "rotated")
FILES = (
    DESIGN,
    Path("src/inkling_duplex/tone_branch.py"),
    Path("scripts/v6_tone_branch_fit.py"),
    Path("scripts/v6_tone_branch_data.py"),
    Path("scripts/v6_translate_metrics.py"),
    Path("scripts/v6_reply_reduction.py"),
    Path("scripts/v6_tone_rollout_gpu.py"),
    Path("scripts/v6_reply_data.py"),
    Path("scripts/v6_prosem_qwen_data.py"),
    Path("scripts/run_v6_tone_rollout.py"),
)


def policy(plan):
    protocol = plan["training"]
    if (
        protocol["steps"] != branch.STEPS
        or protocol["seed"] != branch.SEED
        or protocol["train_only"] is not True
        or protocol["validation_selection"] is not False
        or protocol["smoke"]["steps"] != 8
        or plan["population"]["train"] != 271
        or plan["controller"]["parameters"] != 16416
    ):
        raise ValueError("Changed training design")


def token_mask(vocab, cfg):
    added = {i for i, token in vocab.added_tokens_decoder.items() if token.special}
    masked = set(vocab.all_special_ids) | added | set(cfg["stops"])
    expected = rollout.ordinary(cfg, "cpu")
    ids = sorted(masked)
    if not set(cfg["stops"]).issubset(cfg["ordinary_exclusions"]) or not torch.equal(
        expected, rollout.ordinary(cfg | {"ordinary_exclusions": ids}, "cpu")
    ):
        raise ValueError("Tokenizer and training exclusions differ")
    return expected


def training_data(record, teacher, paths, targets, decode, stops, ordinary):
    batch, stats = training.build(teacher, paths, targets, decode, stops, ordinary)
    ids = paths["generated"][paths["valid"]]
    n = len(batch.anchor)
    tt = {
        "queries": n,
        "tokens": int(teacher["lengths"].sum()),
        "positions_checked": 4 * int(teacher["lengths"].clip(max=branch.WINDOW).sum()),
        "opportunities": stats["teacher"]["eligible"],
    }
    rr = {
        "queries": n,
        "opportunities": stats["rollout"]["eligible"],
        "paths": len(ids),
        "altered": stats["rollout"]["alternatives"],
        "generated_tokens": int((ids >= 0).sum()),
        "empty": int(np.isin(ids[:, 0], stops).sum()),
        "at_cap": int((~np.isin(ids, stops).any(-1)).sum()),
    }
    for kind, counts in (("teacher", tt), ("rollouts", rr)):
        for k, v in counts.items():
            if type(record[kind][k]) is not int or record[kind][k] != v:
                raise ValueError(f"Changed {kind} {k} count")
    return batch, stats


def accepted(run, steps):
    first, last = run["initial"], run["final"]
    json.dumps(run, allow_nan=False)
    before = first["loss"]
    if (
        steps != run["steps"]
        or steps != len(run["trace"])
        or first["nll_excess"] != 0
        or first["nll"] != first["anchor_nll"]
        or last["anchor_nll"] != first["nll"]
        or last["nll"] > first["nll"]
        or run["max_nll_excess"] > 0
    ):
        raise ValueError("Inconsistent training budget or feasibility")
    for row in run["trace"]:
        if (
            row["nll_excess"] > 0
            or row["loss"] > before
            or not 0 <= row["scale"] <= 0.05
            or (row["scale"] == 0 and (row["backtracked"] or row["loss"] != before))
        ):
            raise ValueError("Infeasible branch step")
        before = row["loss"]
    used = sum(row["scale"] > 0 for row in run["trace"])
    if (
        used != run["accepted"]
        or steps - used != run["blocked"]
        or last["loss"] != before
        or sum(row["backtracked"] for row in run["trace"]) != run["backtracked"]
        or run["trace"][-1]["nll_excess"] != last["nll_excess"]
        or max(t["nll_excess"] for t in run["trace"]) != run["max_nll_excess"]
    ):
        raise ValueError("Incomplete training trace")


def fingerprint(data):
    tensors = (*data.teacher, data.anchor, data.lengths, data.slot, *data.rollout, data.chrf)
    return audit.hash_tensors((str(i), t) for i, t in enumerate(tensors))


def solve(data):
    def audit_inputs():
        if fingerprint(data) != prior:
            raise ValueError("Frozen training inputs changed")

    prior = fingerprint(data)
    smoke = branch.smoke(data)
    accepted(smoke, 8)
    audit_inputs()
    initial = branch.ToneBranch()
    models = {"initial": initial}
    start = audit.model_hash(initial)
    report = {
        "initial": start,
        "parameters": sum(p.numel() for p in initial.parameters()),
        "smoke": smoke,
        "arms": {},
        "input_state": prior,
    }
    if report["parameters"] != PLAN["controller"]["parameters"]:
        raise ValueError("Controller width changed")
    for arm in ARMS:
        layer = branch.ToneBranch()
        if audit.model_hash(layer) != start:
            raise ValueError("Unmatched initial states")
        outcome = branch.fit(layer, data, rotate=arm == "rotated")
        accepted(outcome, branch.STEPS)
        audit_inputs()
        models[arm] = layer
        report["arms"][arm] = outcome | {"start": start, "state": audit.model_hash(layer)}
    return models, report


def checkpoint(path, model, *, verify):
    if path.is_symlink():
        raise ValueError("Unexpected checkpoint symlink")
    if not verify:
        with path.open("xb") as f:
            torch.save(model.state_dict(), f)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if (
        not isinstance(restored, dict)
        or restored.keys() != expected.keys()
        or any(
            not isinstance(restored[k], torch.Tensor)
            or restored[k].dtype != v.dtype
            or not torch.equal(restored[k], v)
            for k, v in expected.items()
        )
    ):
        raise ValueError("Branch checkpoint changed")
    return {
        "sha256": ps.digest(path),
        "bytes": path.stat().st_size,
        "state": audit.model_hash(model),
    }


def compare(frozen, replay):
    required = {k: v for k, v in frozen.items() if k != "runtime"}
    if json.dumps(required, sort_keys=True, allow_nan=False) != json.dumps(
        replay, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Reconstructed training record changed")


def load_frozen(run, record):
    from scripts import run_v6_tone_rollout as job
    from scripts import v6_reply_data as language

    root = job.folder(run)
    receipt = json.loads(job.INPUTS.read_bytes())
    vocab_dir = Path("out/encoder_v6/qwen/0.8B") / job.CFG["hardware"]["model"]["revision"]
    exclude = job.excluded(json.loads((vocab_dir / "tokenizer_config.json").read_bytes()))
    cfg = rollout.settings(*job.fields(json.loads(job.BASE.read_bytes()), receipt, exclude))
    render, _, markers = language.tokenizer()
    vocab = render.args[0]
    if list(markers) != cfg["stops"] or language.qd.vocabulary_pins() != receipt["tokenizer"]:
        raise ValueError("Changed tokenizer")

    def decode(seq):
        return vocab.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    train = rollout.parent.tensors(job.ROOT, rollout.INPUTS["train"])
    rollout.parent.validate(train, "train", cfg)
    if len(train["targets"]) != PLAN["population"]["train"]:
        raise ValueError("Changed training sample")
    entries = [
        rollout.parent.qa.verified(root / k, record["outputs"][k])
        for k in ("teacher.npz", "paths.npz")
    ]
    return training_data(
        record, *entries, train["targets"].numpy(), decode, cfg["stops"], token_mask(vocab, cfg)
    )


def train(run, *, verify):
    from scripts import run_v6_tone_rollout as job

    start = time.monotonic()
    policy(PLAN)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pins = {str(p): ps.committed(p) for p in FILES}
    if verify:
        ps.committed(OUT)
        saved = json.loads(OUT.read_bytes())
        if saved["collection"] != run or saved["sources"] != pins:
            raise ValueError("Mismatched fit registration")
    elif OUT.exists():
        raise FileExistsError(OUT)
    directory = job.folder(run) / "fit"
    if not verify and directory.exists():
        raise FileExistsError(directory)
    source = job.outputs(run)
    batch, stats = load_frozen(run, source)
    models, report = solve(batch)
    proof = {
        "study": "tone_branch_fit",
        "collection": run,
        "sources": pins,
        "worker": source,
        "worker_sha256": ps.digest(job.folder(run) / "complete.json"),
        "input_summary": stats,
        "training": report,
        "development_accessed": False,
        "promote": False,
        "implementation": {
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": sys.version,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
    }
    if not verify:
        directory.mkdir()
    if directory.is_symlink():
        raise ValueError("Unexpected fit directory")
    proof["checkpoints"] = {
        k: checkpoint(directory / (k + ".pt"), v, verify=verify) for k, v in models.items()
    }
    if {p.name for p in directory.iterdir()} != {k + ".pt" for k in models}:
        raise ValueError("Unexpected checkpoint file")
    if verify:
        compare(saved, proof)
    else:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        runtime = {
            "peak_bytes": int(usage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024),
            "seconds": time.monotonic() - start,
        }
        ps.write_json(OUT, proof | {"runtime": runtime})
    print(
        "verified" if verify else "fit",
        run,
        stats["queries"],
        {k: v["accepted"] for k, v in report["arms"].items()},
        ps.digest(OUT),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "verify"))
    parser.add_argument("job")
    args = parser.parse_args()
    train(args.job, verify=args.mode == "verify")
