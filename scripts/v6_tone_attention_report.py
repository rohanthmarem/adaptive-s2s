import argparse
import json
import math
import tempfile
from pathlib import Path

from scripts import run_v6_tone_attention as job

ARTIFACTS = {*(arm + ".pt" for arm in job.MODELS), *(arm + ".npz" for arm in job.OUTPUTS)}
RESULT = job.PLAN.with_name("tone_attention_validation.json")
SOURCES = [
    Path(p)
    for p in (
        "scripts/v6_tone_attention_report.py",
        "scripts/v6_tone_attention_metrics.py",
        "scripts/v6_tone_metrics.py",
        "scripts/v6_quartet_contrasts.py",
        "scripts/v6_reply_data.py",
        "scripts/v6_translate_metrics.py",
        "scripts/v6_tone_report.py",
    )
]


def gate(result, rule, replay):
    panel = result["metrics"]["window"]["paired"]
    changes = result["diagnostics"]["paired"]["readout"]
    shuffled = panel["shuffled"]["both"]
    checks = {
        "zero_replayed": replay,
        "secondary_available": result["metrics"]["secondary_available"],
        "shuffled_margin": shuffled["context_only"] - shuffled["control_only"]
        >= rule["net_wins_vs_shuffled_min"],
        "lexical_stop": changes["lexical_stop"]["delta"]
        >= rule["lexical_stop_delta_vs_readout_min"],
        "trigram_repetition": changes["trigram_repetition"]["delta"]
        <= rule["trigram_repetition_delta_vs_readout_max"],
    }
    for control in rule["lower_95_positive_vs"]:
        checks["lower_positive_" + control] = panel[control]["both"]["low"] > 0
    return {"passed": all(checks.values()), "checks": checks}


def epochs(item):
    log = item["epochs"]
    if len(log) != 3 or not 0 < item["seconds"] < math.inf:
        raise ValueError("Invalid training coverage")
    for k in ("grad_norm", "loss", "nll", "stop_nll"):
        if any(not 0 < r[k] < math.inf for r in log) or not math.isclose(
            math.fsum(r[k] for r in log) / len(log), item[k]
        ):
            raise ValueError("Invalid epoch totals")


def proof(data, run, head, source, fingerprint, tokens):
    measured = data["validation"]
    training = data["training"]
    times = measured["times"]
    work = [t["seconds"] for t in training.values()] + list(times.values())
    if (
        data["job"] != run
        or data["study"] != job.STUDY
        or data["hardware"] != head["hardware"]
        or data["source"] != source
        or data["plan"] != head["design"]
        or data["model_sha"] != fingerprint
        or data["unchanged"] is not True
        or data["transformers"] != job.VERSION
        or "T4" not in data["device"]
        or not data["torch"]
        or not 0 < data["peak_bytes"] <= 16 * 2**30
        or set(data["outputs"]) != ARTIFACTS
        or set(training) != set(job.MODELS)
        or measured["tokens"] != tokens
        or measured["replay"] is not True
        or set(times) != {"token_logp", "generated"}
        or not all(0 < x < math.inf for x in work)
        or not math.fsum(work) <= data["seconds"] <= job.TIMEOUT
    ):
        raise ValueError("Unmatched attention experiment")


def verify_state(state, arm, row, seed):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = {}
    for i in (19, 23):
        for p, width, size in (("v_proj", 1024, 512), ("o_proj", 2048, 1024)):
            name = f"projections.{i}_{p}."
            initial[name + "A"] = torch.randn(4, width, generator=generator) / math.sqrt(width)
            initial[name + "B"] = torch.zeros(size, 4)
            initial[name + "G"] = torch.randn(4, 4, generator=generator) * 0.02
    if set(state) != set(initial):
        raise ValueError("Missing attention parameters")
    movement = dict.fromkeys(("A", "B", "G"), 0.0)
    for k, source in initial.items():
        value = state[k]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != source.shape
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Malformed adapter")
        movement[k[-1]] += float((value.double() - source).square().sum())
    if any(
        not math.isclose(math.sqrt(v), row["movement"][k], abs_tol=1e-9)
        for k, v in movement.items()
    ) or ((arm == "shared") != (movement["G"] == 0)):
        raise ValueError("Weights disagree with reported update")


def checked(run):
    import numpy as np
    import torch

    from scripts import v6_tone_report as baseline
    from scripts.v6_prosem import committed, digest

    folder = job.folder(run)
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != ARTIFACTS | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Incomplete attention results")
    with tempfile.TemporaryDirectory() as root:
        _, head = job.signature(Path(root))
    if json.loads((folder / "source.json").read_bytes()) != head:
        raise ValueError("Attention provenance changed")
    data = json.loads((folder / "complete.json").read_bytes())
    if data["outputs"] != {name: digest(folder / name) for name in ARTIFACTS}:
        raise ValueError("Changed worker files")
    plan = json.loads(job.PLAN.read_bytes())
    old = json.loads(baseline.job.PRED.read_bytes())
    old_replay, original = baseline.checked(old["job"])
    if old != old_replay:
        raise ValueError("Baseline failed replay")
    targets, ref_logp, ref_generation = original
    train = baseline.worker.qa.verified(
        baseline.data.path("train"), head["files"]["train_tone.npz"]
    )
    n = int((train["targets"] >= 0).sum())
    for name in job.MODELS:
        row = data["training"][name]
        job.check_fit(row, name, n)
        epochs(row)
        state = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        verify_state(state, name, row, plan["training"]["seed"])
    tokens = 0
    scores = {"readout": ref_logp["context"]}
    generations = {"readout": ref_generation["context"]}
    for name in job.OUTPUTS:
        filename = name + ".npz"
        pack = baseline.worker.qa.verified(folder / filename, data["outputs"][filename])
        tokens += baseline.panel(
            pack, targets, "zero" if name == "zero" else "context", plan["dev"]["stops"], 248320
        )
        scores[name] = pack["token_logp"]
        generations[name] = pack["generated"]
    if not (generations["shared"] == generations["shared"][:, :1]).all():
        raise ValueError("Uncontrolled path differs across cues")
    proof(data, run, head, digest(folder / "source.json"), baseline.job.REFERENCE, tokens)
    changed = int(np.any(generations["zero"][:, 0] != ref_generation["zero"][:, 0], -1).sum())
    record = {
        "job": run,
        "source": {str(p): committed(p) for p in SOURCES},
        "baseline": committed(baseline.job.PRED),
        "plan": committed(job.PLAN),
        "scope": plan["scope"],
        "attribution": plan["attribution"],
        "worker": data,
        "zero_changed": changed,
        "zero_match": changed == 0,
        "zero_teacher_max": float(np.abs(scores["zero"] - ref_logp["zero"]).max()),
        "shared_teacher_max": float(np.abs(scores["shared"] - scores["shared"][:, :1]).max()),
    }
    return record, (targets, scores, generations)


def score():
    from scripts import v6_reply_data as language
    from scripts import v6_tone_attention_metrics as metrics
    from scripts import v6_tone_report as baseline
    from scripts.v6_prosem import committed

    link = committed(job.PRED)
    sealed = json.loads(job.PRED.read_bytes())
    replay, raw = checked(sealed["job"])
    if replay != sealed:
        raise ValueError("Expected locked predictions")
    logp, generated, targets, groups, stops = baseline.alignment(raw)
    render, _, markers = language.tokenizer()
    if (
        list(markers) != stops
        or language.qd.vocabulary_pins() != baseline.data.frozen()["tokenizer"]
    ):
        raise ValueError("Invalid development tokenizer")

    def decode(seq):
        return render.args[0].decode(
            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    plan = json.loads(job.PLAN.read_bytes())
    result = metrics.evaluate(
        logp, generated, targets, groups, stops, decode, labels=plan["labels"]
    )
    return {
        "predictions": link,
        "scope": sealed["scope"],
        "attribution": sealed["attribution"],
        "gate": gate(result, plan["dev"]["gate"], sealed["zero_match"]),
        **result,
    }


def main():
    import torch

    from scripts.v6_nv_hold import write_once
    from scripts.v6_prosem import committed

    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze")
    g.add_argument("--score", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        if RESULT.exists() or job.PRED.exists():
            raise FileExistsError("Attention scores already frozen")
        seal, _ = checked(args.freeze)
        write_once(job.PRED, seal)
        print("sealed", args.freeze, seal["zero_changed"])
        return
    result = score()
    if args.score:
        write_once(RESULT, result)
    else:
        committed(RESULT)
        if json.loads(RESULT.read_bytes()) != result:
            raise ValueError("Development replay changed")
    print(
        "verified" if args.verify else "scored",
        result["gate"]["passed"],
        result["metrics"]["pairs"],
    )


if __name__ == "__main__":
    main()
