import argparse
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import digest
from e2v_study import bootstrap
from v6_data import aligned
from v6_event_probe import Panel
from v6_token_affect import shuffled
from v6_tone_codes import DELAY, actor_states
from v6_tone_decode import SPEC as TRAINING, code_features, conversation, evaluate, fidelity, posterior, scores

from adaptive_s2s.affect_runtime import AffectRuntime

PROTOCOL = Path("experiments/encoder_v6/tone_balance_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def blend(distilled, supervised, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Expected a convex mixture")
    if any(distilled[k] != supervised[k] for k in ("encoder_sha", "vocabulary_sha", "window", "lag", "decoder_protocol")):
        raise ValueError("Different tone readouts")
    if any(not torch.equal(distilled[k], supervised[k]) for k in ("weight", "bias", "values")):
        raise ValueError("Tone dictionaries differ")
    table = torch.lerp(distilled["decoder"], supervised["decoder"], fraction)
    return dict(distilled, decoder=table, objective="balance", supervised_share=fraction)


def intervals(rows, ref, est):
    result = {}
    for target in SPEC["eligibility"]["metrics"]:
        listener = target.endswith("_majority")
        part = np.array([target.startswith(r["corpus"]) and (not listener or max(r["soft_target"]) > 0.5)
                         for r in rows])
        selected = [r for r, ok in zip(rows, part, strict=True) if ok]
        labels = np.array([np.argmax(r["soft_target"]) if listener else r["label_idx"] for r in selected])
        classes = 6 if target == "cremad" else 8
        hits = {k: x[part, :classes].argmax(1) == labels for k, x in (("ref", ref), ("est", est))}
        _, draws = bootstrap(selected, hits)
        delta = draws["est"] - draws["ref"]
        if len(delta) != SPEC["draws"]:
            raise ValueError("Wrong resampling count")
        result[target] = np.quantile(delta, [0.025, 0.975]).tolist()
    return result


def load_pair(root, key, record):
    outputs = []
    for mode in ("distilled", "supervised"):
        name = key + "_" + mode
        path = root / (name + ".pt")
        if digest(path) != record["models"][name]["head"]:
            raise ValueError("Changed ID decoder")
        head = torch.load(path, weights_only=True, map_location="cpu")
        if head["encoder_sha"] != record["encoder"] or head["lag"] != DELAY or head["objective"] != mode:
            raise ValueError("Wrong table binding")
        outputs.append(head)
    return outputs


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    original = PROTOCOL.with_name(SPEC["source"])
    record = json.loads(original.read_text())
    if record["protocol"] != digest(PROTOCOL.with_name(SPEC["original"])) or digest(args.model) != record["encoder"]:
        raise ValueError("Expected the same underlying model")
    pairs = {k: load_pair(args.source, k, record) for k in TRAINING["conditions"]}
    runtime = AffectRuntime.load(args.model)
    rows, frames, _ = aligned()
    indices = np.flatnonzero([r["split"] == "validation" for r in rows])
    dev = [rows[i] for i in indices]
    order = shuffled(dev)
    hidden, lengths = actor_states(dev, frames, indices, args.model)
    ref = np.log(np.maximum(posterior(runtime, hidden, lengths), 1e-12))
    panel = Panel("validation")
    if panel.sha != record["ami_dev"]:
        raise ValueError("Wrong AMI windows")
    heads = [(k, d["window"], d) for k, (d, _) in pairs.items()]
    teacher, natural = conversation(args.model, runtime, panel, heads)
    report = {"source": digest(original), "protocol": digest(PROTOCOL), "split": "validation",
              "encoder": record["encoder"], "continuous": evaluate(dev, ref, order), "models": {}}
    baseline = scores(report["continuous"])
    np.testing.assert_allclose(baseline, scores(record["continuous"]), atol=0.002)
    eligible = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for key, (distilled, supervised) in pairs.items():
        x = code_features(hidden, lengths, distilled, distilled["window"])
        for i, fraction in enumerate(SPEC["mixtures"]):
            name = f"{key}_m{i}"
            head = blend(distilled, supervised, fraction)
            table = head["decoder"].numpy()
            logits = x @ table
            item = evaluate(dev, logits, order)
            item["ami"] = fidelity(teacher, natural[key] @ table)
            item["supervised_share"] = fraction
            item["delta_ci95"] = intervals(dev, ref, logits)
            item["eligible"] = bool(np.all(scores(item) >= baseline - SPEC["eligibility"]["maximum_absolute_drop"]))
            if item["eligible"]:
                eligible[name] = item["ami"]["mean_kl"]
            if fraction in (0, 1):
                tag = key + ("_supervised" if fraction else "_distilled")
                np.testing.assert_allclose(scores(item), scores(record["models"][tag]), atol=0.002)
            path = args.out / (name + ".pt")
            torch.save(dict(head, balance_protocol=report["protocol"]), path)
            item["head"] = digest(path)
            report["models"][name] = item
            print(name, scores(item).round(4), round(item["ami"]["mean_kl"], 4), item["eligible"], flush=True)
    report["chosen"] = min(eligible, key=eligible.get, default=None)
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("chosen", report["chosen"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
