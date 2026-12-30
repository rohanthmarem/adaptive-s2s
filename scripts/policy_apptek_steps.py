from __future__ import annotations

import time
from dataclasses import asdict

from scripts import policy_apptek as runbook
from scripts import policy_apptek_data as data
from scripts import policy_apptek_inputs as inputs
from scripts import policy_apptek_net as net
from scripts import policy_spokenwoz as io
from scripts.policy_apptek_data import SIDES, canonical, digest, key, require


def transfer(ctx):
    stage = ctx.stage
    expected, prior = None, None
    if stage == "metadata":
        prior = ctx.result("index")["network"]
        expected = {k: v for k, v in ctx.read("index").items() if k.endswith("/metadata.jsonl")}
    elif stage == "signals":
        prior = ctx.result("metadata")["network"]
        expected = ctx.read("census", "selection_sha256")
        catalog = ctx.read("index")
        require(len(expected) == 4 * len(data.HELD["accents"])
                and all(path.endswith(".wav") and catalog[path] == v for path, v in expected.items()),
                "unregistered_channels")
    report, value = net.transfer_stage(stage, ctx.work, ctx.budget, ctx.limit, expected, prior)
    if value is not None:
        report["artifact_sha256"] = runbook.seal(ctx.work, stage, value)
    return report


def census(ctx):
    catalog = ctx.read("index")
    summary, selected, plan = inputs.census(ctx.work, catalog, ctx.read("metadata"), ctx.budget.check)
    charged = ctx.result("metadata")["network"]["charged_bytes"]
    if not net.fits(charged, summary["selected_channel_bytes"]):
        summary["blocked"].append("network_budget")
    if ctx.stage == "census":
        require(runbook.seal(ctx.work, "census", plan) == summary["selection_sha256"], "selection_hash")
    else:
        require(summary == ctx.result("census") and plan == ctx.read("census", "selection_sha256"), "changed_census")
    return summary, selected, catalog


def prepare(ctx):
    verify = ctx.stage == "verify-inputs"
    summary, selected, catalog = census(ctx)
    result = inputs.materialize(ctx.work, catalog, ctx.read("signals"), selected, ctx.result("hcrc")["training"],
                                summary, ctx.budget.check, verify)
    if not verify:
        return result
    require(result == ctx.result("prepare"), "changed_input_replay")
    return {"verified": True, "inputs_sha256": result["inputs_sha256"], "rows": result["rows"]}


def capture(ctx, blocks):
    from scripts import policy_hvb_views as views

    check = ctx.budget.check
    name = ctx.stage.removeprefix("verify-")
    encode = views.listener(name, check)
    if ctx.stage.startswith("verify-"):
        return views.verify(ctx, blocks, encode)
    folder = io.local(ctx.work / "features" / name)
    resume = len(list(folder.iterdir())) if folder.exists() else 0
    count, chain, _ = views.prefix(ctx.work, name, ctx.bound, blocks, check, {resume - 1}, encode)
    require(count == resume, "changing_shards")
    times = []
    while count < len(blocks):
        enough = ctx.budget.remaining() >= max([3., *times]) * 2 + 2
        if not enough or ctx.limit is not None and count - resume >= ctx.limit:
            return {"paused": True, "completed": count, "total": len(blocks), "prefix_sha256": chain,
                    "estimated_remaining_seconds": round(sum(times) * (len(blocks) - count) / len(times), 2)
                    if times else None}
        started = time.monotonic()
        block = blocks[count]
        raw = views.feature_bytes(ctx.work, name, block, encode, check)
        header = views.header(name, ctx.bound, count, block, chain, raw)
        artifact = canonical(header) + raw
        io.publish(views.feature_path(ctx.work, name, count), artifact)
        chain = digest(artifact)
        count += 1
        times.append(time.monotonic() - started)
        check(True)
    return {
        "features_sha256": chain, "blocks": count, "resumed_blocks": resume,
        "rows": sum(len(b["sizes"]) for b in blocks), "width": views.WIDTH[name],
        "last_window_new_seconds": sum(times), "last_window_new_blocks": len(times),
    }


def banks(ctx, payload, sides):
    import numpy as np
    from scripts import policy_hvb_views as views

    values = views.arrays(ctx, payload["blocks"], sides)
    for side in sides:
        values[side]["channel"] = np.asarray(payload["channel"][side], dtype=np.float64)
    return values


def fit(ctx, queries, bank, truth):
    from scripts import policy_apptek_model as model

    source = ctx.result("hcrc")["training"]
    require(key(truth) == source["truth_sha256"] and key([asdict(q) for q in queries]) == source["examples_sha256"],
            "changed_fit_source")
    fitted = model.train(queries, bank, truth, ctx.budget.check)
    sha = key(fitted)
    result = {"fit_sha256": sha, "rows": len(queries), "tokens_sha256": fitted["tokens_sha256"],
              "residual_max": max(m["residual"] for m in fitted["models"].values())}
    if ctx.stage == "fit":
        runbook.seal(ctx.work, "fit", fitted)
    else:
        require(ctx.stage == "verify" and result == ctx.result("fit")
                and fitted == ctx.read("fit", "fit_sha256"), "fresh_fit_mismatch")
    return result, fitted


def blind(ctx, payload):
    from scripts import policy_apptek_model as model

    queries = inputs.examples(payload, "fit")
    if ctx.stage == "fit":
        return fit(ctx, queries, banks(ctx, payload, ("fit",))["fit"], payload["truth"])[0]
    require(ctx.stage in {"forecast", "verify"}, "blind_phase")
    held = inputs.examples(payload, "held")
    matrix = banks(ctx, payload, SIDES)
    if ctx.stage == "verify":
        _, fitted = fit(ctx, queries, matrix["fit"], payload["truth"])
    else:
        fitted = ctx.read("fit", "fit_sha256")
    predictions = model.forecast(queries, matrix["fit"], fitted, held, matrix["held"], ctx.budget.check)
    result = {"prediction_sha256": key(predictions), "fit_sha256": key(fitted), "rows": len(held),
              "tokens_sha256": predictions["tokens_sha256"], "arms": list(model.ARMS),
              "potential_pairs": len(predictions["pairs"])}
    require(key(predictions["pairs"]) == ctx.result("census")["pairs_sha256"], "changed_controls")
    if ctx.stage == "forecast":
        runbook.seal(ctx.work, "forecast", predictions)
    else:
        require(result == ctx.result("forecast") and predictions == ctx.read("forecast", "prediction_sha256"),
                "fresh_prediction_mismatch")
        result["verified"] = True
    return result


def score(ctx, payload):
    from scripts import policy_apptek_model as model
    from scripts import policy_apptek_score as scoring

    require(ctx.stage == "score", "premature_unblinding")
    runbook.proof(ctx.result("forecast"), ctx.result("verify"))
    predictions = ctx.read("forecast", "prediction_sha256")
    expected = inputs.examples(payload, "held")
    require(model.packet(expected, predictions["arms"]) == predictions, "score_input_binding")
    _, selected, _ = census(ctx)
    locations = [(c, q) for c in selected for q in data.offers(c)[0]]
    require([q for _, q in locations] == expected, "reference_alignment")
    ctx.budget.check(True)
    runbook.claim_score(ctx.work, ctx.result("verify"), ctx.bound)
    outcomes = [data.outcome(call, item) for call, item in locations]
    return scoring.grade(expected, predictions, outcomes, ctx.budget.check)


def run(ctx):
    if ctx.stage == "hcrc":
        return {"prior": runbook.p95_exposure(), "training": inputs.training(ctx.budget.check)[0]}
    if ctx.stage in runbook.DOWNLOADS:
        return transfer(ctx)
    if ctx.stage == "census":
        return census(ctx)[0]
    if ctx.stage in ("prepare", "verify-inputs"):
        return prepare(ctx)
    payload = runbook.read_seal(ctx.work, "inputs", ctx.result("prepare")["inputs_sha256"])
    if ctx.stage.removeprefix("verify-") in ("small", "large"):
        return capture(ctx, payload["blocks"])
    if ctx.stage == "score":
        return score(ctx, payload)
    return blind(ctx, payload)
