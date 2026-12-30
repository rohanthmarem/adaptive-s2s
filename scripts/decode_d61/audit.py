from __future__ import annotations

from math import prod

from scripts.decode_d58.audit import experiment, verify_release
from scripts.decode_d58.integrity import shapes
from scripts.decode_d58.score import measured, numbers
from scripts.reasoning_audio_repair.common import checkpoint, encoded, pin, require, sha

from .contract import OUTPUT, PLAN, PROTOCOL_SHA, RESULT, interruption, prior, protocol, raw, read, save
from .inputs import extraction, identity, signature
from .oracle import contrasts, retained
from .score import analyze


def excluded():
    path = PLAN.parent.parent / "d60/result.json"
    panel = read(path)["primary"]["groups"]["all"]
    outcomes = panel["outcomes"]
    require(panel["all_paths"] == panel["zero_credit"] == 8 and not panel["conditional_opportunities"]
            and outcomes["zero_decline"] == 6 and outcomes["zero_revision"] == 2, "D60 scope")
    return dict(study="D60", paths=8, declines=6, revisions=2, earned_credit=0, pooled=False,
                sha256=protocol()["prior"][str(path)])


def verify_loader(record, frozen):
    data, authority = record["experiment"], protocol()["authority"]
    proof = record["allocator"]
    require(proof["study"] == "D42" and proof["input_pcm_sha256"] == frozen["input_pcm_sha256"]
            and record["signature_sha256"] == frozen["signature_sha256"] == authority["signature_sha256"]
            and record["table_receipt_sha256"] == frozen["table_receipt_sha256"]
            and record["digest_table_sha256"] == frozen["digest_table_sha256"]
            and record["digest_table_bytes"] == frozen["digest_table_bytes"]
            and record["context_sha256"] == authority["context_sha256"]
            and proof["comparison"]["checkpoint"] == record["checkpoint_sha256"] == authority["checkpoint_sha256"]
            and data["mtp_bytes"] == record["retained_payload_bytes"] == 2 * sum(prod(v) for v in shapes().values()),
            "sealed language loader")
    require(record["language_loads"] == data["model_loads"] == 1 and record["released_streams"] == 1
            and record["audio_jobs"] == 0, "scope")
    verify_release(proof, data["retained_bytes"] + [record["anchor"]["retained_bytes"]])
    numbers((record[k] for k in ("language_setup_ns", "checkpoint_hash_ns", "retain_ns", "resident_ns",
                                 "resident_cpu_ns", "loader_release_and_check_ns", "end_of_trials_ns")), 1)
    require(max(record["checkpoint_hash_ns"], record["retain_ns"]) <= record["language_setup_ns"]
            and record["end_of_trials_ns"] + record["loader_release_and_check_ns"] == record["resident_ns"],
            "loader clocks")


def review(record):
    frozen = prior.baseline()
    verify_loader(record, frozen)
    anchor, data, oracle = record["anchor"], record["experiment"], record["oracle"]
    expected = identity(signature())
    require(anchor["identity_sha256"] == expected and anchor["arm"] == "native" and not anchor["paired_calls"]
            and anchor["trajectory_sha256"] == pin([]) and "shadow" not in anchor, "anchor identity")
    native = measured(anchor)
    retained(anchor)
    checked = experiment(data, frozen["summary"]["warm"])
    require(checked["identity_sha256"] == expected and encoded(checked["summary"]) == encoded(record["projection"]),
            "original screen")
    control = contrasts(oracle, expected)
    clocks = native["wall_ns"] + record["language_setup_ns"] + oracle["audit"]["wall_ns"]
    for stage, cost in ((data, "pack"), (oracle, "setup")):
        numbers((stage[cost + "_ns"], stage["disposal_ns"]), 1)
        numbers((stage[cost + "_cpu_ns"], stage["disposal_cpu_ns"]))
        clocks += stage[cost + "_ns"] + stage["disposal_ns"]
        clocks += sum(row["wall_ns"] for row in stage["first"] + stage["warm"])
    clocks += sum(row["wall_ns"] for row in data["audit"])
    require(clocks <= record["end_of_trials_ns"], "unpaid language work")
    return dict(anchor=native, original=checked, projection=analyze(frozen, data, control))


def collect(history, report):
    model, prep = (history[key][0] for key in ("diagnostic", "extract"))
    proof = interruption()
    require(encoded(proof) == encoded(prep["prior"]) == encoded(model["prior"]), "interruption chain")
    extraction(prep)
    details = prep["extraction"]
    require(sum(v for k, v in details.items() if k.endswith("_ns")) <= prep["wall_ns"]
            and model["resident_ns"] <= model["wall_ns"], "unpaid stage")
    result = review(model)
    forecast = result["projection"]
    require(encoded(forecast) == encoded(model["analysis"]), "changed projection")
    data, oracle = model["experiment"], model["oracle"]
    costs = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes",
             "peak_physical_bytes", "grant_to_worker_ns")
    stages = ("synthetic", "extract", "diagnostic")
    startup = {k: model[k] for k in ("language_setup_ns", "retain_ns", "retain_cpu_ns", "retained_payload_bytes",
                                      "checkpoint_hash_ns", "loader_release_and_check_ns", "resident_ns", "resident_cpu_ns")}
    startup.update({k: data[k] for k in ("pack_ns", "pack_cpu_ns", "disposal_ns", "disposal_cpu_ns")})
    probes = [oracle["audit"], *oracle["first"], *oracle["warm"]]
    deltas = [model["anchor"]["retained_bytes"], *data["retained_bytes"], *(r["retained_bytes"] for r in probes)]
    result.update(
        study="D61", plan_sha256=model["plan_sha256"], protocol_sha256=PROTOCOL_SHA, prior=proof,
        authority=protocol()["authority"], excluded=excluded(), production_changed=False, authorized=False,
        measured_candidate_audio=False, playback=False, latency_claim=False, quality_claim=False, publish=False,
        unit="one_exposed_recording_repeated_four_warm_blocks", selection_uses_oracle=False,
        decision=forecast["decision"], tests=history["synthetic"][0]["tests"],
        receipt_sha256={k: history[k][1]["receipt"] for k in stages},
        guard_sha256={k: checkpoint(OUTPUT / k / "guard.json") for k in stages},
        cost={s: {k: history[s][0][k] for k in costs} for s in stages},
        combined_peak_bytes={k: history[k][1]["combined"] for k in stages},
        elapsed_s={k: history[k][1]["elapsed"] for k in stages},
        extraction=details, startup_and_disposal=startup, oracle_controls=oracle,
        signature_sha256=model["signature_sha256"], digest_table_sha256=model["digest_table_sha256"],
        post_clear_bytes=model["allocator"]["after_clear"]["active_bytes"],
        retained_peak_bytes=max(deltas), mlx_peak_bytes=model["allocator"]["after_release"]["peak_active_bytes"],
    )
    payload = encoded(result) + b"\n"
    if report["phase"] == "export":
        save(RESULT, result)
    require(raw(RESULT) == payload, "analysis mismatch")
    report.update(result_sha256=sha(payload), decision=forecast["decision"], authorized=False)
