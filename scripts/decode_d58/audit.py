from __future__ import annotations

from math import prod

from scripts.reasoning_audio_repair.common import checkpoint, encoded, sha

from .contract import OUTPUT, PROTOCOL_SHA, RESULT, baseline, protocol, raw, save
from .integrity import require, shapes
from .policy import VOCAB
from .primitive import verify_report
from .score import ARMS, OFFER, PROMPT, TOTAL, assess, measured, numbers


CACHE = 2**26


def verify_shadow(proof, counts):
    lost = counts["attempts"] - counts["hits"]
    rows = TOTAL + lost
    expected = dict(rows=rows, logits=rows * VOCAB, hidden_positions=rows + PROMPT - 1,
                    state_tensors=(rows + TOTAL) * 48, commits=TOTAL, discards=lost,
                    invalidations=1, finite=True, released=True)
    require(encoded(proof) == encoded(expected), "incomplete_shadow")


def verify_release(proof, retained):
    clear = proof["after_clear"]
    require(proof["limit_restored"] is True and proof["cache_limit_bytes"] == CACHE and retained
            and type(clear["cache_bytes"]) is int and clear["cache_bytes"] == 0
            and type(clear["active_bytes"]) is int and 0 <= clear["active_bytes"] <= CACHE
            and all(type(v) is int and v <= CACHE for v in retained), "allocator_disposal")


def common(row, metrics):
    counts = row["common"]
    require(set(counts) == {"both", "clip_only", "full_only", "neither", "full_outside", "target_outside"},
            "counterfactual_schema")
    numbers(counts.values())
    n = metrics["attempts"]
    require(sum(counts[k] for k in ("both", "clip_only", "full_only", "neither")) == n
            and counts["both"] + counts[row["arm"] + "_only"] == metrics["matches"]
            and counts["full_only"] <= counts["target_outside"] <= n - counts["both"] - counts["clip_only"]
            and counts["clip_only"] + counts["full_only"] <= counts["full_outside"] <= n - counts["both"],
            "counterfactual_disagreement")
    return counts


def trajectory(row):
    return (row["identity_sha256"], row["trajectory_sha256"],
            [[x[k] for k in ("after", "shift", "match", "used")] for x in row["checks"]])


def experiment(data, reference):
    audit, first, warm = data["audit"], data["first"], data["warm"]
    require(data["device"] == "Apple M5" and data["model_loads"] == 1 and data["measured_candidate_audio"] is False
            and [row["arm"] for row in audit] == list(ARMS[1:])
            and [row["arm"] for row in first] == list(ARMS) and len(warm) == 12, "measurement_scope")
    require(len(data["retained_bytes"]) == len(audit + first + warm)
            and len({row["identity_sha256"] for row in audit + first + warm}) == 1, "identity")
    anchors = {row["arm"]: trajectory(row) for row in first}
    for row in audit + first + warm:
        values = measured(row)
        require(row["paired_calls"] == 151 * values["attempts"]
                and trajectory(row) == anchors[row["arm"]], "trajectory_parity")
    for row in first + warm:
        require("shadow" not in row and "common" not in row, "oracle_in_timed_turn")
    checks = {}
    for row in audit:
        values = measured(row)
        verify_shadow(row["shadow"], values)
        checks[row["arm"]] = dict(coverage=row["shadow"], same_prefix=common(row, values), costs=values)
    return dict(summary=assess(warm, reference), audit=checks, first=[measured(row) for row in first],
                identity_sha256=first[0]["identity_sha256"],
                trajectory_sha256={arm: anchors[arm][1] for arm in ARMS})


def review(record):
    original = baseline()
    data, capture = record["experiment"], record["capture"]
    require(capture["signature_sha256"] == original["signature_sha256"]
            and capture["pcm_sha256"] == original["pcm_sha256"] and capture["samples"] == original["samples"]
            and capture["offer_after"] == OFFER and capture["variant"] == "control" and capture["mode"] == "preview"
            and capture["arm"] == "worker" and capture["asr_closed"] is True and capture["released_streams"] == 1
            and capture["disposed"] is True and capture["jobs"] == 4, "private_capture")
    folder = OUTPUT / "screen/replies"
    wave = folder / "0-preview.wav"
    require(set(folder.iterdir()) == {wave} and sha(raw(wave, 2**21)) == capture["wave_sha256"], "capture_wave")
    require(data["mtp_bytes"] == record["retained_payload_bytes"] == 2 * sum(prod(v) for v in shapes().values())
            and record["checkpoint_sha256"] == "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
            "model_identity")
    verify_release(record["allocator"], data["retained_bytes"] + [capture["retained_bytes"]])
    numbers((data[k] for k in ("pack_ns", "disposal_ns")), 1)
    numbers((data[k] for k in ("pack_cpu_ns", "disposal_cpu_ns")))
    numbers((record[k] for k in ("input_read_ns", "listener_setup_ns", "language_setup_ns", "retain_ns")), 1)
    numbers((capture["cycle_ns"], capture["cycle_cpu_ns"]), 1)
    result = experiment(data, original["summary"]["warm"])
    require(result["identity_sha256"] == capture["identity_sha256"], "capture_approval")
    return result


def collect(history, report):
    primitive, model = (history[key][0] for key in ("primitive", "screen"))
    verify_report(primitive["primitive"])
    verify_release(primitive["allocator"], [0])
    checked = review(model)
    require(encoded(checked["summary"]) == encoded(model["projection"]), "changed_projection")
    data = model["experiment"]
    total = sum(row["wall_ns"] for key in ("audit", "first", "warm") for row in data[key])
    total += sum(model[k] for k in ("input_read_ns", "listener_setup_ns", "language_setup_ns"))
    total += model["capture"]["cycle_ns"] + data["pack_ns"] + data["disposal_ns"]
    require(total <= model["wall_ns"], "unpaid_elapsed")
    stages = ("synthetic", "primitive", "screen")
    costs = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes")
    setup = {k: model[k] for k in ("input_read_ns", "listener_setup_ns", "language_setup_ns",
                                  "retain_ns", "retain_cpu_ns", "retained_payload_bytes")}
    setup.update({k: data[k] for k in ("pack_ns", "pack_cpu_ns", "disposal_ns", "disposal_cpu_ns")})
    result = checked | dict(
        study="D58", plan_sha256=model["plan_sha256"], protocol_sha256=PROTOCOL_SHA, authority=protocol()["authority"],
        measured_candidate_audio=False, playback=False, latency_claim=False, quality_claim=False, authorized=False,
        unit="one_exposed_clip_four_language_triplets", projection="frozen_D56_fixed_post_release_jobs",
        primary="clip", comparator="full", tests=history["synthetic"][0]["tests"],
        receipt_sha256={k: history[k][1]["receipt"] for k in stages},
        guard_sha256={k: checkpoint(OUTPUT / k / "guard.json") for k in stages},
        cost={name: {k: history[name][0][k] for k in costs} for name in stages},
        combined_peak_bytes={k: history[k][1]["combined"] for k in stages},
        capture={k: model["capture"][k] for k in ("signature_sha256", "pcm_sha256", "samples", "cycle_ns",
                                                  "cycle_cpu_ns", "offer_after", "jobs")},
        startup_and_disposal=setup, primitive=primitive["primitive"], checkpoint_sha256=model["checkpoint_sha256"],
        post_clear_bytes=model["allocator"]["after_clear"]["active_bytes"],
        retained_peak_bytes=max(data["retained_bytes"]), mlx_peak_bytes=data["after"]["peak_active_bytes"],
    )
    payload = encoded(result) + b"\n"
    if report["phase"] == "export":
        save(RESULT, result)
    require(raw(RESULT) == payload, "result_mismatch")
    report.update(result_sha256=sha(payload), decision=checked["summary"]["decision"])
