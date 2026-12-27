from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime

import decode_live_asr_metrics as metrics
import decode_live_asr_panel as panel
import decode_live_asr_study as study
from spoken_reasoning import digest, encode


def check_guard(log, peak):
    limit = study.LIMITS
    duration = (datetime.fromisoformat(log["end"]) - datetime.fromisoformat(log["start"])).total_seconds()
    if (
        log["stop"] is not None
        or log["status"] != 0
        or not 0 < log["elapsed_s"] < duration
        or log["min_available_gib"] < limit["available_gib"]
        or log["min_swap_free_mib"] < limit["swap_free_mib"]
        or log["pressure"] not in (1, 2)
        or log["swap_growth_mib"] != 0
        or not 0 < log["sum_rss_bytes"] == sum(log["rss_at_peak_bytes"])
        or min(peak, log["supervisor_bytes"], log["sampled_peak_mib"]) <= 0
        or (
            max(peak, log["sum_rss_bytes"], log["sampled_peak_mib"] * study.MIB) + log["supervisor_bytes"]
            >= limit["max_mib"] * study.MIB
        )
    ):
        raise ValueError("Unqualified CPU run")


def check_times(ms):
    if (
        set(ms) != set(metrics.TIMING)
        or not all(math.isfinite(x) and x >= 0 for x in ms.values())
        or not math.isclose(ms["ready"], ms["flush"] + ms["tail"], abs_tol=1e-4)
        or min(ms["ready"], ms["wall"], ms["flush"]) <= 0
    ):
        raise ValueError("Incomplete latency accounting")


def check_counts(c):
    required = {
        "n",
        "ref",
        "hyp",
        "edits",
        "both",
        "alignment_count",
        "edge_error_sum_ms",
        "matched",
        "ambiguous",
        "exact",
        "empty",
        "missing_clock",
        "invalid_intervals",
        "short",
        "short_hits",
        "fillers",
        "filler_hits",
        "filler_predictions",
    }
    if (
        set(c) != required
        or any(type(v) not in (int, float) or v < 0 or not math.isfinite(v) for v in c.values())
        or c["n"] != 1
        or c["ref"] < 1
        or c["edits"] > max(c["ref"], c["hyp"])
        or c["exact"] != int(c["edits"] == 0)
        or c["empty"] != int(c["hyp"] == 0)
        or not c["both"] <= c["alignment_count"] <= c["matched"] <= min(c["ref"], c["hyp"])
        or c["matched"] + c["ambiguous"] > c["ref"]
        or c["short_hits"] > min(c["short"], c["matched"])
        or c["filler_hits"] > min(c["fillers"], c["matched"], c["filler_predictions"])
    ):
        raise ValueError("Invalid matched word counts")


def check(stage, block, arm, meta, rows):
    guard = meta["guard"]
    if (
        (stage, block, arm) != (guard["stage"], guard["block"], guard["arm"])
        or meta["seal"] != digest(panel.SEAL)
        or meta["checksum"] != panel.signature(rows)
        or set(meta) != {"seal", "checksum", "guard", "peak", "paced", "warmup"}
    ):
        raise ValueError("Wrong receipt")
    check_guard(guard, meta["peak"])
    w = meta["warmup"]
    if (
        set(w) != {"launch_ms", "warmup_ms", "ready_ms"}
        or min(w.values()) <= 0
        or not math.isclose(w["ready_ms"], w["launch_ms"] + w["warmup_ms"])
    ):
        raise ValueError("Invalid startup timing")
    expected = study.block_rows(stage, block)
    for r, spec in zip(rows, expected, strict=True):
        if (
            set(r) != {"id", "team", "kind", "ms", "text_digest", "output_digest", "counts"}
            or any(r[k] != spec[k] for k in ("id", "team", "kind"))
            or any(not re.fullmatch(r"[a-f0-9]{64}", r[k]) for k in ("text_digest", "output_digest"))
        ):
            raise ValueError("Unknown or incomplete public record")
        check_counts(r["counts"])
        check_times(r["ms"])
        if arm != "feed" and r["ms"]["wall"] != r["ms"]["ready"]:
            raise ValueError("Endpoint latency missing work")
    timed = (
        [r["id"] for r in expected if r["kind"] != "brief"][:2]
        if stage == study.DEV and arm == "feed"
        else []
    )
    for key, p in zip(timed, meta["paced"], strict=True):
        if (
            set(p) != {"id", "ms", "same_text", "same_output"}
            or p["id"] != key
            or type(p["same_text"]) is not bool
            or type(p["same_output"]) is not bool
        ):
            raise ValueError("Missing paced replay")
        check_times(p["ms"])


def save(stage, block, arm, data, guard):
    rows = data["rows"]
    meta = {
        "seal": digest(panel.SEAL),
        "guard": guard,
        "checksum": panel.signature(rows),
        **{k: data[k] for k in ("warmup", "paced", "peak")},
    }
    check(stage, block, arm, meta, rows)
    target = study.path_of(stage, block, arm)
    with target.open("x") as out:
        for row in [meta, *rows]:
            out.write(encode(row) + "\n")


def load(stage, block, arm):
    with study.path_of(stage, block, arm).open() as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    check(stage, block, arm, meta, rows)
    return meta, rows


def results(stage, selected):
    arms = {}
    logs = []
    paced = []
    files = {}
    for block, arm in study.order(stage, selected):
        path = study.path_of(stage, block, arm)
        meta, rows = load(stage, block, arm)
        files[str(path)] = digest(path)
        logs.append(meta["guard"] | meta["warmup"] | {"worker_peak_bytes": meta["peak"]})
        arms.setdefault(arm, []).extend(rows)
        for r in meta["paced"]:
            modelled = next(x for x in rows if x["id"] == r["id"])
            paced.append(r | {"estimated_ready_ms": modelled["ms"]["ready"]})
    result = metrics.compare(arms)
    source = panel.read(panel.DATA)["panels"][stage]
    for arm in result["systems"].values():
        actual = arm["main"]["counts"]
        if (
            actual["ref"] != source["main_words"]
            or actual["fillers"] != source["main_filled_pauses"]
            or actual["short"] != source["main_short"]
            or arm["brief"]["counts"]["ref"] != source["brief_words"]
        ):
            raise ValueError("Lost reference words")
    return result | {
        "stage": stage,
        "files": files,
        "runs": logs,
        "paced": paced,
        "seal": digest(panel.SEAL),
        "decision": digest(panel.ROOT / f"{study.DEV}.json") if stage == study.HELD else None,
    }


def verify(stage):
    if panel.implementation() != panel.read(panel.SEAL):
        raise ValueError("Changed study code")
    selected = verify(study.DEV)["selected"] if stage == study.HELD else None
    result = results(stage, selected)
    if result != panel.read(panel.ROOT / f"{stage}.json"):
        raise ValueError("Changed study report")
    return result


def display(result):
    print(result["stage"], "selected", result["selected"])
    for name, d in result["systems"].items():
        print(
            name,
            encode(
                {
                    "ready_ms": d["main"]["ms"]["ready"],
                    "main": d["main"]["rates"],
                    "brief_wer": d["brief"]["rates"]["wer"],
                    "gate": result["gates"].get(name),
                }
            ),
        )


def publish(stage, selected):
    result = results(stage, selected)
    panel.freeze(panel.ROOT / f"{stage}.json", result)
    display(verify(stage))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=panel.SETS)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        panel.confirm()
        panel.assets.verify()
    display(verify(args.stage))
