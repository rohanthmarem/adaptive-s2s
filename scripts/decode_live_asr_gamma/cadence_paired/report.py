from __future__ import annotations

import math
from collections import Counter
from unittest.mock import patch

from ..cadence import analysis
from ..cadence.schedule import PACKET
from .protocol import DESIGN, LABELS

COMPARE = analysis.compare
INTERRUPTED = {"cancelled", "resumed", "open", "stopping"}
FAILED = INTERRUPTED | {
    "timeout", "backend_failed", "decoder_error", "discontinuous", "mismatch", "invalid", "bad_audio", "over_window",
}


def accounting(rows):
    windows = Counter()
    windows["references"] = sum(r["counts"]["ref"] for r in rows)
    for row in rows:
        turns, counts = row["endpoints"], row["counts"]
        errors = counts["substitutions"], counts["insertions"], counts["deletions"]
        if (
            counts["n"] != 1 or counts["ref"] < 1 or counts["hyp"] != sum(t["lexical"] for t in turns)
            or any(type(n) is not int or n < 0 for n in errors)
            or sum(errors) != counts["edits"] or counts["hyp"] - counts["ref"] != errors[1] - errors[2]
            or counts["empty"] != int(not counts["hyp"])
            or not counts["hyp"] and errors != (0, 0, counts["ref"])
        ):
            raise ValueError("Lost reference or edit denominator")
        windows["present"] += 1
        windows["missing_endpoint"] += not turns
        windows["empty_output"] += counts["empty"]
        windows["unfinished"] += row["unfinished"]
        windows["abandoned"] += bool(row["abandoned"])
        windows["non_ok_endpoint"] += any(t["trace"]["status"] != "ok" for t in turns)
        windows["failed_endpoint"] += any(t["trace"]["status"] in FAILED for t in turns)
        windows["multiple_endpoints"] += len(turns) > 1
        if row["unfinished"] and not row["abandoned"]:
            raise ValueError("Unaccounted open capture")
        for turn in turns:
            stop, ms = turn["stop"], turn["ms"]
            if not 0 <= turn["first"] < stop <= row["samples"] or stop % PACKET:
                raise ValueError("Invalid endpoint clock")
            index = stop // PACKET - 1
            if (
                any(not math.isfinite(ms[k]) or ms[k] < 0 for k in ("endpoint", "queue", "recognition", "drain"))
                or not math.isclose(ms["queue"], row["arrival"][index], abs_tol=1e-6)
                or not math.isclose(
                    ms["endpoint"], ms["queue"] + row["callback"][index] + ms["recognition"], abs_tol=1e-6
                )
            ):
                raise ValueError("Inconsistent scheduled endpoint, callback or queue time")
    return {
        "windows": dict(windows),
        "natural_endpoints": captures(analysis.endpoints(rows), closed=True),
        "abandoned_captures": captures([t for r in rows for t in r["abandoned"]], closed=False),
    }


def captures(turns, *, closed):
    fields = [
        "received_samples", "consumed_samples", "unconsumed_samples", "never_consumed",
        "partially_consumed", "interrupted", "non_ok", "failed", "still_draining",
    ]
    if closed:
        fields.extend(("capture_span_mismatch", "blank", "fallback"))
    totals = Counter(dict.fromkeys(fields, 0))
    statuses = Counter()
    for turn in turns:
        trace = turn["trace"]
        received, consumed = trace["received"], trace["consumed"]
        if type(received) is not int or type(consumed) is not int or not 0 <= consumed <= received:
            raise ValueError("Invalid sample counters")
        status = trace["status"]
        statuses[status] += 1
        totals["received_samples"] += received
        totals["consumed_samples"] += consumed
        totals["unconsumed_samples"] += received - consumed
        totals["never_consumed"] += consumed == 0
        totals["partially_consumed"] += 0 < consumed < received
        totals["interrupted"] += status in INTERRUPTED
        totals["non_ok"] += status != "ok"
        totals["failed"] += status in FAILED
        totals["still_draining"] += trace["draining"]
        if closed:
            totals["capture_span_mismatch"] += received != turn["stop"] - turn["first"]
            totals["blank"] += not turn["lexical"]
            totals["fallback"] += bool(turn["fallback"])
    return {"turns": len(turns), "status": dict(statuses), **totals}


def compare(rows, batches, logs):
    grouped = analysis.check_observations(rows, batches)
    with patch.object(analysis, "STUDY", analysis.STUDY | {"partitions": LABELS}):
        result = COMPARE(rows, batches, logs)
    target = DESIGN["panel"]
    blocks = result["block"]
    result["basis"] = DESIGN["basis"]
    result["population_sha256"] = target["sorted_ids_sha256"]
    result["accounting"] = {}
    result["site"] = {}
    for site in ("EN", "IN"):
        selected = {r["id"] for r in rows if r["meeting"].startswith(site)}
        sub = {arm: [r for r in group if r["id"] in selected] for arm, group in grouped.items()}
        result["site"][site] = {arm: analysis.summary(v) for arm, v in sub.items()} | {
            "paired": analysis.paired(sub["stock"], sub["cadence"]),
        }
    for arm, observations in grouped.items():
        total = result["all"][arm]
        if (
            total["windows"] != target["expected"]["windows"] or total["frames"] != target["packets_per_arm"]
            or total["counts"]["ref"] != target["expected"]["words"]
            or total["counts"]["short"] != target["expected"]["short_words"]
            or total["counts"]["fillers"] != target["expected"]["fillers"]
            or any(blocks[label][arm]["windows"] != 18 for label in LABELS)
            or any(result["length"][k][arm]["counts"]["ref"] != v["words"] for k, v in target["by_length"].items())
        ):
            raise ValueError("Dropped or replaced observations")
        receipt = accounting(observations)
        result["accounting"][arm] = receipt
        endpoints = receipt["natural_endpoints"]
        if result["decision"] == "advance" and any(endpoints.get(k, 0) for k in (
            "interrupted", "capture_span_mismatch", "unconsumed_samples", "never_consumed", "still_draining",
        )):
            raise ValueError("Interrupted or incomplete endpoint cannot support advancement")
    result["interrupted_attempts_eligible"] = False
    return result
