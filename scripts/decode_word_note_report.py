from __future__ import annotations

import argparse
import math

import decode_word_note_panel as panel
import decode_word_note_stats as stats
from decode_word_note_predict import verify_baseline
from decode_word_note_study import STAGES, aggregate_only, confirm, validate_guard
from spoken_reasoning import digest, encode


def match_counts(counts, n, m):
    if (
        sum(counts["reference"].values()) != n
        or sum(counts["observed"].values()) != m
        or counts["reference"].get("matched", 0) != counts["observed"].get("matched", 0)
    ):
        raise ValueError("Unaccounted words")
    return counts["reference"].get("matched", 0)


def check_ami(data, spec):
    pooled = data["results"]["pooled"]
    teams = data["results"]["teams"]
    audit = data["audit"]
    if (
        pooled["reference"] != spec["words"]
        or pooled["observed"] != audit["words"]
        or pooled["clips"] != audit["inputs"]
        or audit["inputs"] != spec["turns"]
        or audit["samples"] != spec["samples"]
        or {key: t["clips"] for key, t in teams.items()} != spec["teams"]
    ):
        raise ValueError("Incomplete AMI panel")
    for key in ("reference", "observed"):
        if pooled[key] != sum(t[key] for t in teams.values()):
            raise ValueError("Inconsistent team counts")
    if stats.pair_counts(list(teams.values())) != pooled["pairs"]:
        raise ValueError("Changed pooled pairing")
    for group in [pooled, *teams.values()]:
        n, m = group["reference"], group["observed"]
        matched = match_counts(group["pairs"], n, m)
        for arm in panel.ARMS:
            record = group["arms"][arm]
            hits = record["correct"]
            if (
                not 0 <= hits <= matched - record["invalid_matched"]
                or record["both_within"] != hits / n
                or record["recognized_precision"] != stats.ratio(hits, m)
            ):
                raise ValueError("Dropped AMI misses")
    for arm in panel.ARMS:
        if pooled["arms"][arm]["correct"] != sum(t["arms"][arm]["correct"] for t in teams.values()):
            raise ValueError("Pooled hit mismatch")
        if arm != "whisper":
            delta = stats.contrast(
                list(teams),
                [t["arms"][arm]["correct"] - t["arms"]["whisper"]["correct"] for t in teams.values()],
                [t["reference"] for t in teams.values()],
            )
            if delta != data["results"]["paired_vs_whisper"][arm]:
                raise ValueError("Changed paired AMI result")


def check_ivie(data, spec):
    rows = data["recordings"]
    base = panel.read(panel.BASE)["clocks"]["bounded_whisper_base.en"]
    if [row["id"] for row in rows] != spec["keys"] or data["audit"]["inputs"] != len(rows):
        raise ValueError("Incomplete IViE panel")
    for row in rows:
        verify_baseline(row, base["recordings"][row["id"]])
        ledger = row["ledger"]
        matched = match_counts(ledger["pairs"], ledger["clock_words"], ledger["whisper_words"])
        if ledger["scored"] + ledger["matched_outside"] != matched:
            raise ValueError("Unexplained exclusion")
        for key, counts in ledger["assignment"].items():
            if sum(counts.values()) != ledger["marks"] or counts.get("matched", 0) < ledger["positives"][key]:
                raise ValueError("Inconsistent P statistics")
        for arm in panel.ARMS:
            item = row["arms"][arm]
            if item["scored_focus"] > ledger["scored"]:
                raise ValueError("Out of support")
            for name in ("center", "span"):
                values = item["ranking"][name]["ap"]
                y, n = ledger["positives"][name], ledger["scored"]
                if 0 < y < n:
                    if any(v is None for v in values.values()) or not math.isclose(
                        values["prevalence"], y / n, abs_tol=1e-12
                    ):
                        raise ValueError("Changing word labels")
                elif any(v is not None for v in values.values()):
                    raise ValueError("Constant labels must be recorded as nonscorable")
            for choices in item["profiles"].values():
                for name, c in choices.items():
                    if (
                        c["calls"] > ledger["whisper_words"]
                        or not 0 <= c["hits"] <= c["calls"]
                        or not 0 <= c["center_hits"] <= c["scored_calls"] <= c["calls"]
                        or not 0 <= c["marks"] <= ledger["marks"]
                        or not 0 <= c["center_marks"] <= ledger["assignment"]["center"].get("matched", 0)
                        or (
                            name != "timing_own_uncalibrated_gate"
                            and c["calls"] != choices["acoustic"]["calls"]
                        )
                    ):
                        raise ValueError("Invalid emitted call accounting")
    if stats.ivie(rows) != data["results"]:
        raise ValueError("Changed IViE statistics")
    totals = data["results"]["totals"]
    if (
        totals["marks"] != panel.SPEC["ivie"]["all_p_marks"]
        or totals["whisper_words"] != data["audit"]["words"]
        or data["audit"]["words"] != base["totals"]["words"]
    ):
        raise ValueError("Incomplete IViE denominator")


def verify(stage):
    inputs = panel.read(panel.SOURCES)
    if panel.implementation() != panel.read(panel.SEAL) or inputs["sources"][str(panel.BASE)] != digest(
        panel.BASE
    ):
        raise ValueError("Changed implementation or parent results")
    record = panel.read(panel.DIR / (stage + ".json"))
    data = record["payload"]
    if (
        panel.signature(data) != record["result_sha256"]
        or record["registration"] != digest(panel.SEAL)
        or record["guard"]["stage"] != stage
    ):
        raise ValueError("Incorrect receipt")
    aggregate_only(data)
    validate_guard(record["guard"], data["worker_peak_bytes"])
    audit = data["audit"]
    if (
        any(not 0 <= audit["time"][name]["moved"] <= audit["words"] for name in panel.ARMS)
        or audit["time"]["whisper"]["moved"]
    ):
        raise ValueError("Incorrect movement count")
    if stage == "ami":
        check_ami(data, inputs[stage])
        view = {k: v["both_within"] for k, v in data["results"]["pooled"]["arms"].items()}
    else:
        check_ivie(data, inputs[stage])
        view = {
            k: v["macro"]["acoustic"] for k, v in data["results"]["ap"]["center"].get("models", {}).items()
        }
    print(stage, encode(view), record["result_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        confirm()
    for stage in [args.stage] if args.stage else STAGES:
        verify(stage)
