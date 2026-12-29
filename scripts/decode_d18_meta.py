from __future__ import annotations

import re
from collections import Counter, defaultdict

from scripts.decode_live_asr_gamma.cadence_feasibility import eligibility as cuts

KINDS = {"brief": (3200, 22400, 1), "regular": (28800, 56000, 4), "long": (72000, 96000, 8)}
SITES = ("EN", "IN")
HASHES = {"id", "recording", "actor", "lexical"}
NUMBERS = {"start", "stop", "words", "fillers", "short_words", "speech_span", "preceding_gap", "internal_pauses"}
FIELDS = HASHES | NUMBERS | {"site", "kind"}
BLOCKS = ("A", "B")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_row(row):
    require(type(row) is dict and row.keys() == FIELDS, "inventory_fields")
    require(all(type(row[k]) is str and re.fullmatch("[0-9a-f]{64}", row[k]) for k in HASHES), "opaque_ids")
    require(all(type(row[k]) is int and row[k] >= 0 for k in NUMBERS), "integer_counts")
    require(row["site"] in SITES and row["kind"] in KINDS, "stratum")
    lo, hi, minimum = KINDS[row["kind"]]
    words, span = row["words"], row["speech_span"]
    require(lo <= span <= hi and words >= minimum and (row["kind"] != "brief" or words <= 3), "duration")
    require(max(row["fillers"], row["short_words"]) <= words and row["internal_pauses"] < words, "annotations")
    lead = 12 * cuts.FRAME
    tail = row["stop"] - row["start"] - lead - span
    require(lead <= row["preceding_gap"] <= row["start"] + lead, "preceding_gap")
    require(32 * cuts.FRAME <= tail < 33 * cuts.FRAME
            and (row["stop"] - row["start"]) % cuts.FRAME == 0, "unaltered_margins")


def inventory(catalog, capacity):
    require(type(catalog) is dict and catalog.keys() == {"ami"}, "corpus")
    source = catalog["ami"]
    require(source.keys() == {"inventory", "witness_ids"}, "inventory_scope")
    rows = source["inventory"]
    require(type(rows) is list and len(rows) == capacity["unique_intervals"]
            and capacity["duplicate_intervals"] == 0, "inventory_size")
    sites = {}
    for row in rows:
        validate_row(row)
        require(sites.setdefault(row["recording"], row["site"]) == row["site"], "recording_alias")
    ids = [r["id"] for r in rows]
    require(ids == sorted(set(ids)), "inventory_order_or_duplicate")
    witnesses = source["witness_ids"]
    require(witnesses.keys() == {"original", "gap512", "gap608"}, "witness_scope")
    for tag, keys in witnesses.items():
        require(type(keys) is list and keys == sorted(set(keys)) and set(keys) <= set(ids)
                and cuts.digest(keys) == capacity[tag]["witness"]["ids_sha256"], "witness_digest")
    unique = cuts.unique(rows)
    require(len(unique) == len(rows), "duplicate_interval")
    return unique, witnesses["gap608"]


def strata(rows):
    counts = Counter((r["kind"], r["site"]) for r in rows)
    return {kind: {site: counts[kind, site] for site in SITES} for kind in KINDS}


def allocate(rows, selection):
    require(strata(rows) == selection["remaining"], "remaining_counts")
    pools = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        pools[row["kind"], row["site"]].append(row)
    blocks = {}
    for block in BLOCKS:
        quota = selection["block_" + block]
        chosen = []
        for kind in KINDS:
            for site in SITES:
                count = quota[kind][site]
                pool = pools[kind, site]
                require(type(count) is int and 0 <= count <= len(pool), "missing_seat")
                chosen.extend(pool[:count])
                del pool[:count]
        require(len(chosen) == 12 and strata(chosen) == quota, "block_counts")
        blocks[block] = sorted(chosen, key=lambda r: (cuts.digest(["D18", r["id"]]), r["id"]))
    return blocks


def disjoint(rows, witness):
    ids = {r["id"] for r in rows}
    require(len(ids) == len(rows) and ids.isdisjoint(r["id"] for r in witness), "repeated_id")
    require(cuts.overlap_count(rows) == 0, "within_panel_overlap")
    require(cuts.overlap_count(rows + witness) == 0, "prior_witness_overlap")


def summary(rows):
    samples = sum(r["stop"] - r["start"] for r in rows)
    keys = [r["id"] for r in rows]
    return {
        "windows": len(rows), "sites": strata(rows), "samples": samples,
        "packets": samples // cuts.FRAME, "seconds": samples / cuts.RATE,
        "actors": len({r["actor"] for r in rows}), "recordings": len({r["recording"] for r in rows}),
        "ordered_ids_sha256": cuts.digest(keys), "sorted_ids_sha256": cuts.digest(sorted(keys)),
    }


def packet_limit(joint, selection):
    require(selection["rate_hz"] == cuts.RATE and selection["packet_samples"] == cuts.FRAME
            and selection["unmodified_lead_packets"] == 12
            and selection["unmodified_tail_packets_before_rounding_up"] == 32, "clock")
    packets = 0
    for kind in KINDS:
        seats = sum(sum(selection["block_" + block][kind].values()) for block in BLOCKS)
        span = round(joint["by_length"][kind]["max_span_s"] * cuts.RATE)
        packets += seats * (44 + (span + cuts.FRAME - 1) // cuts.FRAME)
    require(packets == selection["max_packets_per_arm"] == 3472
            and packets * cuts.FRAME / cuts.RATE == selection["max_seconds_per_arm"] == 111.104, "duration_budget")
    return packets


def exposure(panel, witness, coverage, count):
    for key in ("prior_asr", "gamma_timing_train", "gamma_timing_validation"):
        record = coverage[key]
        require(record["shared_recordings"] == record["overlapping_windows"] == record["overlapping_s"] == 0,
                "historical_overlap")
    require(coverage["prior_asr"]["shared_speakers"] == 0, "prior_actor")
    seen = coverage["gamma_ssl"]["overlapping_windows"]
    require(0 <= seen <= count, "ssl_counts")
    return {
        "within_panel_overlaps": 0, "prior_witness_overlaps": 0,
        "prior_witness_shared_actors": len({r["actor"] for r in panel} & {r["actor"] for r in witness}),
        "prior_witness_shared_recordings": len({r["recording"] for r in panel} & {r["recording"] for r in witness}),
        "prior_asr_window_overlaps_inherited": 0, "timing_fit_or_selection_window_overlaps_inherited": 0,
        "gamma_ssl_inventory_overlapping_windows": seen,
        "gamma_ssl_panel_overlapping_windows_bounds": [max(0, len(panel) + seen - count), min(len(panel), seen)],
        "gamma_ssl_panel_overlap_samples": None,
        "timing_fit_panel_shared_actors": None,
        "verified_clip_pcm_aliases": False, "verified_raw_source_files": False,
    }


def evaluate(catalog, census, selection):
    require(census["scope"] == "metadata_only" and census["audio_verified"] is False
            and census["endpoints_observed"] == census["asr_outputs"] == 0
            and census["icsi"] == {"evaluated": False}, "census_scope")
    require(census["catalog_sha256"] == selection["catalog_sha256"]
            and selection["split"] == "nonscenario_train_EN_IN_for_development", "split_or_catalog")
    ami = census["ami"]
    require(ami["train_file_aliases"] == 0 and ami["meetings_train"] == 18, "train_identity")
    capacity = ami["capacity"]
    rows, prior_ids = inventory(catalog, capacity)
    gap = capacity["gap608"]
    eligible = [r for r in rows if r["preceding_gap"] >= 19 * cuts.FRAME]
    require(cuts.summarize(eligible) == gap["raw"], "gap608_inventory")
    combined = cuts.best_intervals(eligible)
    require(cuts.summarize(combined) == gap["long_first"]
            and gap["long_first"]["ids_sha256"] == selection["long_first_sorted_ids_sha256"], "long_first")
    prior = set(prior_ids)
    witness = [r for r in combined if r["id"] in prior]
    require(len(witness) == len(prior) == 36 and cuts.summarize(witness) == gap["witness"]
            and cuts.digest(prior_ids) == selection["excluded_witness_sorted_ids_sha256"], "witness_subset")
    remaining = [r for r in combined if r["id"] not in prior]
    blocks = allocate(remaining, selection)
    panel = blocks["A"] + blocks["B"]
    disjoint(panel, witness)
    result = summary(panel)
    limit = packet_limit(gap["long_first"], selection)
    require(result["windows"] == selection["windows_per_arm"] == 24
            and result["packets"] <= limit, "panel_budget")
    return {
        "inventory": len(rows), "gap608": len(eligible), "disjoint": len(combined),
        "gap608_overlap_pairs": gap["raw"]["overlap_pairs"], "max_packets_per_arm": limit,
        "excluded_witness": len(prior), "remaining": len(remaining), "remaining_by_site": strata(remaining),
        "disjoint_sorted_ids_sha256": gap["long_first"]["ids_sha256"],
        "excluded_witness_sorted_ids_sha256": cuts.digest(prior_ids),
        "blocks": {k: summary(v) for k, v in blocks.items()}, "panel": result,
        "exposure": exposure(panel, witness, ami["coverage"]["candidates"], len(rows)),
    }
