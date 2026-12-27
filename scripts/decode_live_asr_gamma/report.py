from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import decode_live_asr_metrics as metrics
import decode_live_asr_panel as panel
import decode_live_asr_report as original
import decode_live_asr_study as first
from spoken_reasoning import digest, write_json

from . import design as d
from . import diagnostics, receipts, timing


def totals(rows, key):
    sums = Counter()
    for row in rows:
        sums.update(row[key])
    return dict(sums)


def summarize(rows):
    s = metrics.summary(rows)
    c = s["counts"]
    s["edits"] = totals(rows, "edits")
    s["status"] = dict(Counter(r["status"] for r in rows))
    s["rates"].update(
        edge_given_match=metrics.rate(c["both"], c["matched"]),
        clock_given_match=metrics.rate(c["alignment_count"], c["matched"]),
        timed_reference_coverage=metrics.rate(c["alignment_count"], c["ref"]),
        last_retained=s["edits"]["last_word_retained"] / len(rows),
        last_retained_at_end=s["edits"]["last_word_ends_transcript"] / len(rows),
    )
    s["ms"].update({k: metrics.distribution([r["costs"][k] for r in rows]) for k in timing.DETAILS})
    pad_ms = panel.PAD * 1000 / panel.SR
    for name, k in (("final_from_lexical_end", "ready"), ("text_from_lexical_end", "text_ready")):
        s["ms"][name] = metrics.distribution([pad_ms + (r["ms"] | r["costs"])[k] for r in rows])
    seconds = sum(r["samples"] for r in rows) / panel.SR
    s["audio_s"] = seconds
    s["cpu_per_audio"] = s["ms"]["cpu"]["total"] / (1000 * seconds)
    s["blocks"] = sum(r["costs"]["frames"] for r in rows)
    s["slow_blocks"] = sum(r["costs"]["slow_frames"] for r in rows)
    s["native_moonshine_word_intervals"] = sum(r["costs"]["native_intervals"] for r in rows)
    s["paced_clips"] = sum(r["costs"]["paced"] for r in rows)
    if "character_both" in rows[0]:
        s["character_both"] = sum(r["character_both"] for r in rows)
        s["rates"]["character_edge"] = s["character_both"] / c["ref"]
    if "local" in rows[0]:
        detail = totals(rows, "local")
        s["local"] = detail | {"recall": metrics.rate(detail["matches"], detail["references"])}
    return s


def subset(rows, scope):
    if scope == "all":
        return rows
    if scope == "main":
        return [r for r in rows if r["kind"] != "brief"]
    return [r for r in rows if r["kind"] == scope]


def paired(reference, alternative):
    return metrics.paired(reference, alternative) | {
        "common_words": diagnostics.common_words(reference, alternative)
    }


def startup(runs):
    combined = max(
        max(r["sampled_peak_mib"] * 2**20, r["worker_peak_bytes"], r["sum_rss_bytes"]) + r["supervisor_bytes"]
        for r in runs
    )
    return {
        "combined_peak_mib": combined / 2**20,
        "including_audits_and_scoring_wall_s": sum(r["elapsed_s"] for r in runs),
        "worker_cpu_through_scoring_s": sum(r["process_cpu_ms"] for r in runs) / 1000,
        "start_to_ready_ms": [r["ready_ms"] for r in runs],
        "start_to_ready_cpu_ms": [r["ready_cpu_ms"] for r in runs],
    }


def compare(records, runs, audits):
    systems = {}
    for arm, rows in records.items():
        sections = {"startup": startup([r for r in runs if r["arm"] == arm])}
        for name, scope in [
            ("main", "main"),
            ("brief", "brief"),
            ("all", "all"),
            ("under_6s", "main"),
            ("6_to_10s", "long"),
        ]:
            view = [r for r in rows if r["kind"] == "main"] if name == "under_6s" else subset(rows, scope)
            if not view:
                continue
            info = summarize(view)
            if name in ("brief", "main") and arm != "live":
                info["vs_live"] = paired(subset(records["live"], scope), view)
                if arm != "default" and name == "main":
                    info["vs_default"] = paired(subset(records["default"], scope), view)
            sections[name] = info
        systems[arm] = sections
    gates = {}
    for arm in d.CLOCKS:
        if arm not in systems:
            continue
        tests = metrics.gate(systems["live"], systems[arm], systems["default"])
        passed = all(x["same_output"] for x in audits if x["arm"] == arm)
        tests.update(paced_output_parity=passed, promotion=tests["general"] and passed)
        gates[arm] = tests

    def rank(arm):
        s = systems[arm]["main"]
        g = gates[arm]
        return (
            not g["promotion"],
            not g["default_speed"],
            s["rates"]["wer"],
            s["ms"]["ready"]["p95"],
            s["ms"]["cpu"]["total"],
            s["ms"]["ready"]["median"],
            arm,
        )

    eligible = [a for a, g in gates.items() if g["screen"]]
    return {"systems": systems, "gates": gates, "selected": min(eligible, key=rank) if eligible else None}


def expected(phase, systems):
    if phase == d.EXTERNAL:
        data = panel.read(d.hcrc.DATA)
        spec = (
            data["main"]["words"],
            data["main"]["primary_fillers"],
            data["main"]["short"],
            data["brief"]["words"],
        )
    else:
        data = panel.read(panel.DATA)["panels"][phase]
        spec = (data["main_words"], data["main_filled_pauses"], data["main_short"], data["brief_words"])
    for arm, sections in systems.items():
        c = sections["main"]["counts"]
        if spec != (c["ref"], c["fillers"], c["short"], sections["brief"]["counts"]["ref"]):
            raise ValueError("Missing registered references")
        if phase == d.EXTERNAL and sections["main"]["local"]["references"] != data["main"]["local_fillers"]:
            raise ValueError("Changed local filler evidence")
        if phase != d.DEV and arm in d.CLOCKS and sections["all"]["paced_clips"] != len(data["rows"]):
            raise ValueError("Incomplete paced testing")


def parity(a, b):
    if [(r["id"], r["team"]) for r in a] != [(r["id"], r["team"]) for r in b]:
        raise ValueError("Wrong control pairing")
    return {
        "clips": len(a),
        "same_text": sum(r["text_digest"] == s["text_digest"] for r, s in zip(a, b, strict=True)),
        "same_output": sum(r["output_digest"] == s["output_digest"] for r, s in zip(a, b, strict=True)),
    }


def prior_records(name):
    source = panel.read(panel.ROOT / "development.json")
    result = []
    for block in (0, 1):
        path = first.path_of(d.DEV, block, name)
        if source["files"][str(path)] != digest(path):
            raise ValueError("Changed development comparison")
        result.extend(original.load(d.DEV, block, name)[1])
    return result


def results(phase, chosen):
    files = {}
    runs = []
    probes = []
    records = defaultdict(list)
    for block, arm in d.order(phase, chosen):
        meta, rows = receipts.load(phase, block, arm)
        path = d.receipt(phase, block, arm)
        files[str(path)] = digest(path)
        runs.append(
            meta["guard"]
            | meta["warmup"]
            | {"worker_peak_bytes": meta["peak"], "process_cpu_ms": meta["process_cpu_ms"]}
        )
        for probe in meta["paced"]:
            row = next(r for r in rows if r["id"] == probe["id"])
            probes.append(probe | {"arm": arm, "estimated_ready_ms": row["ms"]["ready"]})
        records[arm].extend(rows)
    result = compare(records, runs, probes)
    expected(phase, result["systems"])
    repeated = {"controls": parity(records["live"], records["default"])}
    if phase == d.DEV:
        repeated["text_only_vs_clocked"] = parity(records["text_only"], records["gamma_text"])
        for name in d.CONTROLS:
            repeated["prior_" + name] = parity(prior_records(name), records[name])
        repeated["prior_feed"] = parity(prior_records("feed"), records["gamma_native"])
    else:
        result["gates"][chosen]["paced_output_parity"] = None
        if not previous_parity(chosen):
            result["gates"][chosen]["promotion"] = False
    return result | {
        "stage": phase,
        "chosen_before_stage": chosen,
        "seal": digest(d.SEAL),
        "files": files,
        "paired_digests": repeated,
        "runs": runs,
        "paced": probes,
        "prior_reports": {k: digest(d.result(k)) for k in d.PHASES[: d.PHASES.index(phase)]},
        "exposure": digest(d.exposure.OUT) if phase != d.EXTERNAL else digest(d.hcrc.DATA),
    }


def previous_parity(chosen):
    return panel.read(d.result(d.DEV))["gates"][chosen]["paced_output_parity"]


def prior_choice(phase):
    if phase == d.DEV:
        return None
    preceding = verify(d.DEV if phase == d.HELD else d.HELD)
    chosen = preceding["selected"]
    if chosen not in d.CLOCKS:
        raise ValueError("Prior stage did not qualify a candidate")
    return chosen


def verify(phase):
    d.confirm()
    chosen = prior_choice(phase)
    output = results(phase, chosen)
    if output != panel.read(d.result(phase)):
        raise ValueError("Changed registered result")
    return output


def display(result):
    print(result["stage"], "selected", result["selected"], "sha256", digest(d.result(result["stage"])))
    for name, sections in result["systems"].items():
        z = sections["main"]
        print(
            name,
            "WER, edge, short, filler, median, p95",
            *[round(z["rates"][k], 4) for k in ("wer", "edge", "short", "filler")],
            *[round(z["ms"]["ready"][k], 2) for k in ("median", "p95")],
            z["status"],
            result["gates"].get(name),
        )


def publish(phase, chosen):
    dest = d.result(phase)
    if dest.exists():
        raise FileExistsError(dest)
    write_json(dest, results(phase, chosen))
    display(verify(phase))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=d.PHASES)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        d.inputs(args.stage)
    display(verify(args.stage))
