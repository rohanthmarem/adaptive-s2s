import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


SHA256 = "ecf2e5cda17c0880eb59a68db2c3b1dc91f60c3b70ce54fe34bfc9f72fca9d81"
SUITES = {
    "ASR encoder timing on M5": (
        "d53_deadlines", "d53_partition", "d53_excess", "d53_endpoint", "d53_cpu", "d53_preview",
    ),
}
LABELS = {"wheel": "Stock wheel", "rebuilt": "Rebuilt", "staged": "Stage only", "early": "Stage + early encoder"}
SLOTS = {"eligible": 15, "anterior": 15, "other": 362}
FAILURES = {
    "identity": "identity", "misses": "misses", "excess": "lateness", "paired": "pairs", "worst": "worst lateness",
    "median_eof": "median end", "worst_eof": "worst end", "turn_cpu": "turn CPU", "workers_cpu": "worker CPU",
    "foreground": "foreground", "either": "either clock", "eligible_misses": "target misses",
    "eligible_excess": "target lateness", "anterior": "preceding packet", "other": "other packets",
    "new_anterior": "new preceding misses",
}


def decision(data):
    rows, comparisons = data["arms"], data["comparisons"]
    if not (
        data["study"] == "D53" and data["asr_only"] is True and data["promotion"] is False
        and data["causal_replay"] is True and data["exposed_inputs"] == 4 and data["samples_per_arm"] == 504800
        and data["exposure"]["previous_asr_panels"] is True and data["exposure"]["gamma232_ssl"] == "all selected samples"
        and data["packet_count_per_arm"] == 396 and data["origin"] == "scheduled_end_of_input"
        and data["completion_origin"] == "scheduled_packet_arrival" and set(rows) == set(LABELS)
        and set(comparisons) == set(LABELS) - {"early"}
    ):
        raise ValueError("Changed D53 scope")
    for arm, row in rows.items():
        groups, events = row["groups"], row["events"]
        if not (
            row["deadlines"] == 392 and {k: v["n"] for k, v in groups.items()} == SLOTS
            and all(row[k] == sum(g[k] for g in groups.values())
                    for k in ("misses", "foreground_misses", "either_misses", "excess_ns"))
            and row["turn_cpu_ns"] == row["owner_cpu_ns"] + row["foreground_cpu_ns"] + row["residual_cpu_ns"]
            and events["private"] == events["committed"] + events["discarded"] <= 15
            and events["discarded"] == events["additional_encodes"] == sum(row["discard_reasons"].values())
            and row["ready_by_consumption"] == events["committed"]
            and row["ready_by_scheduled_demand_min"] == max(0, events["committed"] - groups["anterior"]["misses"])
            and (arm == "early" or events["private"] == 0)
        ):
            raise ValueError("Changed D53 counters")
    failures = set()
    for arm, check in comparisons.items():
        failed = set(check["failed"])
        if not (
            failed <= set(FAILURES) and check["identity"] is (check["mismatches"] == 0) is ("identity" not in failed)
            and check["misses_delta"] == check["new_misses"] - check["rescued_misses"]
            == rows["early"]["misses"] - rows[arm]["misses"]
            and all(check[k + "_delta_ns"] == rows["early"][k + "_ns"] - rows[arm][k + "_ns"]
                    for k in ("turn_cpu", "workers_cpu"))
        ):
            raise ValueError("Changed D53 comparison")
        failures.update(FAILURES[k] for k in failed)
    if data["substitution"] is not (rows["early"]["events"]["committed"] == 15):
        raise ValueError("Changed D53 substitutions")
    if not data["substitution"]:
        failures.add("incomplete substitution")
    if data["inconclusive"] is not any(not pair["positive_denominator"] for pair in comparisons.values()):
        raise ValueError("Changed D53 denominator")
    if data["inconclusive"]:
        failures.add("zero control denominator")
    if data["qualified"] is not (not failures):
        raise ValueError("Changed D53 selection")
    return "ASR screen passed" if not failures else "ASR screen failed · " + ", ".join(sorted(failures))


def pages(data):
    verdict = decision(data)
    missed, partition, excess, endpoint, cpu, preview = [], [], [], [], [], []
    for arm, label in LABELS.items():
        row, pair = data["arms"][arm], data["comparisons"].get(arm)
        groups = row["groups"]
        gap = timing = cost = verdict
        if pair:
            gap = (f'Early vs {label} · {pair["rescued_misses"]} recovered · {pair["new_misses"]} new'
                   f' · net {pair["misses_delta"]:+d}')
            timing = (f'Early minus {label} · paired ASR p50 {pair["paired_eof_p50_ns"]/1e6:+.2f} ms'
                      f' · worst {pair["paired_eof_worst_ns"]/1e6:+.2f} ms · {pair["mismatches"]}/4 mismatches')
            cost = (f'Early minus {label} · paired turn CPU p50 {pair["paired_cpu_p50_ns"]/1e6:+.2f} ms'
                    f' · total {pair["turn_cpu_delta_ns"]/1e9:+.3f} s · workers {pair["workers_cpu_delta_ns"]/1e9:+.3f} s')
        missed.append(entry(arm, label, [row[k] / 392 for k in ("misses", "foreground_misses", "either_misses")],
                            f'{row["misses"]}/392 ASR · 4 exposed AMI clips · {gap}'))
        partition.append(entry(arm, label, [groups[k]["misses"] / n for k, n in SLOTS.items()],
                               " · ".join(f'{groups[k]["misses"]}/{n} · {groups[k]["excess_ns"]/1e6:.2f} ms'
                                          for k, n in SLOTS.items())))
        excess.append(entry(arm, label, [row[k] / 1e6 for k in ("excess_ns", "worst_ns", "completion_p95_ns")],
                            "392 gaps · completion from scheduled arrival over all 396 packets"))
        endpoint.append(entry(arm, label, [row[k] / 1e6 for k in ("eof_p50_ns", "eof_worst_ns", "setup_p50_ns")], timing))
        cpu.append(entry(arm, label, [row[k] / 1e9 for k in (
            "turn_cpu_ns", "owner_cpu_ns", "foreground_cpu_ns", "residual_cpu_ns",
            "workers_cpu_ns", "workers_wall_ns", "workers_import_ns",
        )], cost))
        if arm != "wheel":
            events = row["events"]
            detail = f'{row["encoder_calls"]} encoder calls · 0/15 launched'
            if arm == "early":
                detail = (f'{row["encoder_calls"]} encoder calls · {events["private"]}/15 launched'
                          f' · {events["committed"]} consumed · {events["discarded"]} discarded'
                          f' · {row["ready_by_consumption"]} ready by use'
                          f' · ≥{row["ready_by_scheduled_demand_min"]} by scheduled demand'
                          f' · {row["discard_reasons"]["reason_unrecorded"]} discards without reason code')
            preview.append(entry(arm, label, [events[k] / 15 for k in ("private", "committed", "discarded", "additional_encodes")],
                                 detail))
    return [
        panel("d53_deadlines", "D53 · Missed next packet", missed,
              ["ASR ↓", "Foreground ↓", "Either ↓"], reference="staged"),
        panel("d53_partition", "D53 · Misses by packet position", partition,
              ["Target · 15 ↓", "Preceding · 15 ↓", "Other · 362 ↓"], reference="staged"),
        panel("d53_excess", "D53 · Packet timing", excess,
              ["Total lateness ↓", "Worst lateness ↓", "Completion p95 ↓"], "ms", "staged"),
        panel("d53_endpoint", "D53 · Scheduled end to ASR", endpoint,
              ["Recognition p50 ↓", "Recognition worst ↓", "Separate setup p50 ↓"], "ms", "staged"),
        panel("d53_cpu", "D53 · Four turns · ASR only", cpu,
              ["Turn CPU ↓", "Owner CPU", "Foreground CPU", "Remaining CPU",
               "Full worker CPU", "Full worker wall", "Worker imports"], "seconds", "staged"),
        panel("d53_preview", "D53 · Early encoder work · 15 opportunities", preview,
              ["Launched", "Consumed", "Discarded", "Additional encodes"], reference="staged"),
    ]


def panels(root):
    path = root / "../decode/d53/summary.json"
    if not path.exists():
        return []
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Different chart source d53")
    return pages(json.loads(raw))
