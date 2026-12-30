import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


REPORTS = {
    "d51": "4b9814ca1c9b780e6925e2cfc68ef62460e48c44fdde19be1582c38f8ad1ab66",
    "d52": "ee7e76812b4a7256f7c398bc34e084a775aed30ad16866e2fa23a5c300f1535c",
}
SUITES = {
    "ASR staging on M5": tuple(
        f"{prefix}_{key}" for prefix in REPORTS for key in ("deadlines", "excess", "endpoint", "cpu")
    ),
}
LABELS = {"wheel": "Stock wheel", "rebuilt": "Rebuilt", "parked": "Park only",
          "staged": "Stage only", "parked_staged": "Stage + park"}
GATES = {
    "identity": "identity", "turn_cpu": "turn CPU", "misses": "misses", "excess": "excess",
    "paired": "pairs", "worst": "worst excess", "median_eof": "median end", "worst_eof": "worst end",
    "foreground": "foreground",
}


def pages(data):
    study, arms, checks = data["study"], data["arms"], data["comparisons"]
    if study == "D51":
        order, baseline = ("wheel", "rebuilt", "staged"), "wheel"
    elif study == "D52":
        order, baseline = ("wheel", "rebuilt", "parked", "staged", "parked_staged"), "staged"
    else:
        raise ValueError("Unknown ASR study")
    if not (
        data["asr_only"] is True and data["promotion"] is False and data["exposed_inputs"] == 4
        and data["samples_per_arm"] == 504800 and data["packet_count_per_arm"] == 396
        and data["origin"] == "scheduled_end_of_input" and data["completion_origin"] == "scheduled_packet_arrival"
        and data["exposure"]["previous_asr_panels"] is True and data["exposure"]["gamma232_ssl"] == "all selected samples"
        and set(arms) == set(order) and set(checks) == set(order[:-1])
        and data["qualified"] is all(not check["failed"] for check in checks.values())
        and all(check["identity"] is (check["mismatches"] == 0) is ("identity" not in check["failed"])
                for check in checks.values())
    ):
        raise ValueError("Changed ASR scope or decision")
    candidate = order[-1]
    failures = sorted({GATES[name] for pair in checks.values() for name in pair["failed"]})
    status = "ASR screen passed" if not failures else "ASR screen failed · " + ", ".join(failures)
    deadlines, excess, endpoint, cost = [], [], [], []
    for arm in order:
        row, label = arms[arm], LABELS[arm]
        n, misses, front = row["deadlines"], row["misses"], row["foreground_misses"]
        if n != 392 or row["turn_cpu_ns"] != sum(row[k] for k in ("owner_cpu_ns", "foreground_cpu_ns", "residual_cpu_ns")):
            raise ValueError("Changed ASR denominator or CPU attribution")
        pair = checks.get(arm)
        timing = attribution = status
        if pair:
            timing = (f'{LABELS[candidate]} minus {label} · paired end p50 {pair["paired_eof_p50_ns"]/1e6:+.2f} ms'
                      f' · worst {pair["paired_eof_worst_ns"]/1e6:+.2f} ms · {pair["mismatches"]}/4 mismatches')
            ratio = 100 * (arms[candidate]["turn_cpu_ns"] / row["turn_cpu_ns"] - 1)
            attribution = f'{LABELS[candidate]} vs {label} · turn CPU {ratio:+.2f}%'
        deadlines.append(entry(arm, label, [misses / n, front / n],
                               f"{misses}/{n} ASR · {front}/{n} foreground · 4 exposed AMI clips"))
        excess.append(entry(arm, label, [row[k] / 1e6 for k in ("excess_ns", "worst_ns", "completion_p95_ns")],
                            "392 gaps · completion from scheduled arrival over all 396 packets"))
        endpoint.append(entry(arm, label, [row[k] / 1e6 for k in ("eof_p50_ns", "eof_worst_ns", "setup_p50_ns")], timing))
        cost.append(entry(arm, label, [row[k] / 1e9 for k in (
            "turn_cpu_ns", "owner_cpu_ns", "foreground_cpu_ns", "residual_cpu_ns",
            "workers_cpu_ns", "workers_wall_ns", "workers_import_ns",
        )], attribution))
    key = study.lower()
    return [
        panel(f"{key}_deadlines", f"{study} · Missed next packet", deadlines,
              ["ASR ↓", "Foreground ↓"], reference=baseline),
        panel(f"{key}_excess", f"{study} · Packet timing", excess,
              ["Total lateness ↓", "Worst lateness ↓", "Completion p95 ↓"], "ms", baseline),
        panel(f"{key}_endpoint", f"{study} · Scheduled end to ASR", endpoint,
              ["Recognition p50 ↓", "Recognition worst ↓", "Separate setup p50 ↓"], "ms", baseline),
        panel(f"{key}_cpu", f"{study} · Four turns · ASR only", cost,
              ["Turn CPU ↓", "Owner CPU", "Foreground CPU", "Remaining CPU",
               "Full worker CPU", "Full worker wall", "Worker imports"], "seconds", baseline),
    ]


def panels(root):
    output = []
    for prefix in ("d51", "d52"):
        path = root / f"../decode/{prefix}/summary.json"
        if not path.exists():
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != REPORTS.get(prefix):
            raise ValueError(f"Different chart source {prefix}")
        data = json.loads(raw)
        if data["study"] != prefix.upper():
            raise ValueError("Changed ASR study")
        output.extend(pages(data))
    return output
