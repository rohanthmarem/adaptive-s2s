if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel

STUDIES = {
    "action": (
        "action_repeat_validation",
        {
            "plan": "reply_batch_audit_plan",
            "original_plan": "action_seed_plan",
            "failed_check": "action_seed_equality_stop",
            "predictions": "action_repeat_predictions",
        },
    ),
    "reft": (
        "thinking_reft_replay_validation",
        {
            "plan": "thinking_reft_plan_v2",
            "replay": "thinking_reft_replay_plan",
            "initial_failure": "thinking_reft_initialization_stop",
            "predictions": "thinking_reft_replay_predictions",
        },
    ),
}
REFERENCE = {"action": "action", "reft": "context"}
TITLES = {"action": "Speech token initialization", "reft": "Hidden-state update"}
SCOPES = {
    "action": "post_hoc_reused_validation_only_after_failed_equality",
    "reft": "reused_validation_only",
}
ROUTES = {
    "gated": "297M",
    "wide": "178M",
    "oracle": "Reference labels",
    "permuted_gated": "Shuffled speech",
    "swapped_gated": "Swapped cues",
}
HEADS = {
    "action": {
        "action": "Response actions",
        "rotated": "Rotated labels",
        "vocabulary": "Random tokens",
        "gaussian": "Random vectors",
        "exchange": "Reversed training",
        "untrained": "Before tuning",
        "zero": "Disabled",
    },
    "reft": {
        "context": "Context dependent",
        "shift": "Constant per tone",
        "exchange": "Reversed training",
        "pooled": "Shared across tones",
        "context_at_mean": "Mean context",
        "zero": "Disabled",
    },
}
COHORT = {
    "pairs": 30,
    "speakers": 13,
    "scripts": 2,
    "clips": 50,
    "expressive_pairs": 11,
    "replies": 9,
}
COLUMNS = ["Both ranked", "Both generated · chrF"]


def counts(group, n):
    if (
        group["pairs"] != n
        or any(type(v) is not int or not 0 <= v <= n for v in group.values())
        or group["free"] + group["same"] > n
    ):
        raise ValueError("Inconsistent matched response counts")


def check_route(key, item):
    counts(item["primary"], 30)
    counts(item["expressive"], 11)
    blocks = item["scripts"]
    counts(blocks["0"], 13)
    counts(blocks["1"], 17)
    if set(blocks) != {"0", "1"} or any(
        blocks["0"][name] + blocks["1"][name] != count for name, count in item["primary"].items()
    ):
        raise ValueError("Script totals differ")
    if key == "swapped_gated":
        if "clips" in item:
            raise ValueError("Swapped speech is a pair comparison")
    else:
        hits = {"gated": 39, "wide": 37, "oracle": 50, "permuted_gated": 11}
        if item["clips"]["total"] != 50 or item["clips"]["recognized"] != hits[key]:
            raise ValueError("Different recording cohort")


def validate(root, study, report):
    for key, source in STUDIES[study][1].items():
        verify(root, source, report[key])
    gate, z = report["gate"], report["zero"]
    if (
        report["cohort"] != COHORT
        or report["scope"] != SCOPES[study]
        or gate["passed"] is not False
        or gate["promote"] is not False
        or all(gate["checks"].values())
        or not gate["checks"]["complete"]
        or set(report["arms"]) != set(HEADS[study])
        or z["comparisons"] != 16
        or z["targets"] != 9
        or z["rows"] != 5
        or z["positions"] != 5
        or z["greedy_ids_equal"] is not True
        or z["greedy_lengths_equal"] is not True
        or not 0 <= z["max_abs_difference"] <= z["max_range"] <= 1e-4
        or z["unequal_to_first"] != {"action": 6, "reft": 4}[study]
    ):
        raise ValueError("Changed validation or disabled control")
    if (
        study == "reft"
        and report["initialization_replay"]["status"]
        != "exact_trainer_draws_and_checked_local_replay"
    ):
        raise ValueError("Initialization was not reproduced")
    for arm in report["arms"].values():
        if set(arm["routes"]) != set(ROUTES):
            raise ValueError("Incomplete speech controls")
        for key, item in arm["routes"].items():
            check_route(key, item)


def row(name, label, item):
    a = item["primary"]
    return entry(name, label, [a["both"] / 30, a["free"] / 30], f"{a['both']}/30 · {a['free']}/30")


def panels(root):
    charts = []
    for study, (file, _) in STUDIES.items():
        if not (root / (file + ".json")).exists():
            continue
        report = read(root, file)
        validate(root, study, report)
        scores = report["arms"]
        arms = HEADS[study]
        primary = REFERENCE[study]
        values = [row(key, title, scores[key]["routes"]["gated"]) for key, title in arms.items()]
        routes = [row(key, title, scores[primary]["routes"][key]) for key, title in ROUTES.items()]
        charts.append(panel(study + "_dev", TITLES[study], values, COLUMNS, reference=primary))
        charts.append(
            panel(
                study + "_dev_controls",
                TITLES[study] + " · cues",
                routes,
                COLUMNS,
                reference="gated",
            )
        )
        if study == "reft":
            by_script = []
            for key, title in arms.items():
                split = scores[key]["routes"]["gated"]["scripts"]
                first, second = (split[k]["both"] for k in ("0", "1"))
                by_script.append(
                    entry(key, title, [first / 13, second / 17], f"{first}/13 · {second}/17")
                )
            charts.append(
                panel(
                    "reft_dev_scripts",
                    "Both ranked by script",
                    by_script,
                    ["Script A", "Script B"],
                    reference=primary,
                )
            )
    return charts
