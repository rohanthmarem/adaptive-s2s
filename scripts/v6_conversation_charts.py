if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


SUITES = {
    "Tone in generated replies": (
        "tone_dev",
        "tone_branch_dev",
        "tone_later",
        "tone_fusion_dev",
        "tone_stop_dev",
    ),
    "Following a preference": (
        "reversal_dev",
        "ground_dev",
        "rule_dev",
        "license_dev",
        "free_dev",
    ),
    "Prefix reuse": ("decode_prefill", "decode_cost"),
}
REPORTS = {
    "tone_readout": "107af11f549adf9ac3add50a7665d4ced666b642bcb732fa97d9634ff85ae707",
    "tone_branch": "7cc3a1d16426f4ff89a57e7cbc1c4761cc246e198dd744a4bdcbf02f676b11fd",
    "tone_fusion": "1cc8fca4031c2c2d4b6517f4c5d8b491a09d9ba5747b5c45b76f164e55849e87",
    "tone_attention": "61169a4c4bc6f7c4e49d7a11dd20201c9d3b1b930dbda5596e07b7ab78e77812",
    "reversal": "d4f2d3a7c8bbacb6358a9435ef859a936f35023d4352b6a48f90f5a72483388b",
    "grounded": "6b27920e862266343f939afbe67d39692bf9fb401248d8f8a2451a1692ee1b88",
    "rule_transfer": "bb08def6ab15ec17fb7bba720578bde0cfc8be5020d0d43c10c6aa4ca624d905",
    "choice": "9cf04bbdb4cc7bf3b514738948fd2e8c3fd1a182910262fa6ec502474bb8e398",
    "free_reply": "c07307560dd1892dd0ee063880e1e4545bb78c4f37cfa0fb401e3dddcea1f853",
    "tone_prefix": "1757e4fbf3dc16f5d779fd8077642a0849d362c2f4cda527b291295e1441686f",
    "prefix_reuse": "584b026e153b175bf12db6387fe0704906890a24202a7a07306d9b2d57d218e0",
}


def heads(data, names, measure, detail):
    return [entry(key, name, measure(data[key]), detail) for key, name in names.items()]


def tone(data):
    rows = []
    for key, tag, title, arms in [
        (
            "tone_readout",
            "tone_dev",
            "P36 · Two different answers",
            {
                "context": "Context readout",
                "static": "Static readout",
                "shuffled": "Shuffled metadata",
                "zero": "Disabled",
            },
        ),
        (
            "tone_branch",
            "tone_branch_dev",
            "Extra branch · Cue control",
            {"context": "Original", "branch": "Extra branch", "rotated": "Rotated cue"},
        ),
        (
            "tone_attention",
            "tone_later",
            "P40 · After the first eight tokens",
            {
                "context": "Attention",
                "shuffled": "Shuffled metadata",
                "shared": "Shared cue",
                "final_only": "Last layer only",
                "readout": "P36 readout",
                "zero": "Disabled",
            },
        ),
    ]:
        if key not in data:
            continue
        metrics = data[key]["metrics"]
        cols = ["likelihood", "overlap"]
        labels = ["Both ranked", "Both closer · chrF"]
        if key == "tone_attention":
            cols = ["window", *cols]
            labels = ["Both · tokens 9–32", *labels]
        entries = [
            entry(
                k, name, [metrics[c]["arms"][k]["both"] for c in cols], "438 cue pairs"
            )
            for k, name in arms.items()
        ]
        rows.append(
            panel(
                tag,
                title,
                entries,
                labels,
                reference="readout" if key == "tone_attention" else "context",
            )
        )
    if {"tone_fusion", "tone_prefix"} <= data.keys():
        rows.extend(handoff(data["tone_fusion"], data["tone_prefix"]))
    return rows


def handoff(fusion, handoff_run):
    matched = []
    ends = []
    for key, title, d, a in [
        ("p40", "P40 · Attention", handoff_run, "p40"),
        ("p42", "P42 · Full update", fusion, "fusion"),
        ("p47", "P47 · First 32 tokens", handoff_run, "fusion"),
        ("shifted", "P47 · Shifted cue", handoff_run, "shifted"),
    ]:
        m = d["metrics"]
        v = d["diagnostics"]["arms"][a]
        matched.append(
            entry(
                key,
                title,
                [m[c]["arms"][a]["both"] for c in ("overlap", "window")],
                "438 cue pairs",
            )
        )
        ends.append(
            entry(
                key,
                title,
                [v["lexical_stop"], v["trigram_repetition"]],
                f"{v['lexical_stop_count']}/{v['replies']} replies ended",
            )
        )
    return [
        panel(
            "tone_fusion_dev",
            "P47 · Reference overlap",
            matched,
            ["Both · full reply", "Both · tokens 9–32"],
            reference="p40",
        ),
        panel(
            "tone_stop_dev",
            "P47 · Endings and repetition",
            ends,
            ["Natural ending ↑", "Repeated trigrams ↓"],
            reference="p40",
        ),
    ]


def preference(data):
    panels = []
    if "reversal" in data:
        arms = data["reversal"]["results"]["arms"]
        entries = heads(
            arms,
            {
                "base": "Frozen",
                "ce": "Supervised",
                "dpo": "Preference tuning",
                "no_cue": "Cue absent",
            },
            lambda a: [a["cross"]["quartets"] / 32, a["cross"]["strict"] / 128],
            "32 histories · 128 turns",
        )
        panels.append(
            panel(
                "reversal_dev",
                "P41 · Changing an instruction",
                entries,
                ["All four correct", "Individual replies"],
                reference="ce",
            )
        )
    if "grounded" in data:
        arms = data["grounded"]["result"]["arms"]

        def decision(a):
            held = a["mean"]["slices"]["both"]
            return [
                held["wins"] / held["groups"],
                held["cross"]["accuracy"],
                a["mean"]["no_tag"]["accuracy"],
            ]

        entries = heads(
            arms,
            {
                "attention": "Attention",
                "mean": "Mean pooling",
                "shuffled": "Shuffled",
                "no_cue": "Cue absent",
                "no_rule": "Rule absent",
                "base": "Frozen",
            },
            decision,
            "12 new histories · 64 fallback turns",
        )
        panels.append(
            panel(
                "ground_dev",
                "P43 · New topics and wording",
                entries,
                ["All eight correct", "Individual decisions", "No tag · all topics"],
                reference="mean",
            )
        )
    if "rule_transfer" in data:
        arms = data["rule_transfer"]["result"]["arms"]
        entries = heads(
            arms,
            {
                "attention": "Attention",
                "reader": "Lightweight reader",
                "mean": "Mean pooling",
                "shuffled": "Shuffled",
                "no_rule": "Rule absent",
                "swapped": "Opposite cue",
            },
            lambda a: [
                a["mean"]["cross"]["win_rate"],
                a["mean"]["cross"]["accuracy"],
                a["mean"]["override"]["accuracy"],
            ],
            "48 histories · 3 seeds",
        )
        panels.append(
            panel(
                "rule_dev",
                "P44 · Written rules",
                entries,
                ["All eight correct", "Individual decisions", "Explicit overrides"],
                reference="reader",
            )
        )
    if "choice" in data:
        attention = data["choice"]["result"]["scorers"]["attention"]
        arms = {key: v["observed"] for key, v in attention["encoders"].items()}
        arms["oracle"] = attention["reference"]["oracle"]
        entries = heads(
            arms,
            {
                "small": "10M",
                "guided_medium232": "178M",
                "gated": "297M",
                "late": "297M · Later layers",
                "pair": "24 layers",
                "oracle": "Requested labels",
            },
            lambda a: [
                a["metrics"][key]["rate"] for key in ("strict4", "licensed", "fixed")
            ],
            "18 actors",
        )
        entries[-1]["detail"] = "Labels supplied directly"
        panels.append(
            panel(
                "license_dev",
                "P45 · Which topic allows tone?",
                entries,
                ["All four correct", "Tone allowed", "Fixed answer"],
                reference="gated",
            )
        )
    if "free_reply" in data:
        arms = data["free_reply"]["result"]["arms"]
        entries = heads(
            arms,
            {
                "plain": "Plain generator",
                "attention": "Predicted action",
                "mean": "Mean pooling",
                "shuffled": "Shuffled",
                "oracle": "Correct action",
            },
            lambda a: [
                a["cross"]["win_rate"],
                a["cross"]["accuracy"],
                a["cross"]["overclarify"] / a["cross"]["rows"],
            ],
            "32 histories · 384 replies",
        )
        panels.append(
            panel(
                "free_dev",
                "P46 · Generating the answer",
                entries,
                ["All twelve correct", "Individual replies", "Unneeded questions ↓"],
                reference="plain",
            )
        )
    return panels


def reuse(root):
    if not (root / "result.json").is_file():
        return []
    verify(root, "result", REPORTS["prefix_reuse"])
    data = read(root, "result")
    verify(root, "plan", data["protocol"])
    v = data["summary"]
    warm = []
    charged = []
    for prefix, key, label, payment in (
        ("A", "full", "Full prompt", ""),
        ("B", "cached", "Reused prefix", "_charged"),
    ):
        timing = v[prefix + "_ttft"]
        warm.append(
            entry(key, label, [timing["p50_ms"], timing["p95_ms"]], "24 turns · warm")
        )
        values = [
            v[f"{count}_{prefix}{payment}_ns"] / 1e9
            for count in ("first_use", "two_uses")
        ]
        charged.append(entry(key, label, values, "12 histories · summed"))
    return [
        panel(
            "decode_prefill",
            "D35 · Warm first token",
            warm,
            ["Median ↓", "95th percentile ↓"],
            "ms",
            "full",
        ),
        panel(
            "decode_cost",
            "D35 · Including cache setup",
            charged,
            ["First use ↓", "Two uses ↓"],
            "seconds",
            "full",
        ),
    ]


def panels(root):
    data = {}
    for key, digest in REPORTS.items():
        name = key + "_validation"
        if key == "prefix_reuse" or not (root / f"{name}.json").is_file():
            continue
        verify(root, name, digest)
        report = read(root, name)
        verify(root, key + "_predictions", report["predictions"])
        data[key] = report
    return (
        tone(data) + preference(data) + reuse(root.parent / "decode" / "prefix_reuse")
    )
