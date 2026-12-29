import math

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel

DOMAINS = ("equal_domain", "cremad", "ravdess", "italian")
TITLES = ("Mean", "CREMA-D", "RAVDESS", "Italian")
STUDIES = ("listener_reply", "context_reply", "native_code")
FILES = (
    "wf_readout_test",
    "wf_readout_predictions",
    "wf_readout_plan",
    "speaker_view_test",
    "reply_lora_small_test",
    "reply_lora_small_predictions",
    "native_code_readout",
    *(f"{study}_{suffix}" for study in STUDIES for suffix in ("test", "plan", "predictions")),
)
CHOSEN = "gated"
ANCHOR = "guided_medium232"
SOURCES = {
    ANCHOR: "10M · anchor",
    "small": "10M · matched head",
    "wide_delta": "87M · change",
    "adapted_fused": "101M · fused",
    "wide": "178M · five views",
    "raw": "Before adaptation",
    "isolated": "WavLM alone",
    "project": "10M + WavLM",
    CHOSEN: "297M · 4/8/16",
    "shallow": "Layers 4/8/12",
    "late": "Layers 8/12/16",
    "hybrid": "Both backbones",
}


def compare(data, name, metric):
    scores = data["scores"]
    values = [scores[name][d][metric] for d in DOMAINS]
    if not math.isclose(values[0], sum(values[1:]) / 3, abs_tol=1e-7):
        raise ValueError("Wrong domain weights")
    primary = CHOSEN + ".self"
    detail = ""
    if name != primary:
        interval = data["contrasts"][name]["equal_domain"][metric]
        gap = interval["delta"]
        low, high = interval["ci"]
        if (
            not math.isclose(scores[primary]["equal_domain"][metric] - values[0], gap, abs_tol=1e-7)
            or interval["valid"] != 10000
            or not math.isfinite(low)
            or not math.isfinite(high)
            or low > high
        ):
            raise ValueError("Unmatched listener comparison")
        detail = f"297M − {SOURCES[name[:-5]]} · Δ {gap:+.4f} · 95% CI [{low:+.4f}, {high:+.4f}]"
    return entry(name[:-5], SOURCES[name[:-5]], values, detail)


def wave(root):
    measured = read(root, "wf_readout_test")
    verify(root, "wf_readout_plan", measured["plan"])
    verify(root, "wf_readout_predictions", measured["packet"])
    verify(root, "speaker_view_test", measured["prior"])
    prior = read(root, "speaker_view_test")
    primary = measured["primary"]
    data = measured["single"]
    support = [
        (measured["support"][d]["n"], measured["support"][d]["speakers"]) for d in DOMAINS[1:]
    ]
    if (
        support != [(1476, 18), (300, 5), (1334, 88)]
        or primary != "gated.self"
        or data["scores"]["wide.self"] != prior["single"]["scores"]["wide.self"]
    ):
        raise ValueError("Listener control or support changed")
    rows = [compare(data, k + ".self", "listener_ce") for k in SOURCES]
    match = [compare(data, k + ".self", "majority_accuracy") for k in SOURCES]
    history = [
        entry(
            k,
            SOURCES[k],
            [
                data["scores"][k + "." + mode]["equal_domain"]["listener_ce"]
                for mode in ("self", "foreign", "empty", "repeated_current")
            ],
        )
        for k in ("raw", "project", "gated", "shallow", "late", "isolated", "hybrid")
    ]
    return [
        panel(
            "wavlm_loss",
            "Listener loss by corpus",
            rows,
            [s + " ↓" for s in TITLES],
            "loss",
            "wide",
        ),
        panel("wavlm_majority", "Majority agreement", match, list(TITLES), "percent", "wide"),
        panel(
            "wavlm_history",
            "Speaker history",
            history,
            ["Same speaker ↓", "Other speaker ↓", "Empty ↓", "Current repeated ↓"],
            "loss",
            CHOSEN,
        ),
    ]


def trial(root, name, baseline):
    record = read(root, name + "_test")
    for field, suffix in (("lock", "predictions"), ("design", "plan")):
        verify(root, name + "_" + suffix, record[field])
    verify(root, "reply_lora_small_test", record["reference"])
    earlier = read(root, "reply_lora_small_test")
    verify(root, "reply_lora_small_predictions", earlier["lock"])
    if name == "native_code":
        verify(root, "native_code_readout", record["readout"])
    if record["arms"][baseline] != earlier["arms"]["paired"]:
        raise ValueError("Changed 10M reply control")
    return record["arms"]


def matched(inputs, key, label, name=None):
    values = inputs[key]["primary"]
    both, free = values["both"], values["free"]
    if (
        values["pairs"] != 71
        or values["actors"] != 18
        or any(type(x) is not int or not 0 <= x <= 71 for x in (both, free))
    ):
        raise ValueError("Wrong paired reply support")
    return entry(name or key, label, [both / 71, free / 71], f"{both}/71 · {free}/71")


def replies(root):
    compact = trial(root, "listener_reply", "small")
    trained = trial(root, "context_reply", "small")
    tokens = trial(root, "native_code", "legacy")
    baseline = matched(compact, "small", "10M · anchor")
    measured = [
        baseline,
        matched(compact, "compact", "Pooled listener scores"),
        matched(compact, "timing", "Timing · listener", "listener_timing"),
        matched(trained, "wide", "178M · correction"),
        matched(trained, "permuted", "Shuffled features"),
        matched(trained, "timing", "Timing · correction"),
        matched(trained, "text", "Transcript only"),
    ]
    code = [
        baseline,
        matched(tokens, "guided_medium232", "10M · tokens"),
        matched(tokens, "mv_wide", "178M · tokens"),
        matched(tokens, "wf_gated", "297M · tokens"),
        matched(tokens, "oracle", "Known delivery"),
        matched(tokens, "uniform", "Uniform loss"),
        matched(tokens, "permuted", "Shuffled delivery"),
        matched(tokens, "reverse", "Random label swap"),
        matched(tokens, "zero", "Zero"),
    ]
    metrics = ["Both ranked", "Both generated · chrF"]
    return [
        panel("reply_ablation", "Matching both replies", measured, metrics, "percent", "small"),
        panel("reply_tokens", "Native audio slots", code, metrics, "percent", "small"),
    ]


def panels(root):
    if not (root / "wf_readout_test.json").exists():
        return []
    return [*wave(root), *replies(root)]
