import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel

REPORTS = {
    "moment_attention_test.json": "7e12a21f6bf5eded0196774159ccef36bed091a4a822664c7ac0a7a945b9b6fc",
    "speaker_offset_test.json": "b9aa6345d2c3e21405a743edce7c11121527bf68afb78e8b2a5999e98746ebea",
    "vote_mixture_test.json": "b8588d6175b260ce31d71d2964e0b3f7977805f704123be0035315a28a5a7286",
    "../reasoning/gain_score.json": "2f97f9d969a3fa69c9fcf293e3f83f69ae46b4a6f886f22f1fcd64df7c739f59",
    "../reasoning/audition_b_score.json": "e0b1b1961bb253044dc03ad4d99dc639ffbd32500fed7d1181b359649d099a42",
    "../decode/d56/result.json": "19925de81eef51d5017f92fd245576a60d07915f8f0121693c4da5d8f435b141",
    "../decode/d57/result.json": "d7a06aede13e76dad9ecb5274189e7d00eb860c9676d6916e4a3bb48482f3886",
}

SUITES = {
    "Listening across layers": ("listen_ablations", "listen_majorities"),
    "Using the voice": ("reply_gain", "audition_payoff", "audition_invalid"),
    "Reply timing": ("d56_audio", "d57_schedule"),
}


def pinned(root, name):
    content = (root / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != REPORTS[name]:
        raise ValueError(f"Changed measurement {name}")
    return json.loads(content)


def listeners(root):
    tables = {}
    variants = (
        (
            "moment_attention_test.json",
            {
                "late": "16 layers · late",
                "ordered": "Ordered attention",
                "content": "Content only",
                "permuted": "Permuted time",
                "uniform": "Uniform weights",
            },
        ),
        (
            "speaker_offset_test.json",
            {
                "shift": "Speaker offset",
                "rotated": "Rotated speakers",
                "plain": "24 layers · plain",
            },
        ),
        (
            "vote_mixture_test.json",
            {
                "split": "Split by agreement",
                "same": "Shared target",
                "capacity": "Matched capacity",
            },
        ),
    )
    for path, names in variants:
        report = pinned(root, path)
        scores = report["single"]["scores"]
        if [report["support"][k]["n"] for k in ("cremad", "ravdess", "italian")] != [
            1476,
            300,
            1334,
        ]:
            raise ValueError("Listener population changed")
        if tables and scores["late.self"] != tables["late"][1]:
            raise ValueError("Different late-layer baseline")
        for key, name in names.items():
            tables[key] = name, scores[f"{key}.self"]

    labels = ["Equal weight", "CREMA-D", "RAVDESS", "Italian"]
    for identifier, title, field, unit in (
        ("listen_ablations", "Listener loss", "listener_ce", "loss"),
        ("listen_majorities", "Majority agreement", "majority_accuracy", "percent"),
    ):
        rows = [
            entry(
                key,
                name,
                [
                    scores[k][field]
                    for k in ("equal_domain", "cremad", "ravdess", "italian")
                ],
                control=key in {"permuted", "uniform", "rotated", "capacity", "same"},
            )
            for key, (name, scores) in tables.items()
        ]
        yield panel(identifier, title, rows, labels, unit, "late")


def replies(report):
    titles = {
        "hard": "Discrete cue",
        "gain": "Continuous gain",
        "swap": "Swapped voices",
        "shuffled": "Shuffled training",
        "logits": "Raw logits",
        "soft": "Soft cue",
    }
    rows = []
    for key, title in titles.items():
        shots = [report[k]["arms"][key] for k in ("aeq", "crema")]
        if [shot["pairs"] for shot in shots] != [107, 71]:
            raise ValueError("Changed reply pair counts")
        rows.append(
            entry(
                key,
                title,
                [v["both_hits"] / v["pairs"] for v in shots],
                " · ".join(f"{v['both_hits']}/{v['pairs']}" for v in shots),
                key in {"swap", "shuffled"},
            )
        )
    return panel(
        "reply_gain", "Both replies match", rows, ["AEQ", "CREMA-D"], reference="hard"
    )


def auditions(report):
    titles = {
        "full": "Native choice",
        "hard": "Discrete cue",
        "again": "Always retake",
        "predicted": "Predicted goal and cost",
        "structured": "Given goal and cost",
        "gain": "Continuous gain",
        "logits": "Raw logits",
        "text": "Text only",
        "prosody": "Prosody",
        "first": "Always first",
        "second": "Always second",
        "cost_swap": "Swapped cost",
        "goal_swap": "Swapped goal",
        "take_swap": "Swapped takes",
        "residual_swap": "Swapped residual",
        "shuffled": "Shuffled training",
    }
    tables = [report[k]["arms"] for k in ("crema", "rav")]
    if any(t.keys() != titles.keys() for t in tables):
        raise ValueError("Incomplete audition methods")
    payoff, invalid = [], []
    for key, title in titles.items():
        parts = [table[key] for table in tables]
        if [p["decisions_available"] for p in parts] != [8640, 2400]:
            raise ValueError("Changed audition decision counts")
        baseline = key in {
            "again",
            "structured",
            "shuffled",
            "first",
            "second",
        } or key.endswith("_swap")
        payoff.append(
            entry(
                key,
                title,
                [p["payoff"]["grid"]["mean"] for p in parts],
                control=baseline,
                signed=True,
            )
        )
        invalid.append(
            entry(
                key,
                title,
                [p["invalid_count"] / p["decisions_available"] for p in parts],
                " · ".join(
                    f"{p['invalid_count']}/{p['decisions_available']}" for p in parts
                ),
                baseline,
            )
        )
    labels = ["CREMA-D", "RAVDESS"]
    yield panel(
        "audition_payoff", "Audition payoff", payoff, labels, "utility", "again"
    )
    yield panel(
        "audition_invalid", "Invalid choices", invalid, labels, reference="hard"
    )


def timing(warm, primary):
    if primary["exact_pairs"] != 4 or primary["mismatches"]:
        raise ValueError("Changed scheduler output")
    fields = ["end_to_ready", "end_to_decision", "end_to_last_release"]
    rows = [
        entry(key, title, [warm[key][m] / 1e6 for m in fields])
        for key, title in (("control", "Standard voice"), ("tiles", "Tiled voice"))
    ]
    yield panel(
        "d56_audio",
        "After the last word",
        rows,
        ["First audio ready", "Approval", "Last release"],
        "ms",
        "control",
    )
    deadlines = []
    for key, title in (("wait", "Wait for capacity"), ("listen", "Listen first")):
        arm = primary["arms"][key]
        lanes = [arm["lanes"][k] for k in ("joint", "foreground", "listener", "asr")]
        if any(lane["deadlines"] != 392 or lane["unfinished"] for lane in lanes):
            raise ValueError("Different deadline support")
        deadlines.append(
            entry(
                key,
                title,
                [lane["misses"] / lane["deadlines"] for lane in lanes],
                " · ".join(f"{lane['misses']}/392" for lane in lanes),
            )
        )
    yield panel(
        "d57_schedule",
        "Missed deadlines",
        deadlines,
        ["Joint", "Foreground", "Listener", "ASR"],
        reference="wait",
    )


def panels(root):
    return [
        *listeners(root),
        replies(pinned(root, "../reasoning/gain_score.json")["aggregate"]),
        *auditions(pinned(root, "../reasoning/audition_b_score.json")["metrics"]),
        *timing(
            pinned(root, "../decode/d56/result.json")["summary"]["warm_median_ns"],
            pinned(root, "../decode/d57/result.json")["primary"],
        ),
    ]
