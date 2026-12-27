import math

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


TITLES = {
    "guided_medium232": "10M",
    "joint": "18M · original",
    "continued": "18M · continued",
    "wide": "72M",
}
MODES = [(".all", "full"), (".readout", "head"), ("", "refit")]
REFERENCE = "continued.all"


def consistent(actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-8):
        raise ValueError("Disagreement between aggregate and paired estimates")


def adapted(doc):
    if (
        doc["primary"] != "legacy_ce"
        or doc["comparison"] != ["wide.all", REFERENCE]
        or doc["seed_order"] != [32677, 51701]
    ):
        raise ValueError("Different adaptation protocol")
    acc, loss, domain = [], [], []
    base = doc["arms"][REFERENCE]
    for suffix, label in MODES:
        for model in ("wide", "continued", "joint", "guided_medium232"):
            key = model + suffix
            title = f"{TITLES[model]} · {label}"
            current = doc["arms"][key]
            pair = doc["paired"].get(key + "-" + REFERENCE)
            for metric in ("majority", "actor", "listener_ce", "legacy_ce", "vote_agreement"):
                obs = current[metric]
                if (
                    obs["n"] != (1199 if metric == "majority" else 1776)
                    or obs["actors"] != 23
                    or obs["empty"]
                    or not all(math.isfinite(x) for x in obs["ci"])
                ):
                    raise ValueError("Missing speakers or votes")
                consistent(
                    obs["mean"], (obs["by_domain"]["cremad"] + obs["by_domain"]["ravdess"]) / 2
                )
                if key == "wide.all":
                    consistent(pair[metric]["mean"], obs["mean"] - base[metric]["mean"])
            for rows, names in (
                (acc, ("majority", "actor", "vote_agreement")),
                (loss, ("listener_ce", "legacy_ce")),
            ):
                row = entry(
                    key, title, [current[n]["mean"] for n in names], control=key != "wide.all"
                )
                row["intervals"] = [current[n]["ci"] for n in names]
                if pair:
                    row["paired"] = [pair[n]["ci"] for n in names]
                rows.append(row)
            domain.append(
                entry(
                    key,
                    title,
                    [current["listener_ce"]["by_domain"][k] for k in ("cremad", "ravdess")],
                    control=key != "wide.all",
                )
            )
    return [
        panel(
            "adaptation_accuracy",
            "Fine-tuning",
            acc,
            ["Majority", "Prompted", "Vote share"],
            reference=REFERENCE,
        ),
        panel(
            "adaptation_loss",
            "Training targets",
            loss,
            ["Listener ↓", "Mixed ↓"],
            "loss",
            REFERENCE,
        ),
        panel(
            "adaptation_domain",
            "Listener loss",
            domain,
            ["CREMA-D ↓", "RAVDESS ↓"],
            "loss",
            REFERENCE,
        ),
    ]


def depth(doc):
    sizes = {k: (r["n"], r["actors"]) for k, r in doc["samples"].items()}
    if sizes != {"cremad": (1476, 18), "ravdess": (300, 5), "italian": (1334, 88)} or doc[
        "primary"
    ] != ["wide.blend", "wide.last", "source.risk"]:
        raise ValueError("Different depth protocol")
    risk, exits, italian = [], [], []
    reference = "wide.last"
    base = doc["arms"][reference]
    for name in reversed(TITLES):
        end = doc["arms"][name + ".last"]
        for view in ("last", "exit", "blend"):
            key = name + "." + view
            obs = doc["arms"][key]
            if view == "exit":
                if (
                    obs["view"] not in ("early", "middle")
                    or obs != doc["arms"][name + "." + obs["view"]]
                    or obs["layers"] >= end["layers"]
                    or obs["parameters"] >= end["parameters"]
                ):
                    raise ValueError("Invalid early exit")
            elif obs["view"] != view or any(obs[k] != end[k] for k in ("layers", "parameters")):
                raise ValueError("Full model size disagreement")
            consistent(
                obs["source_risk"], sum(obs[c]["listener_ce"] for c in ("cremad", "ravdess")) / 2
            )
            title = f"{TITLES[name]} · {view}"
            count = f"{obs['parameters'] / 1e6:.2f}M"
            info = f"{obs['layers']} layers · {count} parameters"
            primary = key == "wide.blend"
            english = entry(
                key,
                title,
                [obs["source_risk"], obs["cremad"]["listener_ce"], obs["ravdess"]["listener_ce"]],
                info,
                not primary,
            )
            foreign = entry(key, title, [obs["italian"]["listener_ce"]], info, not primary)
            if key + "-" + reference in doc["paired"]:
                pair = doc["paired"][key + "-" + reference]
                for r, metrics, ref in (
                    (
                        english,
                        [
                            pair["source_risk"],
                            pair["cremad"]["listener_ce"],
                            pair["ravdess"]["listener_ce"],
                        ],
                        [
                            base["source_risk"],
                            base["cremad"]["listener_ce"],
                            base["ravdess"]["listener_ce"],
                        ],
                    ),
                    (foreign, [pair["italian"]["listener_ce"]], [base["italian"]["listener_ce"]]),
                ):
                    for value, metric, origin in zip(r["values"], metrics, ref, strict=True):
                        consistent(metric["value"], value - origin)
                    r["paired"] = [m["ci"] for m in metrics]
            risk.append(english)
            italian.append(foreign)
            if view != "blend":
                model = {
                    "wide": "Wide",
                    "continued": "Continued",
                    "joint": "Original",
                    "guided_medium232": "Small",
                }[name]
                retained = f"{model} · {obs['layers']}/{end['layers']} · {count}"
                compact = entry(key, retained, [obs["source_risk"]], info, key != "wide.exit")
                if "paired" in english:
                    compact["paired"] = english["paired"][:1]
                exits.append(compact)
    italian.append(entry("uniform", "Uniform · 7 labels", [math.log(7)], control=True))
    return [
        panel(
            "depth_risk", "Layer mix", risk, ["Mean ↓", "CREMA-D ↓", "RAVDESS ↓"], "loss", reference
        ),
        panel("depth_exit", "Early exits", exits, ["English loss ↓"], "loss", reference),
        panel("depth_italian", "Italian transfer", italian, ["Listener ↓"], "loss", reference),
    ]


def deployed(doc):
    reference = "wide.last"
    base = doc["models"][reference]
    ticks, quality = [], []
    for key, title in (
        ("wide.middle", "Wide · 8 / 12"),
        (reference, "Wide · 12 / 12"),
        ("guided_medium232.last", "10M · 9 / 9"),
    ):
        scores = doc["models"][key]
        stats = scores["timing"]
        p = stats["tick_ms"]
        total = stats["push_and_predict_s"]
        if (stats["ticks"], stats["files"]) != (59874, 1776) or not (
            0 < p["p50"] <= p["p95"] <= p["p99"] <= p["max"] < math.inf and 0 < total < math.inf
        ):
            raise ValueError("Inconsistent timing or changed cohort")
        if not 0 <= stats["misses_80ms"] <= stats["ticks"] or bool(stats["misses_80ms"]) != (
            p["max"] > 80
        ):
            raise ValueError("Inconsistent deadline misses")
        metrics = [
            scores["risk"],
            scores["cremad"]["listener_ce"],
            scores["ravdess"]["listener_ce"],
        ]
        consistent(metrics[0], (metrics[1] + metrics[2]) / 2)
        detail = f"{stats['misses_80ms']} / 59,874 over 80 ms · loss {metrics[0]:.4f}"
        runtime = entry(
            key,
            title,
            [1000 * total / stats["files"], p["p50"], p["p95"], p["max"]],
            detail,
            key != "wide.middle",
        )
        outcome = entry(key, title, metrics, f"{total:.2f} s · 1,776 clips", key != "wide.middle")
        if key != reference:
            reverse = key == "guided_medium232.last"
            left, right = (reference, key) if reverse else (key, reference)
            name = left + "-" + right
            ratio = doc["ratios"][name]
            if (ratio["groups"], ratio["blocks"]) != (37, 222) or not 0 <= ratio[
                "blocks_faster"
            ] <= 222:
                raise ValueError("Missing complete measurement cycles")
            speed = total / base["timing"]["push_and_predict_s"]
            consistent(ratio["ratio"], 1 / speed if reverse else speed)
            paired = doc["paired"][name]
            intervals = []
            for column, observation, benchmark in zip(
                (
                    paired["source_risk"],
                    paired["cremad"]["listener_ce"],
                    paired["ravdess"]["listener_ce"],
                ),
                metrics,
                (base["risk"], base["cremad"]["listener_ce"], base["ravdess"]["listener_ce"]),
                strict=True,
            ):
                consistent(
                    column["value"], benchmark - observation if reverse else observation - benchmark
                )
                lo, hi = column["ci"]
                if not -math.inf < lo <= hi < math.inf:
                    raise ValueError("Invalid listener interval")
                intervals.append([-hi, -lo] if reverse else [lo, hi])
            outcome["paired"] = intervals
        ticks.append(runtime)
        quality.append(outcome)
    return [
        panel(
            "depth_clock",
            "Int8 timing",
            ticks,
            ["Mean per clip ↓", "Tick p50 ↓", "Tick p95 ↓", "Slowest tick ↓"],
            "ms",
            reference,
        ),
        panel(
            "depth_deployed",
            "Int8 listener loss",
            quality,
            ["English mean ↓", "CREMA-D ↓", "RAVDESS ↓"],
            "loss",
            reference,
        ),
    ]


def growth(doc):
    names = {
        "listener_fixed": "10M · original",
        "english.matched": "10M · English",
        "english.grown": "39M · English",
        "mixed.matched": "10M · mixed",
        "mixed.grown": "39M · mixed",
    }
    ref = "mixed.matched"
    main = "mixed.grown"
    diff = doc["effects"][main + "-" + ref]
    corpora = ("cremad", "ravdess", "italian")
    cohort = doc["cohorts"]
    domains = ["equal_domain", *corpora]
    runs = doc["runs"]
    groups = {
        key: (
            [key]
            if key == "listener_fixed"
            else [f"{key}.{seed}" for seed in (32677, 51701, 92531)]
        )
        for key in names
    }
    criteria = {
        "better_every_domain": all(diff[k]["listener_ce"]["delta"] < 0 for k in corpora),
        "paired_interval_below_zero": diff["equal_domain"]["listener_ce"]["ci"][1] < 0,
        "retained_actor_accuracy": all(
            diff[k]["actor_accuracy"]["delta"] >= -0.01 for k in corpora
        ),
        "german_transfer": diff["emodb"]["binary_ce"]["delta"] <= 0,
    }
    if (
        set(runs) != {i for members in groups.values() for i in members}
        or set(doc["means"]) != set(names)
        or [
            (cohort[k]["clips"], cohort[k]["speakers"], cohort[k]["named"], cohort[k]["majority"])
            for k in corpora
        ]
        != [(1476, 18, 1476, 991), (300, 5, 300, 208), (1334, 88, 1334, 1117)]
        or cohort["emodb"] != {"clips": 281, "speakers": 10, "matched_classes": 250, "boredom": 31}
        or doc["criteria"] != criteria
        or doc["research_candidate"] != all(criteria.values())
        or doc["published_default"]
    ):
        raise ValueError("Inconsistent listener growth study")

    def rows(fields):
        result = []
        for name, title in names.items():
            members = groups[name]
            values = []
            intervals = []
            for domain, metric in fields:
                value = doc["means"][name][domain][metric]
                consistent(
                    value, sum(runs[m]["metrics"][domain][metric] for m in members) / len(members)
                )
                values.append(value)
                if name == main:
                    pair = diff[domain][metric]
                    consistent(value - doc["means"][ref][domain][metric], pair["delta"])
                    lo, hi = pair["ci"]
                    if (
                        not math.isfinite(lo)
                        or not math.isfinite(hi)
                        or lo > hi
                        or pair["valid"] != 10000
                    ):
                        raise ValueError("Missing speaker bootstrap")
                    intervals.append(pair["ci"])
            item = entry(
                name, title, values, "1 checkpoint" if len(members) == 1 else "Mean of three seeds"
            )
            if intervals:
                item["paired"] = intervals
            result.append(item)
        return result

    return [
        panel(
            "growth_votes",
            "Listener loss",
            rows([(k, "listener_ce") for k in domains]),
            ["Mean ↓", "CREMA-D ↓", "RAVDESS ↓", "Italian ↓"],
            "loss",
            ref,
        ),
        panel(
            "growth_italy",
            "Italian",
            rows([("italian", k) for k in ("plurality", "majority_accuracy", "actor_accuracy")]),
            ["Plurality", "Majority", "Actor"],
            reference=ref,
        ),
        panel(
            "growth_transfer",
            "German",
            rows([("emodb", "binary_ce"), ("emodb", "absolute_error")]),
            ["Binary loss ↓", "Absolute error ↓"],
            "loss",
            ref,
        ),
    ]
