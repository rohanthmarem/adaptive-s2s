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
