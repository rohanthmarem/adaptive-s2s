import math

from scripts.v6_thinking_reft_gpu import OUTPUTS


CONTROLS = tuple((arm, "gated") for arm in OUTPUTS if arm != "context") + (
    ("context", "permuted_gated"),
    ("context", "swapped_gated"),
)


def gate(results, effects):
    if set(results) != set(OUTPUTS) or set(effects) != set(OUTPUTS) or effects["zero"] is not None:
        raise ValueError("Missing intervention or bypass")
    if any(not math.isfinite(effects[k]) or effects[k] < 0 for k in OUTPUTS if k != "zero"):
        raise ValueError("Invalid intervention contrasts")
    grid = results["context"]["grid"]
    checks = {
        "complete": grid["empty"] == grid["truncated"] == 0,
        "interaction": effects["context"] > 1e-6,
        "controls": max(effects[k] for k in ("pooled", "shift", "context_at_mean")) <= 1e-6,
    }
    primary = results["context"]["routes"]["gated"]["scripts"]
    if set(primary) != {"0", "1"}:
        raise ValueError("Expected both validation scripts")
    for arm, route in CONTROLS:
        other = results[arm]["routes"][route]["scripts"]
        for metric in ("both", "free"):
            checks[f"{arm}.{route}.{metric}"] = all(
                values[metric] > other[k][metric] for k, values in primary.items()
            )
    return {"checks": checks, "passed": all(checks.values()), "promote": False}


def score(panel, packet, grids, effects):
    if (
        set(grids) != set(OUTPUTS) or len(panel["clips"]) != 50
        or any(row["split"] != "val" for row in panel["clips"])
        or len(panel["pairs"]) != 30 or len(panel["expressive_pairs"]) != 11
    ):
        raise ValueError("Expected the full validation panel only")
    from scripts.v6_action_seed_score import metrics

    results = {arm: metrics(panel, packet, grids[arm]) for arm in OUTPUTS}
    if any(r["language"]["pairs"] != 16 or r["language"]["targets"] != 9 for r in results.values()):
        raise ValueError("Incomplete language contrasts")
    return {"arms": results, "gate": gate(results, effects)}
