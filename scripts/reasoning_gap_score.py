from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from reasoning_gap_data import ACTIONS, HORIZON, PLAN, require
from reasoning_gap_match import BASELINE, COSTS, dev_points, matched, team_samples
from reasoning_gap_model import ARMS, TRAINING, WEIGHTS
from reasoning_gap_replay import gap_coverage, measure

PRIMARY = TRAINING["primary"]
SENSITIVITY = (
    "same_act",
    "resume800",
    "resume1600",
    "bc",
    "vocal",
    "no_support_test",
    "interior",
    "near_onset",
    "preoffset",
    "sustained",
    "idle",
    "interrupt",
)


@dataclass
class Group:
    time: int = 0
    meetings: int = 0
    candidates: int = 0
    annotations: Counter = field(default_factory=Counter)
    coverage: dict = field(default_factory=lambda: defaultdict(Counter))
    scores: dict = field(default_factory=dict)
    proposed: dict = field(default_factory=dict)

    def add(self, row, ref, stops, limits, predictions):
        self.time += row.length
        self.meetings += 1
        self.candidates += len(stops)
        self.annotations.update(ref.audit)
        for key, counts in gap_coverage(ref, stops, limits).items():
            self.coverage[key].update(counts)
        require(set(predictions) == set(ARMS), "Missing policy")
        for key, waits in predictions.items():
            require(
                waits.shape
                == (len(stops), len(ACTIONS if key == "fixed" else WEIGHTS)),
                "Missing wait prediction",
            )
            scores = measure(ref, stops, limits, waits)
            distribution = np.stack(
                [(waits == wait).sum(0) for wait in ACTIONS], axis=1
            )
            if key not in self.scores:
                self.scores[key] = scores
                self.proposed[key] = distribution
            else:
                for metric, values in scores.items():
                    self.scores[key][metric] += values
                self.proposed[key] += distribution

    def curve(self, key, version=None):
        row = self.scores[key]
        harm = row.get(f"harm_{version}", row["harm"])
        gain = row.get(f"gain_{version}_us", row["gain_us"])
        if version == "idle":
            gain = row["idle_gain_us"]
        n = self.coverage[version if version in ("idle", "sustained") else "handover"][
            "gaps"
        ]
        require(n > 0 and self.time > 0, "No handovers in group")
        require(
            np.all((gain >= 0) & (gain <= HORIZON * n)), "Impossible cumulative latency"
        )
        return np.column_stack(
            (harm * (3_600_000_000 / self.time), (HORIZON - gain / n) / 1000)
        )

    def point(self, key, index):
        return {k: int(v[index]) for k, v in self.scores[key].items()}


def panel(groups, variant=None):
    return {arm: np.stack([g.curve(arm, variant) for g in groups]) for arm in ARMS}


def values(teams, name, idx):
    counts = Counter()
    for team in teams:
        counts.update(team.point(name, idx))
    total_us = sum(g.time for g in teams)
    n = sum(g.coverage["handover"]["gaps"] for g in teams)
    long = sum(g.coverage["idle"]["gaps"] for g in teams)
    require(
        counts["handover_hits"] <= n and counts["idle_hits"] <= long, "Multiple credit"
    )
    return {
        "action": (name, idx),
        "counts": dict(counts),
        "sent_per_hour": counts["sent"] * 3_600_000_000 / total_us,
        "harm_per_hour": counts["harm"] * 3_600_000_000 / total_us,
        "delay_ms": (HORIZON - counts["gain_us"] / n) / 1000,
        "handover_misses": n - counts["handover_hits"],
        "hit_only_ms": counts["hit_delay_us"] / counts["handover_hits"] / 1000
        if counts["handover_hits"]
        else None,
        "idle_ms": (HORIZON - counts["idle_gain_us"] / long) / 1000 if long else None,
        "cancelled": sum(g.candidates for g in teams) - counts["sent"],
        "requested_wait_histogram": np.sum(
            [g.proposed[name][idx] for g in teams], 0
        ).tolist(),
    }


def delta(a, b):
    weights, repeats = team_samples(len(a))
    improvement = b - a
    estimates = np.repeat(weights @ improvement, repeats, axis=0)
    return {
        "mean": improvement.mean(0).tolist(),
        "paired95": np.quantile(estimates, [0.025, 0.975], axis=0).T.tolist(),
        "wins": (improvement > 0).sum(0).tolist(),
    }


def tradeoffs(teams, curves, points):
    static = curves["fixed"][:, BASELINE]
    checks = {}
    for name, rows in points.items():
        checks[name] = {}
        for target, (key, idx) in rows.items():
            candidate = curves[key][:, idx]
            comparisons = (
                tuple(k for k in ARMS if k != PRIMARY)
                if name == PRIMARY
                else ("fixed", "vad")
                if name != "vad"
                else ("fixed",)
            )
            checks[name][target] = {
                "selected": [key, idx],
                "macro": candidate.mean(0).tolist(),
                "vs_fixed608": delta(candidate, static),
                "matched": {
                    k: matched(candidate, curves[k], target) for k in comparisons
                },
            }
            if name == PRIMARY:
                matched_choices = {}
                for arm, selected in points.items():
                    if arm == name:
                        continue
                    alternative, j = selected[target]
                    matched_choices[arm] = delta(candidate, curves[alternative][:, j])
                checks[name][target]["vs_dev_selected"] = matched_choices
    primary = checks[PRIMARY]
    selected = points[PRIMARY][COSTS[0]]
    after = values(teams, *selected)["counts"]["hold_same_act"]
    before = values(teams, "fixed", BASELINE)["counts"]["hold_same_act"]
    tests = [primary[cost]["matched"][k] for k in ("fixed", "vad") for cost in COSTS]
    passed = after <= before and all(
        t["infeasible"] == 0 and t["paired95_feasible"][0] > 0 for t in tests
    )
    return checks, {
        "all_pass": passed,
        "same_act_alarms_candidate_fixed608": [after, before],
        "rule": PLAN["evaluation"]["evidence"],
    }


def summarize(groups, choices=None):
    teams = [groups[k] for k in sorted(groups)]
    require(
        len(teams) == 5 and sum(g.meetings for g in teams) == 20,
        "Expected every full meeting",
    )
    curves = panel(teams)
    means = {k: v.mean(0) for k, v in curves.items()}
    selected = dev_points(means) if choices is None else choices
    checks, standard = tradeoffs(teams, curves, selected)
    shared = {
        "fixed_224": ["fixed", 0],
        "fixed_608": ["fixed", BASELINE],
        "fixed_max": ["fixed", len(ACTIONS) - 1],
    }
    shown = shared | {
        f"{arm}_{target}": point
        for arm, values_ in selected.items()
        for target, point in values_.items()
    }
    detail = {label: values(teams, *point) for label, point in shown.items()}
    pooled = defaultdict(Counter)
    for team in teams:
        for k, v in team.coverage.items():
            pooled[k].update(v)
    held_points = shared | {
        f"{PRIMARY}_{target}": point for target, point in selected[PRIMARY].items()
    }
    per_team = [
        {
            "recording_us": team.time,
            "triggers": team.candidates,
            "handovers": team.coverage["handover"],
            "holds": team.coverage["hold"],
            "counts": {k: team.point(*point) for k, point in held_points.items()},
            "curves": {k: np.round(m[i], 8).tolist() for k, m in curves.items()},
        }
        for i, team in enumerate(teams)
    ]
    sensitivity = {}
    for version in SENSITIVITY:
        if version in ("idle", "sustained") and any(
            not g.coverage[version]["gaps"] for g in teams
        ):
            sensitivity[version] = None
            continue
        alt = panel(teams, version)
        sensitivity[version] = {}
        for cost, (key, index) in selected[PRIMARY].items():
            candidate = alt[key][:, index]
            sensitivity[version][cost] = {
                "macro": candidate.mean(0).tolist(),
                "vs_fixed608": delta(candidate, alt["fixed"][:, BASELINE]),
                "matched_vs_fixed": matched(candidate, alt["fixed"], cost),
                "matched_vs_vad": matched(candidate, alt["vad"], cost),
            }
    return {
        "units": COSTS,
        "fixed_ms": [32 * x for x in ACTIONS],
        "weights": WEIGHTS.tolist(),
        "candidate": PRIMARY,
        "meetings": sum(t.meetings for t in teams),
        "recording_us": sum(t.time for t in teams),
        "triggers": sum(t.candidates for t in teams),
        "reference": dict(sum((g.annotations for g in teams), Counter())),
        "coverage": {k: dict(v) for k, v in pooled.items()},
        "selected": selected,
        "operating_points": checks,
        "macro": {k: v.tolist() for k, v in means.items()},
        "pooled": detail,
        "teams": per_team,
        "sensitivity": sensitivity,
        "criterion": standard,
    }
