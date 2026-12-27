import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "out/action_transfer/smooth/value/development.json"
ARCHIVE = ROOT / "experiments/reasoning/action_transfer_value_dev.json"
FINGERPRINT = "b1df20e182a340147d66020837c3b77b2b35b582295dba480aa83e3542f116dd"
ARMS = ("duration", "envelope", "raw", "last", "unit", "shuffled")
TOL = 1e-7


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def hull(points):
    ordered = sorted(set(points))

    def chain(vertices):
        result = []
        for p in vertices:
            while len(result) >= 2 and cross(result[-2], result[-1], p) <= TOL:
                result.pop()
            result.append(p)
        return result[:-1]

    return chain(ordered) + chain(reversed(ordered))


def clip(region, constraints):
    for a, b in zip(constraints, constraints[1:] + constraints[:1]):
        output = []
        for p, q in zip(region, region[1:] + region[:1]):
            x, y = cross(a, b, p), cross(a, b, q)
            if abs(x) < TOL:
                x = 0
            if abs(y) < TOL:
                y = 0
            if x >= 0:
                output.append(p)
            if x * y < 0:
                output.append(tuple(u + (w - u) * x / (x - y) for u, w in zip(p, q)))
        region = output
    return region


def candidates(report, arm, with_random):
    result = {}
    target = report["limits"][2]
    for budget in ("false", "worker", "canceled"):
        for variant in (arm, arm + "_staged"):
            key = f"{budget}/{variant}"
            result[key] = report["matched"][budget]["arms"][variant]
    if with_random:
        result["always"] = report["frozen"]["always"]
    return {
        name: (target / value["false"], value)
        for name, value in result.items()
        if value["false"] >= target - TOL
    }


def resources(points):
    return {key: (p * x["worker_ms"] / 1000, p * x["canceled"]) for key, (p, x) in points.items()}


def mixtures(choices, target):
    coords = resources(choices)
    for names in combinations(coords, 3):
        p, q, r = [coords[k] for k in names]
        determinant = cross(p, q, r)
        if abs(determinant) <= TOL:
            continue
        weights = [
            cross(target, q, r) / determinant,
            cross(p, target, r) / determinant,
            cross(p, q, target) / determinant,
        ]
        if min(weights) < -TOL:
            continue
        draw = {key: max(0, w) * choices[key][0] for key, w in zip(names, weights, strict=True) if w > 0}
        if sum(draw.values()) > 1 + TOL:
            raise ValueError("Invalid randomization")
        figures = {
            field: sum(p * choices[k][1][field] for k, p in draw.items())
            for field in (
                "worker_ms",
                "canceled",
                "false",
                "potential",
                "unknown",
                "launched",
                "ms_per_complete",
            )
        }
        draw["off"] = max(0, 1 - sum(draw.values()))
        yield figures | {"draw_probabilities": draw}


def compare(report, with_random):
    work, cancel, false = report["limits"]
    area = [(0.0, 0.0), (work / 1000, 0.0), (work / 1000, cancel), (0.0, cancel)]
    grid = {arm: candidates(report, arm, with_random) for arm in ARMS}
    for actions in grid.values():
        polygon = hull(resources(actions).values())
        if len(polygon) < 3:
            raise ValueError("Need noncollinear resource points")
        area = clip(area, polygon)
    if not area:
        return {"feasible": False}
    target = min(area, key=lambda p: (p[1], p[0]))
    bounds = {}
    for arm, actions in grid.items():
        options = list(mixtures(actions, target))
        if not options:
            raise ValueError("Unreachable resource point")
        for row in options:
            if any(
                abs(row[k] - rate) > 1e-4
                for k, rate in zip(
                    ("worker_ms", "canceled", "false"), (target[0] * 1000, target[1], false), strict=True
                )
            ):
                raise ValueError("Unmatched budget")
        ordered = sorted(options, key=lambda x: x["ms_per_complete"])
        bounds[arm] = {"lower": ordered[0], "upper": ordered[-1]}
    contrasts = {}
    for name in ARMS:
        if name != "unit":
            contrasts[name] = [
                bounds["unit"]["lower"]["ms_per_complete"] - bounds[name]["upper"]["ms_per_complete"],
                bounds["unit"]["upper"]["ms_per_complete"] - bounds[name]["lower"]["ms_per_complete"],
            ]
    return {
        "feasible": True,
        "worker_ms": 1000 * target[0],
        "canceled": target[1],
        "false": false,
        "common_polygon_seconds_cancellations": area,
        "ranges": bounds,
        "unit_minus_ranges_ms_per_complete": contrasts,
    }


def compute(report, sha256=FINGERPRINT):
    return {
        "status": "post hoc aggregate sensitivity, no refit or replacement of original matching",
        "method": "thin recorded early and staged schedule operating points to the aligned false cap, intersect their convex hulls in worker seconds and cancellations",
        "choice": "lowest common forced cancellations then lowest worker cost, chosen only from resource totals",
        "interval": "attainable mean over resource-equivalent mixtures, not a statistical confidence interval",
        "source_sha256": sha256,
        "without_uninformed": compare(report, False),
        "with_uninformed": compare(report, True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report")
    opts = parser.parse_args()
    if opts.report:
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != opts.report:
            raise ValueError("Expected frozen validation report")
        output = compute(json.loads(SOURCE.read_text()), opts.report)
        SOURCE.with_name("balance.json").write_text(json.dumps(output, sort_keys=True, allow_nan=False))
    else:
        summary = json.loads(ARCHIVE.read_text())
        output = compute(summary["development"], summary["development_sha256"])
        if json.dumps(output, sort_keys=True) != json.dumps(summary["balance"], sort_keys=True):
            raise ValueError("Aggregate balance failed to reproduce")
    for label in ("without_uninformed", "with_uninformed"):
        item = output[label]
        print(label, item["feasible"], item.get("worker_ms"), item.get("canceled"), item.get("false"))
        for name, bounds in item.get("ranges", {}).items():
            print(name, *(round(row["ms_per_complete"], 3) for row in bounds.values()))
