import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scripts import v6_prosem as ps

DESIGN = ps.RESULTS / "recorded_translation_plan.json"
ROOT = ps.ROOT / "recorded"
PLAN = json.loads(DESIGN.read_bytes())
SELECT = PLAN["selection"]


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def record(stage):
    if stage not in PLAN["seals"]:
        raise ValueError("Unknown speech translation stage")
    return DESIGN.with_name(f"recorded_translation_{stage}.json")


def lock(stage, data):
    if "design" in data:
        raise ValueError("Invalid receipt field")
    ps.write_json(record(stage), {"design": ps.committed(DESIGN), **data})


def read(stage):
    path = record(stage)
    item = ps.checked(path, ps.committed(path))
    if item["design"] != ps.committed(DESIGN):
        raise ValueError("Speech translation plan changed")
    return item


def partition(script, waves, purpose, targets=None):
    if purpose not in ("dev", "test") or (purpose == "test") != (targets is None):
        raise ValueError("Only the development examples use annotations")
    if (
        len({x["key"] for x in waves}) != len(waves)
        or not waves
        or len({w["file"] for w in waves}) != len(waves)
    ):
        raise ValueError("Duplicate or missing waveform")
    group = defaultdict(list)
    for row, wave in zip(script, waves, strict=True):
        if (
            set(row) != {"key", "text"}
            or set(wave) != {"key", "file"}
            or row["key"] != wave["key"]
            or not row["text"]
        ):
            raise ValueError("Changed text or waveform manifest")
        group[row["text"]].append(wave)
    if any(not 2 <= len(v) <= 4 for v in group.values()):
        raise ValueError("Every phrase needs two to four readings")
    order = sorted(group, key=lambda s: ps.sha(SELECT["seed"] + ps.compact(s)))
    if purpose == "test":
        cfg = SELECT[purpose]
        keep = order[: cfg["first_groups"]]
        if ps.sha(",".join(ps.sha(s) for s in keep)) != cfg["sha"]:
            raise ValueError("Changed test phrases")
    else:
        if [x["key"] for x in targets] != [w["key"] for w in waves]:
            raise ValueError("Misaligned development targets")
        labels = {r["key"]: ps.LABELS[r["label"]] for r in targets}
        cfg = SELECT[purpose]
        need = set(cfg["keep"])
        group = {s: [w for w in items if labels[w["key"]] in need] for s, items in group.items()}
        keep = [s for s in order if {labels[w["key"]] for w in group[s]} == need][
            : cfg["first_wh_yn"]
        ]
        if [ps.sha(s) for s in keep] != cfg["groups"]:
            raise ValueError("Changed development examples")
    result = []
    for text in keep:
        rows = sorted(group[text], key=lambda x: x["key"])
        for i, wave in enumerate(rows):
            result.append(
                {**wave, "donor": rows[(i + 1) % len(rows)]["key"], "group": ps.sha(text)}
            )
    if purpose == "test" and (
        len(result) != cfg["rows_per_reader"] or len(pairs(result)) != cfg["pairs_per_reader"]
    ):
        raise ValueError("Changed recorded speech denominator")
    return result


def pairs(records):
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row["group"]].append(i)
    return [pair for members in groups.values() for pair in combinations(members, 2)]


def panel():
    if tuple(PLAN["corpus"]["speakers"]) != ps.SPEAKERS or any(
        ps.committed(ps.RESULTS / (name + ".json")) != sha for name, sha in PLAN["pins"].items()
    ):
        raise ValueError("Recorded translation references changed")
    files = ps.read("audio")["files"]
    result = {}
    for part in ("dev", "test"):
        result[part] = {}
        for speaker in ps.SPEAKERS:
            scripts = ps.meta("scripts", speaker, part, files)
            waves = ps.meta("waves", speaker, part, files)
            targets = ps.meta("targets", speaker, part, files) if part == "dev" else None
            rows = partition(scripts, waves, part, targets)
            if any(
                not x["file"].startswith(speaker + "/")
                or ps.sha("prosem-wave:" + x["file"]) != x["key"]
                for x in rows
            ):
                raise ValueError("Unexpected ProSem file")
            result[part][speaker] = rows
        if len({tuple(x["group"] for x in items) for items in result[part].values()}) != 1:
            raise ValueError("Asymmetric cross-reader assignment")
    return result


def inventory(data):
    return {
        "reader": ps.committed(Path("scripts/v6_recorded_panel.py")),
        "parts": {
            part: {
                speaker: {"rows": len(rows), "pairs": len(pairs(rows)), "selection": key(rows)}
                for speaker, rows in cohorts.items()
            }
            for part, cohorts in data.items()
        },
    }


def roster(part):
    receipt = read("panel")
    data = panel()
    if inventory(data) != {k: v for k, v in receipt.items() if k != "design"}:
        raise ValueError("Unverified speech translation panel")
    return data[part]


if __name__ == "__main__":
    selected = inventory(panel())
    lock("panel", selected)
    print(selected["parts"])
