import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts import v6_prosem as ps

DESIGN = Path("experiments/encoder_v6/firm_source_plan.json")
PLAN = json.loads(DESIGN.read_text())
ROOT = Path(PLAN["privacy"]["local_manifest"])
READINGS = ("firm", "tentative")


def literals(blob, spec):
    if hashlib.sha256(blob).hexdigest() != spec["sha"]:
        raise ValueError("Changed public recipe")
    expected = set(spec["members"])
    values = {}
    for stmt in ast.parse(blob).body:
        if not isinstance(stmt, ast.Assign):
            continue
        targets = [n.id for n in stmt.targets if isinstance(n, ast.Name) and n.id in expected]
        if not targets:
            continue
        if len(stmt.targets) != 1 or targets[0] in values:
            raise ValueError("Ambiguous recipe assignment")
        values[targets[0]] = ast.literal_eval(stmt.value)
    if set(values) != expected:
        raise ValueError("Incomplete recipe")
    return values


def normalize(phrase):
    if not isinstance(phrase, str) or not phrase.isprintable():
        raise ValueError("Expected printable public speech")
    words = " ".join(re.findall("[a-z0-9]+", phrase.lower()))
    if not words:
        raise ValueError("Expected nonempty words")
    return words


def expand(data):
    sampling = PLAN["sampling"]
    instructions = data["DELIVERY_INSTRUCTIONS"]
    if len({normalize(instructions.get(k)) for k in READINGS}) != 2:
        raise ValueError("Expected two distinct requested readings")
    voices = {k: data["SYNTH_VOICES_" + k.upper()] for k in ("train", "val")}
    if any(v != tuple(sampling[k]["voices"]) for k, v in voices.items()):
        raise ValueError("Changed voice panel")
    counts = {k: {"paired": 0, "override": 0} for k in voices}
    rows = []
    seen = [set() for _ in range(3)]
    seed = PLAN["host"]["seed"]
    for override, group in enumerate(("SYNTH_FIRM_TENTATIVE_SCRIPTS", "SYNTH_OVERRIDE_SCRIPTS")):
        for row in data[group]:
            if not isinstance(row, tuple) or len(row) != 6 - override:
                raise ValueError("Invalid script dimensions")
            key, split, prior, script, *targets = row
            if split not in voices or (override and split != "train"):
                raise ValueError("Invalid partition")
            for used, item in zip(seen, (key, prior, script), strict=True):
                identity = normalize(item)
                if identity in used:
                    raise ValueError("Repeated wording, context or ID")
                used.add(identity)
            if len({normalize(v) for v in targets}) != len(targets):
                raise ValueError("Collapsed reply contrast")
            counts[split]["override" if override else "paired"] += 1
            references = dict(zip(("plain",) if override else READINGS, targets, strict=True))
            for speaker in voices[split]:
                for delivery in ("tentative",) if override else READINGS:
                    rows.append(
                        {
                            "ordinal": len(rows),
                            "seed": seed,
                            "speaker": speaker,
                            "text": script,
                            "instruct": instructions[delivery],
                            "script_id": key,
                            "split": split,
                            "prior": prior,
                            "delivery": delivery,
                            "override": bool(override),
                            "references": references.copy(),
                        }
                    )
                seed += 1
    for split, groups in counts.items():
        for name, count in groups.items():
            if count != sampling[split][name + "_scripts"]:
                raise ValueError("Changed synthetic denominator")
    if len(rows) != sampling["rows"]:
        raise ValueError("Unexpected rendering count")
    return rows


def project(rows):
    return [
        {
            "ordinal": r["ordinal"],
            "seed": r["seed"],
            "speaker": r["speaker"],
            "text": r["text"],
            "instruct": r["instruct"],
        }
        for r in rows
    ]


def examples():
    spec = PLAN["recipe"]
    blob = subprocess.check_output(["git", "show", spec["commit"] + ":" + spec["file"]])
    return expand(literals(blob, spec))


def inputs():
    rows = examples()
    path = ROOT / "utterances.json"
    ps.write_json(path, project(rows))
    return path


def summary():
    rows = examples()
    return {
        "plan": ps.committed(DESIGN),
        "source": ps.committed(Path("scripts/v6_firm_source.py")),
        "projected_sha256": ps.digest(inputs()),
        "script_count": len({r["script_id"] for r in rows}),
        "voices": len({r["speaker"] for r in rows}),
        "renders": len(rows),
        "paired": len([r for r in rows if r["delivery"] == "firm"]),
        "overrides": sum(r["override"] for r in rows),
    }


if __name__ == "__main__":
    result = summary()
    ps.write_json(DESIGN.with_name("firm_inputs.json"), result)
    print({k: v for k, v in result.items() if type(v) is int})
