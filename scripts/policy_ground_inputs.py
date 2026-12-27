import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/policy/grounding")
PLAN_PATH = ROOT / "pilot.json"
PROPOSAL_PATH = ROOT / "native_residual.json"
PLAN = json.loads(PLAN_PATH.read_bytes())
PANEL_PATH = ROOT / PLAN["inputs"]["file"]
PANEL = json.loads(PANEL_PATH.read_bytes())
PROPOSAL = json.loads(PROPOSAL_PATH.read_bytes())
RUNTIME = PLAN["runtime"]
SCRIPTS = (
    Path("scripts/policy_ground_inputs.py"),
    Path("scripts/policy_ground_capture.py"),
    Path("scripts/policy_ground_review.py"),
)
JOURNAL = ROOT / "pilot_calls.jsonl"
PREDICTIONS = ROOT / "pilot_predictions.json"
BALLOT = ROOT / "pilot_grades.json"
RESULT = ROOT / "pilot_score.json"
SYSTEMS = {
    "base": PLAN["systems"]["base"],
    "grounded": PLAN["systems"]["base"] + "\n" + PROPOSAL["generation"]["system_append"],
}
RESERVED = ("<|", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(canonical(value).encode())


def unique_fields(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "Duplicate JSON key")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def committed(path, blob=None):
    raw = path.read_bytes()
    key = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"HEAD:{path}"], stdin=subprocess.DEVNULL
    ).decode().strip()
    require(blob is None or key == blob, "Registration changed")
    require(raw == subprocess.check_output(["git", "cat-file", "blob", key]), "Uncommitted file")
    return raw


def write_once(path, value):
    raw = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"file": str(path), "sha256": sha(raw)}))


def clean_text(value):
    return isinstance(value, str) and value.strip() == value and bool(value) and not any(
        tag in value for tag in RESERVED
    )


def dialogues(panel):
    spec = PLAN["inputs"]
    require(set(panel) == {"lines", "pairs"}, "Unexpected data columns")
    require(sorted(panel["lines"]) == spec["source_lines"], "Unexpected public stem")
    families = PLAN["scoring_only"]["families"]
    result = {}
    counts = Counter()
    for pair in panel["pairs"]:
        require(
            set(pair) == {"id", "line", "task", "context", "followup"},
            "Only visible dialogue fields and scheduling identifiers allowed",
        )
        key = pair["id"]
        require(
            key in PLAN["scoring_only"]["moves_by_context"]
            and key[0] in families
            and key[1:] in ("1", "2", "3", "4")
            and pair["line"] in panel["lines"],
            "Unexpected twin",
        )
        contexts = pair["context"]
        suffix = pair["followup"]
        final = panel["lines"][pair["line"]] + (" " + suffix if suffix else "")
        require(
            isinstance(contexts, list)
            and len(contexts) == len(set(contexts)) == 2
            and all(clean_text(t) for t in [*contexts, pair["task"], final])
            and (not suffix or clean_text(suffix)),
            "Malformed dialogue",
        )
        counts[key[0], pair["line"], bool(suffix)] += 1
        for side, previous in enumerate(contexts):
            require((key, side) not in result, "Duplicate context")
            result[key, side] = (pair["task"], previous, final)
    require(
        len(counts) == 4 * len(families)
        and set(counts.values()) == {1}
        and len(result) == len(set(result.values())) == spec["contexts"]
        and len(panel["pairs"]) == spec["pairs"],
        "Missing, repeated or unbalanced context",
    )
    return result


def messages(dialogue, arm):
    task, previous, final = dialogue
    return [
        {"role": "system", "content": SYSTEMS[arm]},
        {"role": "user", "content": task},
        {"role": "assistant", "content": previous},
        {"role": "user", "content": final},
    ]


def schedule(items):
    seed = RUNTIME["order_seed"]
    order = []
    for key, side in sorted(items, key=lambda unit: digest([seed, "context", unit])):
        first = int(digest([seed, "side", key[0]])[:2], 16) % 2
        first ^= int(key[1]) > 2
        arms = ("base", "grounded") if side == first else ("grounded", "base")
        for arm in arms:
            order.append((key, side, arm))
    require(len(order) == len(set(order)) == RUNTIME["calls"], "Wrong number of calls")
    return order


def prompts():
    items = dialogues(PANEL)
    return [messages(items[key, side], arm) for key, side, arm in schedule(items)]


def registration():
    spec = PLAN["inputs"]
    members = parse(committed(Path(spec["development_membership"]), spec["membership_blob"]))
    require(
        members["cohort"] == spec["cohort"]
        and sorted(members["topic_terms"]) == ["cremad_" + s for s in spec["source_lines"]],
        "Public development split mismatch",
    )
    paths = {
        PLAN_PATH: "80bd50e4b49c5f6232c8afe02b25a9d2b9522f5f",
        PANEL_PATH: spec["git_blob"],
        PROPOSAL_PATH: spec["proposal_blob"],
        Path(RUNTIME["decoder"]): RUNTIME["decoder_blob"],
        **dict.fromkeys(SCRIPTS),
    }
    order = prompts()
    require(len(set(map(digest, order))) == len(order), "Repeated model request")
    return {
        "files": {str(path): sha(committed(path, blob)) for path, blob in paths.items()},
        "ordered_prompts": digest(order),
        "count": len(order),
    }
