import hashlib
import json
from collections import Counter
from pathlib import Path

from inkling_duplex.llm import Turn
from policy_spoken_arms import answer_hint
from policy_spoken_data import BASE, PANEL, ROOT, file_hash, metadata, read
from policy_spoken_question.screen import DESIGN, DIR, ROUTER, compare, control_settings, delivery

POLICY = BASE.parent
PUBLIC = ROOT / "out/policy/grounding/public"
CONVERSATIONS = {
    "ami_elicitation": ROOT / "out/policy/checks/frozen/scene_function.jsonl",
    "sbc_whisper": ROOT / "out/policy/checks/live/accepted.jsonl",
}


def cohort(settings, items, signals=("ordinary",), track=False):
    counts, changed = {k: Counter() for k in signals}, {k: [] for k in signals}
    n = previous = 0
    for i, (text, prior, cue) in enumerate(items):
        n += 1
        previous += int(not prior and bool(answer_hint(text)))
        for signal in signals:
            suffix = delivery(text, signal) if cue is None else cue
            route, different = compare(settings, text, suffix, prior)
            counts[signal][route] += 1
            if different:
                changed[signal].append(i)
    return {
        "n": n, "prior_first_turn_hint_shape": previous,
        "signals": {
            signal: {
                "routes": dict(counts[signal]),
                "prompt_changes": len(changed[signal]),
                **({"indices": changed[signal]} if track else {}),
            }
            for signal in signals
        },
    }


def single(texts):
    return ((text, (), None) for text in texts)


def original(settings):
    results = {}
    for source in ("grounding_scope_cases", "grounding_scope_paraphrases"):
        record = read(POLICY / f"{source}.json")
        for name, panel in record.items():
            if not isinstance(panel, list):
                continue
            if name.endswith("_prior"):
                items = ((record["followup"], (Turn("user", t), Turn("assistant", "Okay.")), None) for t in panel)
            else:
                items = single(panel)
            results[name] = cohort(settings, items, track=True)
    grounded = read(POLICY / "grounding_cases.json")["audit"]
    for role in ("user", "assistant"):
        items = ((q, (Turn(role, info),), None) for _, q, info, *_ in grounded)
        results[f"supplied_by_{role}"] = cohort(settings, items, track=True)
    results["no_source"] = cohort(settings, single(r[1] for r in grounded), track=True)
    extra = read(ROOT / "scripts/phase5_extra_scenarios.json")
    phase5 = [t for panel in extra.values() for t in panel]
    items = ((r["user_text"], (Turn("assistant", r["context"]),), None) for r in phase5)
    results["phase5_with_prior"] = cohort(settings, items, ("ordinary", "hesitant", "urgent"))
    results["phase5_first_turn_stress"] = cohort(settings, single(r["user_text"] for r in phase5))
    path, expected = read(POLICY / "grounding_protocol.json")["legacy"]["q2"]
    path = ROOT / path
    if file_hash(path) != expected:
        raise ValueError("Unexpected historic cues")
    cues = [json.loads(line)["cue_suffix"] for line in path.read_text().splitlines()]
    results["phase4_q2_cues_without_context"] = cohort(
        settings, ((json.JSONDecoder().raw_decode(c)[0], (), c) for c in cues), ("recorded",), track=True,
    )
    return results


def transfer():
    settings = control_settings()
    controls = read(DIR / "transfer.json")
    if controls["router_sha256"] != file_hash(ROUTER):
        raise ValueError("Changed gate after authoring transfer cases")
    return {
        "authored": {
            k: cohort(settings, single(controls[k]), tuple(DESIGN["signals"]), track=True)
            for k in ("facts", *DESIGN["protected"])
        },
        "original": original(settings),
    }


def public_input(name):
    info = read(POLICY / "grounding_public.json")["sources"][name]
    raw = (PUBLIC / Path(info["url"]).name).read_bytes()
    git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode())
    git_blob.update(raw)
    if git_blob.hexdigest() != info["blob"]:
        raise ValueError(f"Expected pinned {name} release")
    return raw


def natural():
    settings = control_settings()
    result = {}
    previous = read(POLICY / "grounding_controls.json")
    for label, path in CONVERSATIONS.items():
        if file_hash(path) != previous[label]["source_sha256"]:
            raise ValueError("Unexpected conversation archive")
        with path.open() as data:
            rows = [(item["text"], item["target"]) for item in map(json.loads, data)]
        result[label] = cohort(settings, single(t for t, _ in rows if t))
        positive = [t.rstrip(".!?") + "?" for t, target in rows if t and target]
        result[label + "_positive_question_mark"] = cohort(settings, single(positive), track=True)
    instructions = [json.loads(line)["prompt"] for line in public_input("ifeval").splitlines()]
    result["ifeval"] = cohort(settings, single(instructions), track=True)
    source = json.loads(public_input("squad"))
    for flag, label in ((True, "impossible"), (False, "answerable")):
        pairs = [
            (q["question"], (Turn("user", p["context"]), Turn("assistant", "Okay.")), None)
            for article in source["data"] for p in article["paragraphs"]
            for q in p["qas"] if q["is_impossible"] == flag
        ]
        result[f"squad_{label}_passage"] = cohort(settings, pairs)
        result[f"squad_{label}_no_passage"] = cohort(settings, single(t for t, _, _ in pairs))
    return result


def remainder():
    selected = {q["row"] for q in read(PANEL)["questions"]}
    prompts = [r["prompt"] for i, r in enumerate(metadata()) if i not in selected]
    if len(prompts) != 505:
        raise ValueError("Incorrect reference-only coverage panel")
    return cohort(control_settings(), single(prompts), tuple(DESIGN["signals"]))
