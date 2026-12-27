import argparse
from pathlib import Path

from policy_reply_pilot import EXP, LOCK, OBSERVED, ROOT, WORK, read, save, sha, stamp
from policy_reply_pilot.capture import inputs, observations
from policy_reply_pilot.index import bind
from policy_reply_pilot.render import Renderer, fact_profile
from policy_reply_pilot.study import identify, initial, speech_checks

METHOD = EXP / "analysis.json"
PAIR_TABLE = WORK / "paired_training.json"


def implementation():
    folder = Path(__file__).resolve().parent
    files = [
        LOCK, PAIR_TABLE, *(folder / f"{n}.py" for n in ("render", "study", "__main__")),
        ROOT / "scripts/reasoning_branch_tokens.py", ROOT / "scripts/policy_spoken_question/__init__.py",
        *(ROOT / f"src/inkling_duplex/{n}.py" for n in ("llm", "policy", "engine", "reasoning")),
    ]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def prepare():
    items = inputs()
    pairs, manifest, qwen = bind()
    lock = read(LOCK)
    if items != manifest or stamp([(a["id"], b["id"]) for a, b in pairs]) != lock["ordered_pairs"]:
        raise ValueError("Training assignments changed")
    if qwen != lock["qwen_audit"]:
        raise ValueError("Different Qwen training inputs")
    save(PAIR_TABLE, pairs)
    save(METHOD, implementation())
    print("bound analysis", sha(METHOD))


def preflight(acoustic):
    items = inputs()
    data = observations(items) if acoustic else []
    if data and len({r["resampled"] for r in data}) != len(data):
        raise ValueError("Repeated speech after resampling")
    renderer = Renderer()
    views = renderer.profiles(items, data)
    settings = renderer.settings
    facts = None if acoustic else fact_profile(renderer)
    budget = {"context": renderer.context, "answer": renderer.reserve}
    pairs = read(PAIR_TABLE)
    for pair in pairs:
        for t in pair:
            t.update(views[t["id"]])
    if not acoustic:
        return {
            "metadata": initial(pairs), "candidate_training_facts": facts, "qwen_input_only": read(LOCK)["qwen_audit"],
            "native_budget": budget,
        }
    return {
        "capture_digest": sha(OBSERVED), "asr": speech_checks(pairs),
        **{name: identify(pairs, name, settings) for name in ("actual", "reference", "normalized")},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "verify", "score"))
    parser.add_argument("--acoustic", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.acoustic:
            parser.error("Prepare the training manifest before acoustic replay")
        prepare()
        return
    if read(METHOD) != implementation():
        raise ValueError("Reply feasibility method changed")
    path = EXP / ("acoustic.json" if args.acoustic else "inventory.json")
    result = preflight(args.acoustic)
    if args.stage == "verify":
        if result != read(path):
            raise ValueError(f"Changed {path.name}")
    else:
        save(path, result)
    print(path.name, sha(path))


if __name__ == "__main__":
    main()
