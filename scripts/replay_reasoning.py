import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from benchmark_reasoning import ROOT, benchmark, describe_us, digest, source_hashes

from inkling_duplex.llm import END, MODEL, TEXT, USER
from inkling_duplex.reasoning import plan_reasoning


def transcript(prompt):
    header, marker, content = prompt.rpartition(USER + TEXT)
    suffix = END + MODEL + TEXT
    if not marker or USER in header or not content.endswith(suffix):
        raise ValueError("Expected one user turn with the forced text opener")
    text = content.removesuffix(suffix)
    if "<|" in text:
        raise ValueError("Unexpected control token in the question")
    return text


def expected_minutes(text):
    times = re.findall(r"\b\d\d:\d\d\b", text)
    start, end = [datetime.strptime(t, "%H:%M") for t in times]
    duration, _ = map(int, re.findall(r"\b(\d+) minutes\b", text))
    return (end - start - timedelta(minutes=duration)) // timedelta(minutes=1)


def cached_scores(checks, responses):
    if responses.keys() != checks.keys():
        raise ValueError("Missing or unexpected replies")
    groups = {}
    rows = []
    for key, (prompt, expected) in checks.items():
        reply = responses[key].lower().strip()
        match = re.match(r"(yes|no)\b", reply)
        answer = match[1] if match else None
        mentions = re.findall(r"\b(\d+|ten) minutes?\b", reply)
        minutes = None
        if len(mentions) == 1:
            minutes = 10 if mentions[0] == "ten" else int(mentions[0])
        gold = expected_minutes(transcript(prompt))
        pair, side = key.rsplit("-", 1)
        groups.setdefault(pair, {})[side] = (answer == expected, minutes == gold)
        rows.append(
            {"id": key, "answer": answer, "expected": expected, "minutes": minutes, "expected_minutes": gold}
        )
    if any(set(group) != {"0", "1"} for group in groups.values()):
        raise ValueError("Incomplete counterfactual pair")
    return {
        "n": len(rows),
        "pairs": len(groups),
        "correct": sum(r["answer"] == r["expected"] for r in rows),
        "answers": Counter(r["answer"] or "unparsed" for r in rows),
        "gap_parsed": sum(r["minutes"] is not None for r in rows),
        "gap_match": sum(r["minutes"] == r["expected_minutes"] for r in rows),
        "both": sum(r["answer"] == r["expected"] and r["minutes"] == r["expected_minutes"] for r in rows),
        "pairs_correct": sum(all(answer for answer, _ in g.values()) for g in groups.values()),
        "pairs_both": sum(all(answer and gap for answer, gap in g.values()) for g in groups.values()),
        "rows": rows,
    }


def read_optimized(directory, prompts):
    paths = sorted(directory.glob("controls-optimized*/rows.jsonl"))
    rows = {}
    settings = None
    for path in paths:
        config = json.loads(path.with_name("settings.json").read_text())
        config.pop("controls")
        if settings is not None and settings != config:
            raise ValueError("Decoder settings changed across restarts")
        settings = config
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row["suite"], row["id"])
            if (
                key in rows
                or key not in prompts
                or row["prompt_sha256"] != sha256(prompts[key].encode()).hexdigest()
            ):
                raise ValueError(f"Unexpected, duplicate or modified prompt for {key}")
            if row["text"] != "".join(row["pieces"]) or row["first_phrase_s"] <= 0:
                raise ValueError(f"Missing text or timing for {key}")
            rows[key] = row
    if prompts.keys() != rows.keys() or not settings:
        raise ValueError("Incomplete cached run")
    return rows, settings, {str(path.relative_to(directory)): digest(path) for path in paths}


def asr_screen(folder):
    paths = sorted(folder.glob("SBC*.json"))
    if not paths:
        raise FileNotFoundError("Missing saved Whisper transcripts")
    texts = []
    for path in paths:
        batch = json.loads(path.read_text())
        if batch["source"]["decoder"] != "whisper_cpu_fp32" or len(batch["words"]) != len(
            batch["source"]["intervals"]
        ):
            raise ValueError(f"Unexpected recognition cache at {path}")
        texts.extend(batch["words"])
    nonempty = [text for text in texts if text.strip()]
    return {
        "source": {p.name: digest(p) for p in paths},
        "all": len(texts),
        "nonempty": len(nonempty),
        "distinct_nonempty": len(set(nonempty)),
        "triggers": sum(plan_reasoning(text) is not None for text in nonempty),
    }


def replay(directory, rounds, whisper):
    from benchmark_decode_placement import scheduling_checks
    from pilot_dataset import PilotExample

    checks = scheduling_checks()
    if json.loads((directory / "scheduling.json").read_text()) != json.loads(json.dumps(checks)):
        raise ValueError("Original scheduling questions or labels changed")
    controls = [PilotExample(**r) for r in json.loads((directory / "controls.json").read_text())]
    if len(controls) != 110 or len({c.example_id for c in controls}) != 110 or len(checks) != 24:
        raise ValueError("Expected 110 unique Phase 4 controls and 24 scheduling checks")
    prompts = {("control", c.example_id): c.render_inkling()[0] for c in controls}
    prompts.update({("scheduling", key): prompt for key, (prompt, _) in checks.items()})
    rows, settings, hashes = read_optimized(directory, prompts)
    runs = {key: rows["scheduling", key] for key in checks}
    questions = {key: transcript(prompt) for key, (prompt, _) in checks.items()}
    plans = {key: plan_reasoning(text) for key, text in questions.items()}
    original = {key: row["text"] for key, row in runs.items()}
    routed = {key: plan.direct_reply if plan else original[key] for key, plan in plans.items()}
    baseline = cached_scores(checks, original)
    stored = json.loads((directory / "summary.json").read_text())["scheduling"]["optimized"]
    if baseline["correct"] != stored["correct"] or baseline["pairs_correct"] != stored["both_correct"]:
        raise ValueError("Saved decoder summary does not match the rows")
    return {
        "source": source_hashes(),
        "run": directory.name,
        "cache_hashes": hashes,
        "decoder": {
            "model": Path(settings["command"][settings["command"].index("-m") + 1]).name,
            **{key: settings[key] for key in ("max_tokens", "lora_scale", "cache", "temperature")},
            "prefix_hits": sum(row["server"]["cache_n"] == row["prefix_tokens"] for row in runs.values()),
            "first_phrase_after_prime": describe_us([r["first_phrase_s"] * 1e9 for r in runs.values()]),
            "prime_to_first_phrase": describe_us(
                [(r["prime_s"] + r["first_phrase_s"]) * 1e9 for r in runs.values()]
            ),
        },
        "original": baseline,
        "routed": cached_scores(checks, routed),
        "planner": {
            "direct_answers": sum(p is not None and p.action == "answer" for p in plans.values()),
            "timing": benchmark([(text, {}) for text in questions.values()], rounds),
        },
        "phase4": {
            "rows": len(controls),
            "unique_texts": len({c.user_text for c in controls}),
            "triggers_without_history": sum(plan_reasoning(c.user_text) is not None for c in controls),
            "triggers_with_history": sum(
                plan_reasoning(c.user_text, history=[t["text"] for t in c.history]) is not None
                for c in controls
            ),
            "timing_without_history": benchmark([(c.user_text, {}) for c in controls], rounds),
        },
        "asr_screen": asr_screen(whisper),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Verify and replay cached decoder rows without running inference."
    )
    parser.add_argument("--run", type=Path, default=ROOT / "out/decode/q2-real")
    parser.add_argument("--whisper", type=Path, default=ROOT / "out/policy/checks/whisper")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.run, args.rounds, args.whisper)
    rendered = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
