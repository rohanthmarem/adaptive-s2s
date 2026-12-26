from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryFile

import httpx
import soundfile as sf
from benchmark_policy_check import aligned, eligible, load_experiment, same_words
from calibrate_policy_check import CALIBRATION
from eval_policy import generate, local_server_url, write_json, write_lines
from policy_cases import planner_controls
from policy_check_data import DATA, DEST, digest, recording
from policy_metrics import check_reply
from train_policy_check import ARTIFACT

from inkling_duplex.llm import VOICE_PERSONA, Inkling, Turn, render_prompt
from inkling_duplex.policy import POLICY_GUIDANCE

ARMS = ("fused", "text", "swapped", "weak", "none")
WITH_CALIBRATION = (*ARMS, "balanced", "balanced_swapped")
CONTROL_IDS = ("platform_open", "platform_known", "literal", "math", "hold", "confirm", "decline")


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def pairs(rows, planner, changed_only=False):
    active = [r for r in rows if eligible(r)]
    result = []
    for pos, neg in same_words(active, require_voice=True):
        a, b = sorted((active[pos], active[neg]), key=lambda row: key(row["key"]))
        if changed_only:
            base = planner.score(a["text"])
            decisions = [
                base + planner.strength * planner.voice(r["voice"]) >= planner.threshold for r in (a, b)
            ]
            if decisions[0] == decisions[1]:
                continue
        result.append((a, b))
    return sorted(result, key=lambda pair: key("|".join(row["key"] for row in pair)))


def previous(row, records):
    index = int(row["key"].split("/")[1])
    current = records[index]
    for prior in reversed(records[:index]):
        if not prior["text"]:
            continue
        gap = current["start"] - prior["end"]
        if 0 <= gap <= 5 and prior["speaker"] is not None and prior["speaker"] != current["speaker"]:
            return (("assistant", prior["text"]),)
        break
    return ()


def listening_pairs(archive, out, labels):
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    missing = defaultdict(list)
    pairs = []
    for label in labels:
        meeting, _ = label["key"].split("/")
        clip = clips / (label["id"] + ".wav")
        start, end = label["frames"]
        if not clip.exists() or sf.info(clip).frames != (end - start) * 441:
            missing[meeting].append((clip, start, end))
        partner = label["paired_id"]
        if label["id"] < partner:
            pairs.append({"text": label["text"], "a": f"clips/{clip.name}", "b": f"clips/{partner}.wav"})
    if missing:
        with open_tar(archive, "r|gz", bufsize=524288) as files:
            for member in files:
                name = Path(member.name)
                if name.suffix.lower() != ".wav" or (meeting := name.stem.upper()) not in missing:
                    continue
                with TemporaryFile(dir=out) as raw:
                    shutil.copyfileobj(files.extractfile(member), raw, length=524288)
                    raw.seek(0)
                    with sf.SoundFile(raw) as source:
                        if source.samplerate != 22050:
                            raise ValueError("Expected original 22.05 kHz SBC audio")
                        for path, start, end in missing.pop(meeting):
                            source.seek(start * 441)
                            block = source.read((end - start) * 441, dtype="float32", always_2d=True)
                            if len(block) != (end - start) * 441:
                                raise ValueError("Truncated listening clip")
                            temp = path.with_suffix(".tmp.wav")
                            sf.write(temp, block.mean(axis=1), source.samplerate)
                            temp.replace(path)
                if not missing:
                    break
    if missing:
        raise ValueError("Missing recordings in the local SBC archive")
    return pairs


def requests(planner, example_id, history, text, actual, donor, balanced=None):
    jobs = []
    for arm in WITH_CALIBRATION if balanced else ARMS:
        model = balanced if arm.startswith("balanced") else planner
        plan = model.plan(
            text,
            donor if arm.endswith("swapped") else actual,
            mode=arm if arm in ("text", "none") else "fused",
            evidence="weak" if arm == "weak" else "good",
            history=[message for _, message in history],
        )
        turns = [Turn(role, message) for role, message in history] + [Turn("user", plan.rendered_text)]
        prompt = (
            ""
            if plan.direct_reply
            else render_prompt(VOICE_PERSONA + POLICY_GUIDANCE, turns, effort=0, think=False)
        )
        jobs.append(
            {
                "id": example_id,
                "arm": arm,
                "action": plan.action,
                "prompt": prompt,
                "direct_reply": plan.direct_reply,
            }
        )
    if balanced and not {j["prompt"] for j in jobs[len(ARMS) :]} <= {j["prompt"] for j in jobs[: len(ARMS)]}:
        raise ValueError("Downweighting voice unexpectedly introduced a new prompt")
    return jobs


def suite(data, out, artifact, count, changed_only=False, compare_calibration=False):
    candidates = []
    for split in ("other", "test"):
        planner, _, rows, _, _ = load_experiment(out, artifact, split)
        candidates.append(pairs(rows, planner, changed_only))
    fixtures = [pair for group in zip_longest(*candidates) for pair in group if pair][:count]
    if not fixtures:
        raise ValueError("No matched recordings")
    balanced = None
    if compare_calibration:
        settings = json.loads(CALIBRATION.read_text())
        if digest(artifact) != settings["source_sha256"]:
            raise ValueError("Compare calibration against the original checkpoint")
        balanced = replace(planner, strength=settings["strength"])
    jobs, labels, source = [], [], []
    for pair in fixtures:
        clips = list(aligned(pair, data, out))
        source.extend(clips)
        for j, row in enumerate(pair):
            example_id = key(row["key"])
            _, records = recording(data, out, row["split"], row["meeting"])
            history = previous(row, records)
            jobs.extend(requests(planner, example_id, history, row["text"], clips[j], clips[1 - j], balanced))
            labels.append(
                {
                    "id": example_id,
                    "split": row["split"],
                    "key": row["key"],
                    "paired_id": key(pair[1 - j]["key"]),
                    "frames": [row["start"], row["end"]],
                    "text": row["text"],
                    "history": history,
                    "target": row["target"],
                }
            )
    ordered = sorted(source, key=lambda x: planner.score("", x))
    controls = {}
    cases = {c.group_id: c for c in planner_controls()}
    for name in CONTROL_IDS:
        case = cases[f"ctrl_{name}"]
        batch = requests(planner, case.group_id, case.history, case.text, ordered[-1], ordered[0], balanced)
        if len({(j["prompt"], j["direct_reply"]) for j in batch}) != 1:
            raise ValueError(f"Audio changed a protected request {case.group_id}")
        jobs.extend(batch)
        controls[case.group_id] = case
    return jobs, labels, controls


def score(replies, labels, controls, compare_calibration=False):
    expected = WITH_CALIBRATION if compare_calibration else ARMS
    grouped = defaultdict(dict)
    for row in replies:
        if row["arm"] in grouped[row["id"]]:
            raise ValueError("Duplicate reply")
        grouped[row["id"]][row["arm"]] = row["reply"]
    if any(set(values) != set(expected) or values["text"] != values["weak"] for values in grouped.values()):
        raise ValueError("Incomplete or inconsistent paired replies")
    if set(grouped) != set(controls) | {item["id"] for item in labels}:
        raise ValueError("Unexpected response identifiers")
    passed = {
        name: all(check_reply(case, reply) for reply in grouped[name].values())
        for name, case in controls.items()
    }
    comparisons, mapping = [], {}
    for item in labels:
        i = item["id"]
        if compare_calibration:
            trial_id = key(i + "distinct")
            options = sorted(set(grouped[i].values()), key=lambda reply: key(trial_id + reply))
            if len(options) < 2:
                continue
            if len(options) > 2:
                raise ValueError("Expected at most a plain and a hinted answer")
            comparisons.append(
                {
                    "id": trial_id,
                    "history": item["history"],
                    "text": item["text"],
                    "a": options[0],
                    "b": options[1],
                }
            )
            mapping[trial_id] = {
                "example": i,
                "arms_by_option": [
                    [arm for arm in expected if grouped[i][arm] == value] for value in options
                ],
            }
            continue
        for alternative in ("text", "swapped"):
            trial_id = key(i + alternative)
            arms = sorted(("fused", alternative), key=lambda arm: key(trial_id + arm))
            a, b = (grouped[i][arm] for arm in arms)
            if a == b:
                continue
            comparisons.append(
                {"id": trial_id, "history": item["history"], "text": item["text"], "a": a, "b": b}
            )
            mapping[trial_id] = {"example": i, "arms": arms}
    summary = {
        "paired_examples": len(labels),
        "different_from_fused": {
            arm: sum(grouped[r["id"]]["fused"] != grouped[r["id"]][arm] for r in labels)
            for arm in expected
            if arm != "fused"
        },
        "control_pass": passed,
    }
    return summary, sorted(comparisons, key=lambda item: item["id"]), mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prompts", "generate"), default="prompts", nargs="?")
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=DEST / "prompts")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--changed-only", action="store_true")
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--compare-calibration", action="store_true")
    parser.add_argument("--url", type=local_server_url)
    parser.add_argument("--model-id")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=72)
    parser.add_argument("--lora-id", type=int)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.pairs < 1 or args.max_tokens < 1:
        parser.error("Use positive pair and token counts")
    if args.mode == "generate" and not (args.url and args.model_id):
        parser.error("Generation requires a local --url and an immutable --model-id")
    jobs, labels, controls = suite(
        args.sbc, args.data, args.model, args.pairs, args.changed_only, args.compare_calibration
    )
    out = args.out / ("changed" if args.changed_only else "sample")
    write_lines(out / "requests.jsonl", jobs)
    write_lines(out / "labels.jsonl", labels)
    if args.audio:
        blind = listening_pairs(args.sbc / "SBCSAE.tar.gz", out, labels)
        write_lines(out / "blind_audio.jsonl", blind)
    print(
        len(labels) // 2,
        "pairs",
        len(controls),
        "controls",
        len(jobs),
        "jobs",
        len({j["prompt"] for j in jobs if j["prompt"]}),
        "unique decodes",
    )
    if args.mode == "prompts":
        return
    adapters = None if args.lora_id is None else [{"id": args.lora_id, "scale": args.lora_scale}]
    config = {"temperature": 0.0, "max_tokens": args.max_tokens, "slot": args.slot, "lora": adapters}
    llm = Inkling(args.url, **config)
    llm.client.close()
    config["model_id"] = args.model_id
    with httpx.Client(timeout=120, trust_env=False) as llm.client:
        replies = generate(llm, jobs, config, out)
    write_lines(out / "replies.jsonl", replies)
    summary, comparisons, mapping = score(replies, labels, controls, args.compare_calibration)
    if args.audio:
        for row in comparisons:
            row["audio"] = f"clips/{mapping[row['id']]['example']}.wav"
    write_lines(out / "blind.jsonl", comparisons)
    write_json(out / "mapping.json", mapping)
    write_json(out / "summary.json", summary | {"config": config, "changed_only": args.changed_only})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
