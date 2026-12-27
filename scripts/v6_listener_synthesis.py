import argparse
import json
from pathlib import Path


def aligned(mapping, scores):
    targets = mapping["target_asr"]
    if set(targets) != {"a", "b"} or any(
        i is not None and (type(i) is not int or not 0 <= i < len(scores))
        for i in targets.values()
    ):
        raise ValueError("Invalid word target")
    return {key: None if pos is None else scores[pos] for key, pos in targets.items()}


def original_scores(words, saved, scores):
    expected = [
        {"text": w["text"], "start": w["start"], "end": w["end"], "focus_id": code}
        for w, code in zip(words, scores, strict=True)
    ]
    if saved != expected:
        raise ValueError("Original detector changed")


def run():
    import soxr
    import torch
    from synthesis_focus_native_run import clip
    from synthesis_focus_native_study import RESULTS, STUDY, arms, plan
    from synthesis_focus_render import RATE, waveform
    from synthesis_focus_score import detector_stats, read_scores
    from v6_tokens import AcousticUnits, AffectRuntime, note_states

    from adaptive_s2s.types import Transcript, Word
    from scripts.v6_libri_features import TICKS
    from scripts.v6_listener_calibrate import DESIGN, SPEC, digest, read_heads

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = SPEC["synthesis"]
    folder = STUDY / "held"
    sources = {
        "signals": folder / "signals.json",
        "asr": STUDY / "held_asr_sha256.json",
        "targets": STUDY / "held_alignment.jsonl",
        "counts": RESULTS / "focus_native.json",
    }
    if any(digest(path) != cfg[name] for name, path in sources.items()):
        raise ValueError("Synthesis inputs differ from freeze")
    reference = json.loads(sources["counts"].read_bytes())
    rows = [json.loads(line) for line in sources["targets"].read_bytes().splitlines()]
    hashes = json.loads(sources["asr"].read_bytes())
    heads, _ = read_heads()
    if set(heads) != set(cfg["compare"]):
        raise ValueError("Changed readouts")
    runtime = AffectRuntime.load(TICKS)
    units = runtime.units or AcousticUnits.load(TICKS)
    seen = {}
    total = 0
    tokens = 0
    decisions = {k: [] for k in heads}
    for row, mapped in zip(plan("held"), rows, strict=True):
        if row != {k: v for k, v in mapped.items() if k != "variants"} or set(
            mapped["variants"]
        ) != set(arms("held")):
            raise ValueError("Mismatched plan")
        variants = {k: {} for k in heads}
        for arm in arms("held"):
            item = clip(folder, row, arm)
            pcm = item["pcm_sha256"]
            mapping = mapped["variants"][arm]
            if (
                mapping["clip_id"] != item["id"]
                or mapping["pcm_sha256"] != pcm
                or hashes[pcm] != mapping["asr_sha256"]
                or digest(folder / "asr" / (pcm + ".json")) != hashes[pcm]
            ):
                raise ValueError("Mismatched waveform identifier or clock")
            sound = waveform(folder, item)
            if pcm not in seen:
                clock = read_scores(folder, "asr", pcm)
                transcript = Transcript(
                    clock["text"], [Word(**w) for w in clock["words"]]
                )
                audio = soxr.resample(sound, RATE, 16000)
                trace, states = note_states(
                    audio, runtime, units, transcript, 1, "turn"
                )
                scores = {}
                for name, head in heads.items():
                    head.attach(trace, states.numpy())
                    scores[name] = [w.get("focus_id") for w in trace["words"]]
                saved = read_scores(folder, "detector", pcm)["words"]
                original_scores(clock["words"], saved, scores["expresso"])
                tokens += len(saved)
                seen[pcm] = scores
            for name, data in variants.items():
                data[arm] = {"asr": {"scores": aligned(mapping, seen[pcm][name])}}
            total += 1
        for name, results in decisions.items():
            results.append({"id": row["id"], "variants": variants[name]})
    if len(rows) != 48 or len(seen) != 275 or total != 432 or set(seen) != set(hashes):
        raise ValueError("Incomplete held clips")
    estimates = {
        name: {k: detector_stats(records, k) for k in cfg["arms"]}
        for name, records in decisions.items()
    }
    for key, row in estimates["expresso"].items():
        if row != reference["results"][key]["v6"]:
            raise ValueError("Original aggregate changed")
    return {
        "protocol": digest(DESIGN),
        "code": digest(Path(__file__)),
        "calibration": digest(DESIGN.with_name("listener_calibration.json")),
        "opened": True,
        "human_judgments": 0,
        "shared_encoder": True,
        "pairs": len(rows),
        "renders": total,
        "unique_pcm": len(seen),
        "verified_word_scores": tokens,
        "results": estimates,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    doc = run()
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    for name, scores in doc["results"].items():
        print(name, {k: v["counts"].get("win", 0) for k, v in scores.items()})
