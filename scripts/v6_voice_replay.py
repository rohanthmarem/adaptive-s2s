import json

import numpy as np

from scripts.v6_voice_wiring import (
    BASE,
    ROOT,
    accuracy,
    design,
    model_path,
    read,
    windows,
)


def decisions(turn):
    good = any(s.evidence == "good" for s in turn.spans)
    suffix = "hesitation=high" in turn.formatted.split()
    if (suffix or turn.style.clarify_hint) and not good:
        raise ValueError("Unreliable speech triggered a clarification")
    return {
        "good": good,
        "suffix": suffix,
        "style": turn.style.clarify_hint,
        "hesitation": turn.ranking_logits["hesitation"],
        "urgency": "urgency=high" in turn.formatted.split(),
    }


def summarize(pairs, records):
    if sorted(np.ravel(pairs)) != list(range(len(records))):
        raise ValueError("Require one outcome per recording")
    available = np.array([row["good"] for row in records])[pairs]
    covered = available.all(axis=1)
    ranked = accuracy(pairs, [r["hesitation"] for r in records])
    result = {
        "rank": ranked["rank"],
        "ties": ranked["ties"],
        "covered": int(covered.sum()),
        "urgency_flags": sum(int(r.get("urgency", False)) for r in records),
    }
    for field in ("suffix", "style"):
        a, b = np.array([r[field] for r in records], dtype=bool)[pairs].T
        result[field] = {
            "both": int((covered & a & ~b).sum()),
            "tentative_positive": int(a.sum()),
            "firm_positive": int(b.sum()),
        }
    return result


def replay(rows, waves, model, quantiles, runtime, direction):
    import torch

    from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer

    pairs = design(rows)
    samples = [windows(wave) for wave in waves]
    report = {}
    for view in ("full", "prefix1600", "active800"):
        outcomes = {"v5": [], "mixed": []}
        independent = []
        errors = []
        for row, clips, wave in zip(rows, samples, waves, strict=True):
            audio = wave if view == "full" else clips[view]
            text = row["script_text"]
            base = CausalProsodyAnalyzer(student=model, quantiles=quantiles)
            live = CausalProsodyAnalyzer(student=model, quantiles=quantiles, affect=runtime)
            stream = runtime.stream()
            for i in range(0, len(audio) - 1279, 1280):
                stream.push(audio[i:i + 1280])
            outcomes["v5"].append(decisions(base.analyze(audio, text)))
            streamed = live.analyze(audio, text, affect_stream=stream)
            outcomes["mixed"].append(decisions(streamed))
            live.reset()
            offline = live.analyze(audio, text)
            errors.extend(abs(offline.ranking_logits[k] - v) for k, v in streamed.ranking_logits.items())
            if offline.formatted != streamed.formatted or offline.style != streamed.style:
                raise ValueError("Streaming changed the response conditioning")
            with torch.inference_mode():
                h = torch.cat(stream.segments, dim=1)
                pooled = runtime.model.pool(h, torch.ones(h.shape[:2], dtype=torch.bool))[0]
                independent.append(float(torch.dot(pooled, direction)))
        if not np.isfinite(errors).all() or max(errors) > 0.001:
            raise ValueError("Ranking logits differ between chunking modes")
        rank = accuracy(pairs, independent)
        report[view] = {
            "v6_only_rank": rank["rank"],
            "v6_only_ties": rank["ties"],
            "max_logit_error": max(errors),
            **{name: summarize(pairs, data) for name, data in outcomes.items()},
        }
    return report


def main():
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import load_causal_student
    from scripts.maptask_download import checksum

    torch.set_num_threads(1)
    folder = ROOT / "out/phase6"
    rows = [json.loads(line) for line in (folder / "wiring_32.jsonl").read_text().splitlines()]
    if len(design(rows)) != 16:
        raise ValueError("Expected complete wiring set")
    source = model_path("medium232", None)
    directory = BASE / "ranking/atVariant"
    head = directory / f"{source.stem}.pt"
    mixed = directory / f"{source.stem}_mixed.pt"
    state = torch.load(head, map_location="cpu", weights_only=True)
    if state["sha256"] != checksum(source):
        raise ValueError("Ranking head belongs to a different encoder")
    model, quantiles, sha = load_causal_student(model_path("v5", None))
    runtime = AffectRuntime.load(mixed)
    report = {
        "baseline": sha,
        "head": checksum(head),
        "mixed": checksum(mixed),
        "source": "scripted_train_only",
        "text": "fixed_script",
        "history": "reset_each_recording",
        "proxy": "hesitation_for_tentative",
        "pairs": 16,
        "views": replay(rows, read(rows), model, quantiles, runtime, state["hesitation"]["direction"]),
    }
    (folder / "voice_replay.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["views"])


if __name__ == "__main__":
    main()
