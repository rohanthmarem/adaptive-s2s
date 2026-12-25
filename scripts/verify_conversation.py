import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from bridge_delivery import MODELS, examples
from score_conversation import partitions
from score_intonation import key, selected
from score_transcript import counts, matching, reference, summarize
from score_verbatim import BLOCK, REVISION
from train_intonation import NOVEL, PROMPTS, TRAIN_FORMS, paired_scores
from transformers import AutoTokenizer

from adaptive_s2s.conversation import (
    AGENT_PEAK,
    JOINT_AGENT_PEAK,
    agent_input,
    annotated_text,
)
from adaptive_s2s.conversation_model import load_conversation
from adaptive_s2s.delivery import decode
from adaptive_s2s.delivery_model import RATE, pack_codes


def read(path):
    return json.loads(path.read_text())


def check_meetings(directory, root, tokenizer):
    model = load_conversation(root / "wavlm-42/scratch.pt")
    manifest = read(directory / "manifest.json")
    groups = partitions(manifest)
    assert [len(groups[k]["meetings"]) for k in ("train", "validation", "test")] == [18, 4, 4]
    assert [groups[k]["speakers"] for k in ("train", "validation", "test")] == [35, 5, 11]
    counts = Counter()
    for name in groups["test"]["meetings"]:
        packet = read(root / "full" / f"{name}.tokens.json")
        result = read(root / "full" / f"{name}.reading.json")
        agent = read(root / "full" / f"{name}.agent.json")
        marked = (root / "full" / f"{name}.annotated.txt").read_text().removesuffix("\n")
        ids = [i for s in packet["segments"] for i in s["ids"]]
        features = np.load(directory / "wavlm" / f"{name}.npy")
        with torch.inference_mode():
            computed = pack_codes(model.codec.encode(torch.tensor(features, dtype=torch.float32))).tolist()
        assert computed == ids
        assert decode({**packet, "transcript": None}, model)["events"] == result["events"]
        assert agent_input(result) == agent
        assert marked == annotated_text(result)
        assert not any(e["cue"] not in {"pause", "possible um or uh"} for e in agent["audible_cues"])
        with np.load(directory / f"{name}.npz") as data:
            truth = reference(data["labels"][:, 1])
        spans = [(c["start"], c["end"]) for c in agent["audible_cues"] if c["cue"] == "possible um or uh"]
        counts.update(
            raw_audio_ids=len(ids),
            seconds=packet["samples_16k"] / RATE,
            words=len(result["words"]),
            selected=len(spans),
            selected_matches=len(matching(truth, spans, "iou")),
        )
        text = result["text"]
        for k, prompt in {
            "words_only": text,
            "decimal": text + "\n" + " ".join(map(str, ids)),
            "agent_json": json.dumps(agent, separators=(",", ":"), ensure_ascii=False),
            "inline": marked,
        }.items():
            counts[k] += len(tokenizer.encode(prompt, add_special_tokens=False, verbose=False))
    report = read(root / "agent-cues.json")
    assert model.fingerprint == report["model_sha256"]
    assert AGENT_PEAK == report["development"]["cut"]
    assert counts["selected"] == report["AMI"]["selected"]["predicted"]
    assert counts["selected_matches"] == report["AMI"]["selected"]["hits"]
    return dict(counts)


def check_verbatim(directory, root):
    meetings = read(directory / "manifest.json")
    report = read(root / "verbatim.json")
    assert report["revision"] == REVISION
    clips = 0
    for metric in ("iou", "midpoint"):
        rows = {}
        for m in meetings:
            if m["split"] != "test":
                continue
            name = m["meeting"]
            spans = []
            for start in range(0, m["samples"], BLOCK):
                chunk = read(root / "verbatim" / f"{name}-{start}.json")
                assert chunk["revision"] == REVISION and chunk["start"] == start
                assert chunk["n"] == min(BLOCK, m["samples"] - start)
                spans.extend(chunk["spans"])
                if metric == "iou":
                    clips += 1
            with np.load(directory / f"{name}.npz") as labels:
                truth = reference(labels["labels"][:, 1])
            events = read(root / "full" / f"{name}.reading.json")["events"]
            acoustic = [(e["start"], e["end"]) for e in events if e["kind"] == "filler"]
            rows[name] = counts(truth, spans, acoustic, metric)
        assert summarize(rows) == report[metric]
    return {"chunks": clips, "fillers": report["iou"]["total"]["reference"]}


def check_intonation(directory, root):
    sbc = directory / "sbc"
    test = selected(sbc, read(sbc / "manifest.json"), "test")
    for pos, neg in zip(test[::2], test[1::2], strict=True):
        assert pos["speaker"] is not None and pos["text"]
        assert all(pos[k] == neg[k] for k in ("recording", "speaker", "text"))
        assert pos["labels"] == [0, 0, 0, 0, 0, 1] and not any(neg["labels"])
    joint = load_conversation(root / "joint" / "42.pt")
    path = root / "intonation"
    controls = read(path / "controls.json")
    assert controls["pairs"] == key(test)
    language = read(path / "language.json")
    chat = read(path / "chat.json")
    assert controls["pairs"] == language["pairs"] == chat["pairs"]
    for size in MODELS:
        results = chat["results"][size]
        assert all(results["words"][t]["ties"] == len(test) // 2 for t in PROMPTS)
    for group in [language["results"], *chat["results"].values()]:
        for m in group.values():
            assert m["novel_accuracy"] == float(np.mean([m[t]["absolute"] for t in NOVEL]))
    summary = {}
    for kind in ("digits", "lookup", "multi"):
        scores = []
        novel = []
        multi = kind == "multi"
        for seed in (42, 17, 83):
            run = path / (kind if seed == 42 and not multi else f"{kind}-{seed}")
            report = read(run / "test.json")
            checkpoint = torch.load(run / "adapter.pt", map_location="cpu", weights_only=True)
            assert (
                report["signature"]
                == checkpoint["signature"]
                == {
                    "codec": joint.fingerprint,
                    "lm": list(MODELS["0.5B"]),
                    "representation": "digits" if multi else kind,
                    "seed": seed,
                    "train_prompt": [list(q) for q in TRAIN_FORMS.values()]
                    if multi
                    else list(PROMPTS["train"]),
                }
            )
            assert report["epoch"] == min(report["history"], key=lambda r: r["val"])["epoch"]
            assert report["pairs"] == key(test)
            for task in PROMPTS:
                measurements = report["prompts"][task]
                assert measurements["words"]["ties"] == len(test) // 2
                margins = torch.tensor(report["margins"][task])
                assert torch.isfinite(margins).all() and len(margins) == len(test)
                assert paired_scores(margins) == measurements["trained"]
            scores.append(report["prompts"]["train"]["trained"]["ranking"])
            novel_score = float(np.mean([report["prompts"][k]["trained"]["absolute"] for k in NOVEL]))
            assert report["novel_accuracy"] == novel_score
            novel.append(novel_score)
        summary[kind] = {"mean_ranking": float(np.mean(scores)), "novel_accuracy": float(np.mean(novel))}
    return {"pairs": len(test) // 2, "adapters": summary}


def check_lm(directory, root):
    model = load_conversation(root / "wavlm-42/scratch.pt")
    checks = {}
    for run, source in (
        ("lm-1.5B-interpret", directory),
        ("lm-0.5B-tag", directory),
        ("lm-icsi", directory / "icsi"),
    ):
        base = root / run
        reference = examples(source, model, "test", 83)
        rows = [json.loads(s) for s in (base / "test.jsonl").read_text().splitlines()]
        metrics = read(base / "test.json")
        state = torch.load(base / "prefix.pt", weights_only=True, map_location="cpu")
        assert state["fingerprint"] == model.fingerprint and state["model"] == metrics["model"]
        assert len(rows) == metrics["samples"] == len(reference)
        assert len(set(Counter(r["label"] for r in rows).values())) == 1
        for ref, row in zip(reference, rows, strict=True):
            assert all(row[k] == v for k, v in ref.items())
        for mode, m in metrics["results"].items():
            assert m["hits"] == sum(r["label"] == r["answers"][mode] for r in rows)
        checks[run] = len(rows)
    return checks


def check_joint(directory, root):
    sbc = partitions(read(directory / "sbc" / "manifest.json"))
    assert len(sbc["test"]["meetings"]) == 11
    assert {"SBC044", "SBC059"} <= set(sbc["test"]["meetings"])
    results = read(root / "sbc/stable/results.json")
    assert all(
        results["runs"][f"regularized-{seed}"]["usage"]["largest_share"] < 0.95 for seed in (42, 17, 83)
    )
    joint = root / "joint"
    model = load_conversation(joint / "42.pt")
    report = read(joint / "agent-cues.json")
    assert report["model_sha256"] == model.fingerprint
    assert JOINT_AGENT_PEAK == report["development"]["cut"]
    label = read(joint / "compatibility.json")
    assert label["new"] == model.fingerprint != label["original"]
    assert (
        torch.load(joint / "prefix.pt", weights_only=True, map_location="cpu")["fingerprint"]
        == model.fingerprint
    )
    data = read(joint / "sample.tokens.json")
    first = decode(data, model)
    assert first == read(joint / "sample.reading.json")
    assert agent_input(first) == read(joint / "sample.agent.json")
    assert annotated_text(first) == (joint / "sample.annotated.txt").read_text().removesuffix("\n")
    observed = read(joint / "span.json")["phrases"]
    without_words = decode(
        {**data, "transcript": None}, model, spans=[(p["start"], p["end"]) for p in observed]
    )
    assert observed == without_words["phrases"]
    return {
        "sample_ids": sum(len(s["ids"]) for s in data["segments"]),
        "phrases": len(first["phrases"]),
        "spans": len(observed),
    }


def verify(data, root):
    torch.set_num_threads(3)
    model, revision = MODELS["1.5B"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    counts = check_meetings(data, root, tokenizer)
    per_10min = {
        key: round(counts[key] * 600 / counts["seconds"])
        for key in ("words_only", "decimal", "agent_json", "inline")
    }
    return {
        "recordings": counts,
        "qwen_tokens_per_10min": per_10min,
        "clips": check_lm(data, root),
        "joint": check_joint(data, root),
        "specialist": check_verbatim(data, root),
        "intonation": check_intonation(data, root),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    args = parser.parse_args()
    results = verify(args.data, args.out)
    (args.out / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
