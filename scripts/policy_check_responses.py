from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from eval_policy import write_json
from policy_check_data import digest
from policy_check_hidden import cpu
from policy_icsi import ID
from threadpoolctl import threadpool_limits
from v6_conversations import BASE

PROTOCOL = Path("experiments/policy/policy_check_response_protocol.json")
HOLDOUT = Path("experiments/policy/check_hidden_scene_function.json")
RESULTS = Path("experiments/policy/policy_check_responses.json")


@dataclass(frozen=True)
class Act:
    speaker: str
    kind: int
    start: float
    end: float


def pointers(el):
    return re.findall(r"id\(([^)]+)\)", el.get("href", ""))


def timed_acts(words, acts, speaker):
    positions = {w.get(ID): i for i, w in enumerate(words)}
    for act in acts:
        labels = [p.get("href", "") for p in act if p.get("role") == "da-aspect"]
        label = re.fullmatch(r"da-types.xml#id\(ami_da_(\d+)\)", labels[0]) if len(labels) == 1 else None
        if not label or int(label[1]) in (2, 3):
            continue
        tokens = []
        for node in act:
            if node.tag.endswith("child") and (refs := pointers(node)):
                subset = words[positions[refs[0]] : positions[refs[-1]] + 1]
                tokens.extend(w for w in subset if w.tag == "w" and w.get("punc") != "true")
        if tokens:
            start = float(tokens[0].get("starttime", "nan"))
            end = float(tokens[-1].get("endtime", "nan"))
            if 0 <= start <= end < float("inf"):
                yield act.attrib[ID], Act(speaker, int(label[1]), start, end)


def first_responses(acts, links):
    candidates = defaultdict(list)
    for link in links:
        src = [k for p in link if p.get("role") == "source" for k in pointers(p)]
        dest = [k for p in link if p.get("role") == "target" for k in pointers(p)]
        if len(src) != 1 or len(dest) != 1 or src[0] not in acts or dest[0] not in acts:
            continue
        first, reply = acts[src[0]], acts[dest[0]]
        if first.speaker != reply.speaker and 0 <= reply.start - first.end <= 5.0:
            candidates[src[0]].append((reply.start, dest[0]))
    return {key: min(options)[1] for key, options in candidates.items()}


def annotations(archive, meeting):
    name = meeting["meeting"]
    acts = {}
    for channel, speaker in meeting["speakers"].items():
        words = ElementTree.fromstring(archive.read(f"words/{name}.{channel}.words.xml"))
        dialogue = ElementTree.fromstring(archive.read(f"dialogueActs/{name}.{channel}.dialog-act.xml"))
        acts.update(timed_acts(words, dialogue, speaker))
    links = ElementTree.fromstring(archive.read(f"dialogueActs/{name}.adjacency-pairs.xml"))
    return {k: (acts[k], v, acts[v]) for k, v in first_responses(acts, links).items()}


def panel(rows, labels, scores, threshold):
    from benchmark_policy_check import Evaluation, paired_ap, shuffle_report
    from benchmark_policy_check_hidden import count_actions
    from benchmark_policy_planner import decisions, ranking

    if len(np.unique(labels)) < 2:
        return {"n": len(rows), "inform": int(labels.sum())}
    z = scores["plain67_combined"]
    old = scores["contour"]
    ev = Evaluation(rows, labels, scores["text"], z - scores["text"], threshold, threshold)
    return {
        "n": len(rows),
        "inform": int(labels.sum()),
        "metrics": {
            key: ranking(labels, value) | decisions(labels, value >= threshold)
            for key, value in scores.items()
        },
        "hidden_vs_contour": paired_ap(rows, labels, old, z)
        | count_actions(labels, old >= threshold, z >= threshold),
        "shuffled_speaker_word_count": shuffle_report(ev),
    }


def benchmark():
    from benchmark_policy_check_hidden import FREEZE, inputs, predictions
    from benchmark_policy_planner import ranking
    from policy_check_ami import entries
    from prepare_conversation import ANNOTATIONS, DIGEST

    protocol = json.loads(PROTOCOL.read_text())
    rows, source, sha = inputs("scene_function")
    if (
        sha != protocol["source_sha256"]
        or digest(FREEZE) != protocol["frozen_train_sha256"]
        or digest(HOLDOUT) != protocol["source_benchmark_sha256"]
        or digest(BASE / ANNOTATIONS) != DIGEST
    ):
        raise ValueError("Inputs differ from the frozen listener-response check")
    all_scores, threshold, _ = predictions(
        "ami", rows, source, np.ones(len(rows), bool), json.loads(FREEZE.read_text())
    )
    scores = {k: all_scores[k] for k in protocol["models"]}
    direct = np.array([r["target"] for r in rows])
    original = json.loads(HOLDOUT.read_text())["domains"]["ami"]["all"]["metrics"]
    if any(ranking(direct, scores[k])["ap"] != original[k]["ap"] for k in scores):
        raise ValueError("Changed planner predictions on the original questions")
    linked = {}
    with ZipFile(BASE / ANNOTATIONS) as archive:
        for meeting in entries("scene_function"):
            linked.update(annotations(archive, meeting))
    indices = np.array([i for i, r in enumerate(rows) if r["key"] in linked])
    sources = [rows[i] for i in indices]
    replies = [linked[r["key"]] for r in sources]
    for r, (act, _, _) in zip(sources, replies, strict=True):
        if act.kind != 4 + r["target"] or r["speaker"] != r["meeting"] + "/" + act.speaker:
            raise ValueError("Incorrect dialogue act mapping")
    y = np.asarray([int(reply.kind == 4) for _, _, reply in replies])

    def group(mask):
        return panel(
            [r for i, r in enumerate(sources) if mask[i]],
            y[mask],
            {k: z[indices[mask]] for k, z in scores.items()},
            threshold,
        )

    return {
        "protocol_sha256": digest(PROTOCOL),
        "source_acts": len(rows),
        "source_meetings": len({r["meeting"] for r in rows}),
        "linked_meetings": len({r["meeting"] for r in sources}),
        "unique_response_acts": len({k for _, k, _ in replies}),
        "response_types": dict(Counter(act.kind for _, _, act in replies)),
        "all_linked": group(np.ones(len(y), bool)),
        "source_inform": group(direct[indices] == 0),
        "source_elicit_inform": group(direct[indices] == 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        results = benchmark()
        write_json(args.out, results)
        for name in ("all_linked", "source_inform", "source_elicit_inform"):
            view = results[name]
            print(name, view["n"], view["inform"], view.get("hidden_vs_contour"))
