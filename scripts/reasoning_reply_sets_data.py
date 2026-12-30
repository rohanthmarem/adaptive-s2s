import json
import math
import re
from pathlib import Path
from time import perf_counter

from scripts import reasoning_gain_store as store
from scripts.reasoning_gain_store import check, committed, digest, sha
from scripts.reasoning_reply_sets_blind import HYPOTHESES


STOPS = (248046, 248044)
CAP = 40
CODES = ("neutral", "happy", "sad", "angry")
CONDITIONS = (0, 1, 2, 3, None)
TRAIN = store.ROOT / "journal" / "train"
TRAIN_LINE = re.compile(rb'"split"\s*:\s*"train"')
TRAIN_PAIR = re.compile(rb'"pair_id"\s*:\s*"train_cremad_1\d{3}_[A-Z]{3}_neutral_vs_(?:happy|sad|angry|fearful)"')
MANIFEST = Path("out/phase6/cremad_disjoint.jsonl")


def preflight():
    files = [MANIFEST, *(TRAIN / f"{i:06}.json" for i in range(3))]
    present = sum(path.is_file() and path.stat().st_size > 0 for path in files)
    return {
        "study": "P105", "stage": "preflight", "stat_only": True, "available": present,
        "expected": len(files), "complete": present == len(files),
        "deferred": ["train_integrity", "tokenizer", "local_model", "host_guard"],
    }


def _train(plan):
    prior = {}
    snapshots = {}
    manifest = sha(committed(store.receipt("sources")))
    for stage, engine in (("train", "cpu"), ("pilot", "mlx")):
        raw = committed(store.receipt(stage))
        proof = json.loads(raw)
        expected = digest({
            "manifest": manifest, "runtime": proof["runtime"], "stage": stage, "previous": prior, "engine": engine,
        })
        check(
            proof["study"] == "P86" and proof["passed"] is True and proof["failure"] is None
            and proof["manifest"] == manifest and proof["engine"] == engine and proof["stage"] == stage
            and proof["scope"] == expected and proof["previous"] == prior and proof["journal"]["state"] == "complete",
            "Original train lineage",
        )
        snapshots[stage] = proof
        prior[stage] = sha(raw)
    train = snapshots["train"]
    check(
        snapshots["pilot"]["native"] == plan["generator"]["native"]
        and train["runtime"] == snapshots["pilot"]["runtime"]
        and train["journal"]["head"] == plan["inventory"]["train_journal"], "Original model or train seal",
    )
    job = store.Journal(TRAIN, train["scope"], 1)
    check(job.summary() == train["journal"] and not job.pending and job.state == "complete", "Changed train record")
    return job.read(0)["value"]


def train_lines(stream):
    return (line for line in stream if TRAIN_LINE.search(line) and TRAIN_PAIR.search(line))


def _panel():
    from scripts import v6_reply_corpus as corpus

    check(corpus.SOURCE == MANIFEST and MANIFEST.resolve() == MANIFEST.absolute(), "Manifest path")
    proof = corpus.read("inputs")
    with MANIFEST.open("rb") as stream:
        rows = corpus.public_rows(train_lines(stream))
    check(all(row["split"] == "train" for row in rows), "Train projection")
    panel = corpus.form_panel(rows)
    check(
        corpus.describe(panel) == corpus.PLAN["cohort"]["train"]
        and corpus.fingerprint(panel) == proof["inputs"]["train"]["order"] and tuple(proof["stops"]) == STOPS,
        "Train projection order",
    )
    return panel, proof["inputs"]["train"]


def _validate_train(train, panel, source):
    import numpy as np

    from inkling_duplex.tone_router import AFFECT_LABELS, TONE_LABELS, route_tone
    from scripts.reasoning_gain_data import verify_vectors

    clips = panel["clips"]
    check(
        len(clips) == 647 and len(panel["pairs"]) == 405 and len(panel["expressive_pairs"]) == 226
        and np.array_equal(train["pairs"], panel["pairs"])
        and set(train["identities"]) == {"speaker", "script_id", "script_text", "audio_path", "target_reply"}
        and all(sorted({digest(r[k]) for r in clips}) == v for k, v in train["identities"].items()),
        "Train identity or pairing",
    )
    check(
        len(set(train["pcm"])) == len(clips) and digest(train["pcm"]) == source["pcm_order"]
        and train["ticks"].shape == (647,) and train["ticks"].dtype == np.int64
        and np.all(train["ticks"] > 0) and train["ticks"].sum() == source["total_ticks"] == 19798
        and len(train["x"]) == 647 and verify_vectors(train["x"]) == train["vectors"],
        "Train ticks, PCM or vectors",
    )
    cells = train["cells"]
    check(
        len(cells) == 34 and len({tuple(r["target"]) for r in cells}) == 34
        and len({tuple(r["prompt"]) for r in cells}) == 7
        and train["cell"].shape == (647,) and train["cell"].dtype == np.int64
        and set(map(int, train["cell"])) == set(range(34)), "Original prompt and reply coverage",
    )
    scores = train["y"]
    check(
        scores.shape == (647, 8) and scores.dtype == np.float32 and np.isfinite(scores).all()
        and tuple(TONE_LABELS) == CODES
        and tuple(AFFECT_LABELS) == ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised"),
        "Router feature layout",
    )
    routes = route_tone(scores).codes.tolist()
    expected = [AFFECT_LABELS[int(i)] for i in scores.argmax(axis=1)]
    check(routes == [CODES.index(v) if v in CODES else 0 for v in expected], "Hard routing drift")
    return routes


def prepare(plan, guard):
    import torch

    from scripts import v6_reply_data as data

    torch.set_num_threads(1)
    guard()
    train = _train(plan)
    panel, source = _panel()
    routes = _validate_train(train, panel, source)
    guard()
    render, encode, stops = data.tokenizer()
    check(tuple(stops) == STOPS, "Token definitions")
    actors = sorted({row["speaker"] for row in panel["clips"]})
    prompts = sorted({tuple(row["prompt"]) for row in train["cells"]}, key=digest)
    check(len(actors) == 59, "Speaker coverage")
    for a, b in (*panel["pairs"], *panel["expressive_pairs"]):
        left, right = panel["clips"][a], panel["clips"][b]
        check(
            left["speaker"] == right["speaker"] and left["script_id"] == right["script_id"]
            and left["delivery"] != right["delivery"], "Matched contrast required",
        )
    scenes = [{"prompt": list(ids), "references": {}} for ids in prompts]
    clips = []
    rendered = {}
    for index, row in enumerate(panel["clips"]):
        guard()
        cell = train["cells"][int(train["cell"][index])]
        label = row["delivery"]
        i = prompts.index(tuple(cell["prompt"]))
        scene = scenes[i]
        messages = [
            {"role": "system", "content": row["system_prompt"]},
            *({"role": item["role"], "content": item["text"]} for item in row["history"]),
            {"role": "user", "content": row["script_text"]},
        ]
        key = digest(messages)
        if key not in rendered:
            rendered[key] = list(render(
                system_prompt=row["system_prompt"], history=row["history"], user_text=row["script_text"],
                num_audio_tokens=0,
            ))
        check(
            rendered[key] == scene["prompt"] and scene.setdefault("messages", messages) == messages
            and label in HYPOTHESES and list(encode(row["target_reply"])) + [STOPS[0]] == cell["target"]
            and scene["references"].setdefault(label, row["target_reply"]) == row["target_reply"],
            "Changed conversation, response or label",
        )
        clips.append({"actor": actors.index(row["speaker"]), "scene": i, "label": label, "code": routes[index]})
    check(len(rendered) == 7 and sum(len(r["references"]) for r in scenes) == 34, "Distinct scenes")
    return {
        "scenes": scenes, "clips": clips, "primary": panel["pairs"], "secondary": panel["expressive_pairs"],
    }


def decode(model, prompt, code, guard):
    from scripts.reasoning_gain_score import valid_answer

    check(code is None or (type(code) is int and 0 <= code < 4), "P40 condition")
    guard()
    ids = []
    start = perf_counter()
    with model.model.stream(prompt, code, STOPS, CAP) as stream:
        for event in stream:
            check(
                event.index == len(ids) < CAP and event.is_stop == (event.token_id in STOPS),
                "Stream accounting",
            )
            ids.append(event.token_id)
            if len(ids) == 1:
                first = perf_counter() - start
            guard()
    elapsed = perf_counter() - start
    check(
        ids and event.finish_reason in ("stop", "length")
        and math.isfinite(elapsed) and 0 < first <= elapsed, "Missing generation or timing",
    )

    def text(tokens):
        return model.vocab.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    output = {"condition": code, "ids": ids, "reason": event.finish_reason}
    parsed = valid_answer(output, CAP, text)
    visible = text(parsed["tokens"]) if parsed["tokens"] else ""
    check(isinstance(visible, str) and (parsed["malformed"] or visible.strip() == parsed["text"]), "Changed decoding")
    return output | {
        "text": visible, "valid": parsed["valid"], "capped": parsed["capped"],
        "malformed": parsed["malformed"], "first_s": first, "elapsed_s": elapsed,
    }


def generate(prompts, start, end, identity, guard):
    from scripts.reasoning_gain_apple import apple

    check(
        len(prompts) == len(set(map(tuple, prompts))) == 7 and 0 <= start < end <= 7
        and all(0 < len(row) <= 224 for row in prompts), "Generation inputs",
    )
    completed = []
    with apple(guard) as model:
        check(model.identity == identity, "P40 native fingerprint")
        for i in range(start, end):
            if guard.left() < 20:
                break
            replies = [decode(model, prompts[i], code, guard) for code in CONDITIONS]
            completed.append({
                "scene": i, "prompt_hash": digest(prompts[i]), "native": model.identity, "replies": replies,
                "mlx_peak_bytes": int(model.mx.get_peak_memory()),
            })
    return completed


def verify_group(group, scene, prompt):
    rows = group["replies"]
    check(
        group["scene"] == scene and group["prompt_hash"] == digest(prompt)
        and len(rows) == len(CONDITIONS)
        and all(
            type(row["condition"]) is type(code) and row["condition"] == code
            and type(row["text"]) is str and type(row["valid"]) is bool
            for row, code in zip(rows, CONDITIONS, strict=True)
        ),
        "Changed prompt or response order",
    )
