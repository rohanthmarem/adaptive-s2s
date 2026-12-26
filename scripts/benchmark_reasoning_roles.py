import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from urllib.request import urlopen
from xml.etree import ElementTree

from benchmark_reasoning import (
    EXPERIMENT,
    ROOT,
    benchmark,
    describe_us,
    digest,
    source_hashes,
)
from reasoning_challenge import ASR, verdict
from reasoning_external import corpora, external_score
from reasoning_semantic_benchmark import (
    arm_scores,
    development_panels,
    structure_panels,
)
from replay_reasoning import cached_scores, transcript

from inkling_duplex.reasoning import plan_reasoning as previous
from inkling_duplex.reasoning_learned import analyze, default_model, plan_reasoning
from inkling_duplex.reasoning_roles import Model

PROTOCOL = EXPERIMENT / "role_protocol.json"
HOLDOUT = EXPERIMENT / "role_holdout.json"
MODEL = EXPERIMENT / "role_model.json"
FREEZE = "96567169af112b28f37c4e5fdd01247d2adbe5f1"


def roles_only(text):
    return analyze(text, guard=False, calibrated=False).plan()


def guarded(text):
    return analyze(text, calibrated=False).plan()


def planners():
    return {
        "combined": previous,
        "roles_only": roles_only,
        "guarded_uncalibrated": guarded,
        "learned_opt_in": plan_reasoning,
    }


def asdiv():
    d = json.loads(PROTOCOL.read_text())["after_model_freeze"]["asdiv"]
    url = f"https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/{d['revision']}/dataset/ASDiv.xml"
    with urlopen(url, timeout=10) as response:
        raw = response.read(3_000_000)
    if sha256(raw).hexdigest() != d["sha256"]:
        raise ValueError("ASDiv revision changed")
    records = []
    for problem in ElementTree.fromstring(raw).findall(".//Problem"):
        prompt = " ".join((problem.findtext(key) or "").strip() for key in ("Body", "Question"))
        answer = (problem.findtext("Answer") or "").strip()
        leading = re.match(r"^(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?=\s|\(|$)", answer)
        records.append((prompt, [leading[1].replace(",", "")] if leading else []))
    if len(records) != d["rows"]:
        raise ValueError("ASDiv row count changed")
    yield "asdiv", records, len(raw)


def external():
    prior = json.loads((EXPERIMENT / "external_v3.json").read_text())["splits"]
    splits = {}
    for source in (asdiv, corpora):
        for name, records, received in source():
            signature = sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
            if name in prior and signature != prior[name]["sha256"]:
                raise ValueError(f"Split changed: {name}")
            result = {k: external_score(records, p) for k, p in planners().items()}
            if name in prior and result["combined"] != prior[name]["arms"]["combined"]:
                raise ValueError(f"Previous arm changed: {name}")
            splits[name] = {
                "rows": len(records),
                "bytes_read": received,
                "sha256": signature,
                "numeric_labels": sum(bool(a) for _, a in records),
                "arms": result,
            }
            print(name, {k: (d["correct"], d["answered"]) for k, d in result.items()}, flush=True)
    return splits


def structural():
    data = json.loads(HOLDOUT.read_text())
    if data["freeze"] != FREEZE:
        raise ValueError("Unknown freeze")
    panels = {}
    seen = set()
    for split in ("new_surfaces", "new_programs"):
        rows = []
        for key, kind, label, a, b, template, expected_a, expected_b in data[split]:
            if key in seen or label not in {"yes", "no"} or a == b or template.count("{}") != 1:
                raise ValueError("Invalid role pair")
            seen.add(key)
            rows.append((kind, template.format(a), label, expected_a))
            rows.append((kind, template.format(b), "no" if label == "yes" else "yes", expected_b))
        panels[split] = rows
    panels["controls"] = [
        (kind, t, "abstain", None) for kind, items in data["controls"].items() for t in items
    ]
    return panels


def support(reply):
    match = re.fullmatch(
        r"(?:Yes|No), (?:that's|the gap is|the subtotal is) (\d+(?:\.\d+)?)(?: ([a-z]+))?\.", reply
    )
    if not match:
        return None
    value = Fraction(match[1])
    unit = match[2] or ""
    factors = {
        "cent": Fraction(1, 100),
        "hour": 60,
        "second": Fraction(1, 60),
        "kilogram": 1000,
        "milliliter": Fraction(1, 1000),
        "centimeter": Fraction(1, 100),
    }
    return value * factors.get(unit.removesuffix("s"), 1)


def panel(rows, rounds):
    query = [r[:3] for r in rows]
    results = {}
    for name, p in planners().items():
        d = arm_scores(query, p)
        if len(rows[0]) == 4:
            correct = 0
            unscored = []
            for i, (_, t, answer, number) in enumerate(rows):
                if number is None or not (r := p(t)) or r.action != "answer":
                    continue
                if support(r.direct_reply) != Fraction(str(number)):
                    unscored.append(i)
                elif verdict(r.direct_reply) == answer:
                    correct += 1
            d["verdict_and_scalar"] = correct
            d["support_mismatch_or_unparsed"] = unscored
        if name in {"combined", "learned_opt_in"}:
            d["timing"] = benchmark([(t, {}) for _, t, _ in query], rounds, p)
        results[name] = d
    return {"rows": len(rows), "arms": results, "rejections": Counter(analyze(t).reason for _, t, _ in query)}


def recognition():
    groups = json.loads(ASR.read_text())
    report = {}
    for name, p in (("combined", previous), ("learned_opt_in", plan_reasoning)):
        totals = {mode: Counter() for mode in ("clean", "top_one", "with_alternate")}
        for group in groups.values():
            for gold, clean, heard, transcribed, alternative in group:
                arms = [
                    (clean, {}, gold),
                    (heard, {}, transcribed),
                    (heard, {"alternatives": [alternative]}, transcribed),
                ]
                for counts, (text, kwargs, key) in zip(totals.values(), arms, strict=True):
                    answer = p(text, **kwargs)
                    counts["n"] += 1
                    counts[answer.action if answer else "abstain"] += 1
                    if answer and answer.action == "answer":
                        actual = verdict(answer.direct_reply)
                        counts["correct_for_transcript"] += actual == key
                        counts["wrong_for_speaker"] += actual != gold
        report[name] = totals
    return report


def cached():
    directory = ROOT / "out/decode/q2-real"
    checks = json.loads((directory / "scheduling.json").read_text())
    controls = json.loads((directory / "controls.json").read_text())
    rows = {}
    for key, (prompt, _) in checks.items():
        plan = plan_reasoning(transcript(prompt))
        rows[key] = plan.direct_reply if plan else ""
    scheduling = cached_scores(checks, rows)
    scheduling.pop("rows")
    asr = []
    files = sorted((ROOT / "out/policy/checks/whisper").glob("SBC*.json"))
    for path in files:
        batch = json.loads(path.read_text())
        if batch["source"]["decoder"] != "whisper_cpu_fp32":
            raise ValueError("Changed recognition method")
        asr.extend(t for t in batch["words"] if t.strip())
    if len(rows) != 24 or len(controls) != 110 or not asr:
        raise ValueError("Missing cached controls")
    return {
        "scheduling": scheduling,
        "phase4": {
            "rows": len(controls),
            "triggers": sum(bool(plan_reasoning(c["user_text"])) for c in controls),
        },
        "recognition": {
            "nonempty": len(asr),
            "triggers": sum(bool(plan_reasoning(t)) for t in asr),
            "hashes": {p.name: digest(p) for p in files},
        },
    }


def local(rounds):
    third = EXPERIMENT.parent / "encoder_v6/blind/third.json"
    if digest(third) != "9b824891c205ced14fc9cc3a2a2afdc30d1a68338c2ec04716b7d214f8bd6bc6":
        raise ValueError("Third panel changed")
    panels = development_panels() | structure_panels() | {"released_3": json.loads(third.read_text())}
    init = []
    for _ in range(15):
        start = perf_counter_ns()
        Model.load(MODEL)
        init.append(perf_counter_ns() - start)
    report = {
        "model_load": describe_us(init),
        "holdout_sha256": digest(HOLDOUT),
        "third_sha256": digest(third),
        "asr_sha256": digest(ASR),
        "simulated_asr": recognition(),
        "cached": cached(),
    }
    for split, cases in (("holdout", structural()), ("development", panels)):
        report[split] = {}
        for name, rows in cases.items():
            result = panel(rows, rounds)
            report[split][name] = result
            print(
                name,
                {
                    k: (d.get("correct"), d.get("direct"), d.get("pairs_correct"), d["triggered_controls"])
                    for k, d in result["arms"].items()
                },
                flush=True,
            )
    return report


def metadata():
    if (
        not default_model()
        or digest(MODEL) != json.loads((EXPERIMENT / "role_fit.json").read_text())["model_sha256"]
    ):
        raise ValueError("Model missing or changed")
    return {"source": source_hashes(), "model": digest(MODEL), "protocol": digest(PROTOCOL), "freeze": FREEZE}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = metadata()
    if args.fetch:
        result["splits"] = external()
    else:
        result.update(local(args.rounds))
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
