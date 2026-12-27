from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from scripts.synthesis_fast.bundle import ROOT, digest
from scripts.synthesis_fast.study import RESULTS as FAST
from scripts.synthesis_fast.study import SPLITS, checksum
from scripts.synthesis_fourier import study as frozen
from scripts.synthesis_margin import cases, metrics, plan
from scripts.synthesis_margin.score import block_name

HERE = Path(__file__).resolve().parent
PROTOCOL = frozen.RESULTS / "held_protocol.json"
PIN = "d8fd76538e12e203b6d72f466f12af01cecbc08eb99195622eb2dc4ce01693df"
RULES = json.loads(PROTOCOL.read_text())
HELD = cases.GROUPS["reserved"]
ARMS = tuple(RULES["design"]["arms"])
THRESHOLDS = RULES["design"]["thresholds"]
RECOVERY = "Fresh paper is on the shelf."


def verify_sources():
    parents = RULES["parents"]
    primary = frozen.RESULTS / "primary.json"
    pinned = {
        PROTOCOL: PIN, primary: parents["fourier_development_sha256"],
        frozen.PROTOCOL: parents["fourier_protocol_sha256"],
        plan.RESULTS / "protocol.json": parents["margin_protocol_sha256"],
        plan.RESULTS / "development.json": parents["margin_development_sha256"],
        FAST / "reserved.json": plan.FROZEN_FAST,
    }
    if any(digest(path) != expected for path, expected in pinned.items()):
        raise ValueError("The registered holdout or its parent records changed")
    old = json.loads(primary.read_text())
    source = frozen.verify_sources()
    if (not old["development_gates_passed"] or old["held_access"] or not old["kernel"]["eligible"]
            or old["source_commit"] != parents["fourier_implementation"] or old["source_sha256"] != source
            or old["kernel"]["profile_minimum"] != THRESHOLDS or old["guard"]["settings"] != frozen.LIMITS
            or any(version(name) != expected for name, expected in old["versions"].items())):
        raise ValueError("The development evidence or runtime is no longer applicable")
    prior = json.loads((plan.RESULTS / "protocol.json").read_text())
    settings = RULES["paired_uncertainty"]
    if (ARMS != frozen.ARMS or list(cases.DELAYS_MS) != RULES["cancellation"]["delays_ms"]
            or prior["design"]["recovery_sha256"] != checksum(RECOVERY)
            or prior["design"]["interruption_input_sha256"] != checksum(cases.INTERRUPT)
            or (plan.SEED, plan.DRAWS) != (settings["seed"], settings["draws"])
            or (plan.WAVE_LIMITS, plan.ASR_LIMITS, plan.SPEED_LIMITS) != tuple(
                prior["decision"][name] for name in ("waveform", "word_error", "timings"))):
        raise ValueError("Design, input or exclusion rules differ from the registered protocol")
    paths = [*pinned, *HERE.glob("*.py"), ROOT / "tests/test_synthesis_fourier_holdout.py"]
    return source | {str(path.relative_to(ROOT)): digest(path) for path in paths}, old


def verify_artifacts(base, compiled, variant, old):
    pins = RULES["parents"]
    if (base["artifacts"] != old["original"]["artifacts"] or base["source_sha256"] != old["original"]["source_sha256"]
            or base["artifacts"]["margin/vocoder.onnx"] != pins["reference_graph_sha256"]
            or compiled != old["compiled"] or variant["graph"] != pins["candidate_graph_sha256"]
            or variant["library"] != pins["candidate_dylib_sha256"] or variant["thresholds"] != THRESHOLDS
            or any(variant[key] != old["variants"]["candidate"][key] for key in ("graph", "library", "layers"))):
        raise ValueError("Refusing to compare a different implementation")


def schedule():
    for block in cases.schedule("reserved", "crop"):
        pair, reverse = divmod(block.repeat, 2)
        arms = ["candidate" if arm == "crop" else arm for arm in block.arms]
        position = (block.group + pair) % len(ARMS)
        arms.insert(len(arms) - position if reverse else position, "whole")
        yield replace(block, arms=tuple(arms))


def identifiers(groups):
    replies, phrases, performances = set(), set(), set()
    for trio in groups:
        for turn in trio:
            sequence = tuple(tuple(metrics.words(phrase)) for phrase in turn.phrases)
            phrases.update(sequence)
            replies.add(tuple(token for phrase in sequence for token in phrase))
            performances.add((turn.voice, turn.speed, sequence))
    return dict(whole_reply=replies, phrase=phrases, voice_speed_and_ordered_phrases=performances)


def intersections(groups, comparisons):
    panel = identifiers(groups)
    result = {}
    for name, reference in comparisons.items():
        other = identifiers(reference)
        result[name] = {
            unit: dict(held_unique=len(values), reference_unique=len(other[unit]), shared=len(values & other[unit]),
                       intersection_sha256=checksum(sorted(values & other[unit])))
            for unit, values in panel.items()
        }
    return result


def material():
    from adaptive_s2s.tts import SENTENCE_GAP

    turns = [turn for trio in HELD for turn in trio]
    blocks = list(schedule())
    spec = RULES["cohort"]
    counts = dict(
        trios=len(HELD), replies=len(turns), phrases=sum(len(t.phrases) for t in turns),
        repeats=cases.ROUNDS["reserved"], cold_per_arm=len(blocks), steady_per_arm=sum(len(b.positions) for b in blocks),
        input_sha256=checksum([[asdict(t) for t in trio] for trio in HELD]),
        original_schedule_sha256=checksum([asdict(b) for b in cases.schedule("reserved", "crop")]),
        strata=list(cases.STRATA),
    )
    if any(spec[key] != value for key, value in counts.items()):
        raise ValueError("The original reserved population or schedule changed")
    order = {name: Counter(b.arms.index(name) for b in blocks) for name in ARMS}
    if any(c != Counter(dict.fromkeys(range(4), len(blocks) // 4)) for c in order.values()):
        raise ValueError("The crossover is not balanced across launch positions")
    denominators = [metrics.word_score(t, "") for t in turns]
    overlap = intersections(HELD, dict(fast_reserved=SPLITS["reserved"], fast_development=SPLITS["development"],
                                       margin_development=cases.DEV))
    return counts | dict(
        schedule_sha256=checksum([asdict(b) for b in blocks]),
        positions_by_arm={a: [c[i] for i in range(4)] for a, c in order.items()},
        model_calls=sum(len(SENTENCE_GAP.split(p.strip())) for t in turns for p in t.phrases),
        words=sum(x["words"] for x in denominators), edge_words=sum(x["edge_words"] for x in denominators),
        overlap=overlap, previous_fused_reserve_sha256=plan.FROZEN_FAST,
    )


def jobs():
    for block in schedule():
        for arm in block.arms:
            yield block_name(block.repeat, block.group, arm), dict(
                kind="block", arm=arm, group=block.group, repeat=block.repeat,
                positions=list(block.positions), cold=block.cold,
            )
    for arm in ARMS:
        yield "cancel-" + arm, dict(kind="cancel", arm=arm)


def seal(folder, identity, check=None):
    records, recordings = {}, {}
    for name, job in jobs():
        if check:
            check()
        path = folder / name
        if json.loads((path / "job.json").read_text()) != job | dict(identity=identity):
            raise ValueError("Mismatched or unregistered trial")
        records[name] = [digest(path / file) for file in ("job.json", "record.json")]
        if job["kind"] == "block" and job["repeat"] == 0:
            for index in job["positions"]:
                file = path / f"turn{index}.npz"
                recordings[str(file.relative_to(folder))] = digest(file)
    return dict(jobs=len(records), archives=len(recordings), jobs_sha256=checksum(records),
                archives_sha256=checksum(recordings), identity=identity)
