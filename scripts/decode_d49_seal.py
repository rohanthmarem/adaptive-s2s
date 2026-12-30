from __future__ import annotations

import subprocess
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from scripts.decode_d45_results import match, parse, preview, read
from scripts.reasoning_audio_repair.common import ROOT, encoded, pin, require, sha


PLAN = Path("experiments/decode/d49/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "5b5aa9cf754725a3f8ecb5c7a6a613fff06cb676699890adf4d66dad643781a3"
NATIVE = PLAN.with_name("native.json")
PRIOR = Path("experiments/decode/d48/result.json")
PRIOR_SHA = "5c70d5fec2de222e2795d4291894d1d59c3598bb18aef49e7017f673314e143e"
GUARD = Path("out/encoder_v6/voice_lane30.py")
GUARD_SHA = "1b95962f963c899d7579ca59613daeb122a6895df35f2eecaa433ff75c234f16"
BUILD = ROOT / "out/decode/d49-native"
OUTPUT = ROOT / "out/decode/d49"
CONTROL = ROOT / "out/synthesis/accelerate"
SOURCE = Path("scripts/decode_d49_tiles.cpp")
LIBRARY = "synthesis.dylib"
CONTROL_SHA = "371e08dba595c57683e79f95844c0c514fd429e7416dc18bf0664ee59970ce3f"
ORDER = ("control", "control", "tiles", "tiles", "control", "tiles", "control", "control", "tiles")
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))


def committed(path):
    raw = read(path)
    require(raw == subprocess.check_output(["git", "show", "HEAD:" + str(path)], stdin=subprocess.DEVNULL),
            "uncommitted_d49")
    return raw


def design():
    raw = committed(PLAN)
    seal = parse(raw)
    match(seal, study="D49", protocol_sha256=PROTOCOL_SHA, d48_sha256=PRIOR_SHA, playback=False, max_combined_mib=6144)
    for name, digest in seal["sources"].items():
        require(sha(read(Path(name))) == digest, "d49_source")
    spec, history = read(PROTOCOL), read(PRIOR)
    require(sha(spec) == PROTOCOL_SHA and sha(history) == PRIOR_SHA and sha(read(GUARD)) == GUARD_SHA,
            "d49_registration")
    policy, prior = parse(spec), parse(history)
    match(policy["analysis"], order=list(ORDER), pairs_control_tiles=list(map(list, PAIRS)))
    expected = policy["control"]
    match(prior, study="D48", matched=True, public_inputs=1, turns=9, input_pcm_sha256=expected["input_pcm_sha256"],
          signature_sha256=expected["signature_sha256"], pcm_sha256=expected["output_pcm_sha256"],
          sample_rate=expected["output_rate"], samples=expected["samples"], generated_count=expected["generated_count"])
    match(prior["summary"]["warm_median_ns"]["worker"], **policy["prior"]["worker_median_ns"])
    for row in [prior["summary"]["first"], *prior["summary"]["warm"]]:
        match(row, offer_after=expected["offer_after"], words_sha256=expected["words_sha256"])
    segments = prior["evidence"][0]["audio"]["segments"]
    require([s["frames"] for s in segments] == expected["sentences"] and len(prior["evidence"]) == 9
            and all(item["audio"]["segments"] == segments for item in prior["evidence"]), "prior_pcm")
    return SimpleNamespace(plan=sha(raw), policy=policy, segments=segments, previous=prior["plan_sha256"])


def binary(path):
    return sha(read(path, cap=8 * 1024**2))


def operations(records, pairs=48):
    require(type(records) is list and len(records) == 2 * pairs, "operator_count")
    counts = dict(conv=0, snake=0, helpers=0, tiles=0, rows=0, helper_tiles=0, helper_rows=0,
                  cells=0, helper_cells=0, peak_scratch_bytes=0)
    ns = dict(operator_wall=0, helper_span=0, helper_cpu=0, caller_span=0, lane_overlap=0, outside_lanes=0)
    balance = Counter()
    dimensions = []
    for record in records:
        require(type(record) is list and len(record) == 12 and all(preview.integer(n) for n in record),
                "operator_record")
        channels, frames, taps, dilation, pieces, share, cells, cpu, span, wall, caller, both = record
        require(channels in (128, 256) and 1 <= frames <= 1_000_000 and 0 <= share < pieces
                and caller > 0 and both <= min(caller, span) and caller + span - both <= wall
                and cpu <= span + 1_000_000, "operator_extent")
        if pieces == 1:
            require(share == cells == cpu == span == 0, "unexpected_helper")
        else:
            require(share > 0 and span > 0 and 0 < cells < channels * frames, "missing_helper")
            counts["helpers"] += 1
        if taps:
            require(taps in (3, 7, 11) and dilation in (1, 3, 5) and pieces == (frames + 383) // 384,
                    "conv_shape")
            short = pieces * 384 - frames
            require(cells in (share * 384 * channels, (share * 384 - short) * channels)
                    and (pieces != 2 or cells == (frames - 384) * channels), "tile_accounting")
            counts["conv"] += 1
            counts["tiles"] += pieces
            counts["helper_tiles"] += share
            scratch = channels * taps * min(frames, 384) * min(2, pieces) * 4
            counts["peak_scratch_bytes"] = max(counts["peak_scratch_bytes"], scratch)
            balance[channels, frames] += 1
        else:
            require(dilation == 0 and pieces == channels and cells == share * frames, "snake_rows")
            counts["snake"] += 1
            counts["rows"] += pieces
            counts["helper_rows"] += share
            balance[channels, frames] -= 1
        dimensions.append(record[:4])
        counts["cells"] += channels * frames
        counts["helper_cells"] += cells
        ns["operator_wall"] += wall
        ns["helper_span"] += span
        ns["helper_cpu"] += cpu
        ns["caller_span"] += caller
        ns["lane_overlap"] += both
        ns["outside_lanes"] += wall - (caller + span - both)
    require(counts["conv"] == counts["snake"] == pairs and not any(balance.values())
            and counts["peak_scratch_bytes"] <= 8_650_752, "unpaired_ops")
    return {"counts": counts, "ns": ns, "dimensions_sha256": pin(sorted(dimensions))}


def fixture_grid():
    lengths = (1, 383, 384, 385, 768, 769, 1153, 3961, 27121)
    axes = product((128, 256), (3, 7, 11), (1, 3, 5))
    return [[*entry, lengths[i % 9]] for i, entry in enumerate(axes)] + [[128, 11, 5, 57345], [256, 7, 3, 11469]]


def completed(path, kind, plan):
    raw = read(path)
    data = parse(raw)
    match(data, study="D49", phase=kind, status="matched", plan_sha256=plan, protocol_sha256=PROTOCOL_SHA)
    require(raw == encoded(data) + b"\n" and "error" not in data, "native_encoding")
    preview.numbers(data, "wall_ns process_cpu_ns peak_rss_bytes", 1)
    preview.numbers(data, "children_cpu_ns peak_child_rss_bytes")
    return data, sha(raw)


def built(plan):
    from scripts.build_synthesis_cpu import HEADERS

    build, digest = completed(BUILD / "build.json", "build", plan)
    match(build, source_sha256=sha(read(SOURCE)), headers=HEADERS, dylib_sha256=binary(BUILD / LIBRARY),
          control_sha256=CONTROL_SHA, machine="arm64", runtime="1.32.0", compiler_calls=1)
    require(binary(CONTROL / LIBRARY) == CONTROL_SHA != build["dylib_sha256"], "control_binary")
    return build, digest


def check_fixtures(cases):
    require(type(cases) is list and len(cases) == 20, "fixture_count")
    digests = set()
    for case, shape in zip(cases, fixture_grid(), strict=True):
        channels, taps, dilation, frames = shape
        match(case, shape=shape, control_ops=[], finite=True, byte_equal=True)
        require(len(case["control"]) == 2 and case["control"] == case["tiles"]
                and all(preview.digest(v) for v in case["control"]), "fixture_parity")
        digests.update(case["control"])
        operations(case["tiles_ops"], pairs=1)
        snake, conv = case["tiles_ops"]
        require(snake[:4] == [channels, frames, 0, 0] and conv[:4] == [channels, frames, taps, dilation],
                "fixture_operators")
    require(len(digests) == 40, "duplicate_fixture_outputs")


def native_receipt(plan):
    build, build_hash = built(plan)
    data, fixture_hash = completed(BUILD / "fixture.json", "fixture", plan)
    match(data, seed=49001, control_sha256=CONTROL_SHA, dylib_sha256=build["dylib_sha256"],
          build_sha256=build_hash, runtime="1.32.0", machine="arm64")
    check_fixtures(data["cases"])
    costs = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes")
    return {
        "study": "D49", "plan_sha256": plan, "protocol_sha256": PROTOCOL_SHA, "build_sha256": build_hash,
        "fixture_sha256": fixture_hash, "control_sha256": CONTROL_SHA, "dylib_sha256": build["dylib_sha256"],
        "cases": 20, "matched_outputs": 40, "inference_on_user_data": False,
        "build": {k: build[k] for k in costs}, "fixture": {k: data[k] for k in costs},
    }


def registration():
    from scripts import decode_d48_results as previous

    seal = design()
    native = native_receipt(seal.plan)
    raw = committed(NATIVE)
    require(raw == preview.encode(native), "unsealed_native")
    contract = previous.registration()
    require(contract.plan == seal.previous, "d48_plan")
    contract.plan, contract.native = seal.plan, sha(raw)
    contract.candidate = native["dylib_sha256"]
    contract.segments = seal.segments
    contract.control = seal.policy["control"]
    return contract
