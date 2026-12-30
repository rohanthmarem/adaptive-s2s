from __future__ import annotations

import ast
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from scripts import decode_d49_seal as tiles
from scripts.decode_d45_results import match, parse, preview, read
from scripts.decode_d49_seal import CONTROL, CONTROL_SHA, LIBRARY, ORDER, PRIOR_SHA, binary, committed
from scripts.reasoning_audio_repair.common import ROOT, checkpoint, encoded, pin, require, sha


PLAN = Path("experiments/decode/d50/plan.json")
GUARD_SHA = tiles.GUARD_SHA
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "75b9cae51a68ae7bb8b220129caac087daa1ded9caa99627837e58b89a18acea"
NATIVE = PLAN.with_name("native.json")
CONTEXT = tiles.PLAN.with_name("result.json")
CONTEXT_SHA = "989185a3f0c06ec08fa3a35fc87b699251a3fb3e34af4b133bff06cc84c841ae"
BUILD = ROOT / "out/decode/d50-native"
OUTPUT = ROOT / "out/decode/d50"
SOURCE = Path("scripts/decode_d50_affine.cpp")
ROWS = Path("scripts/synthesis_fast/kernels.cpp")
ROWS_SHA = "3c242fe846c4de62d8cf73891c250c965053bef563e78b0595be482253e9650c"
GRAPH = "kokoro.onnx"
GRAPHS = {
    "control": "b9e5078fa7bd7ee6ad5bed9931d28f9442b4c8effc4535c116516e318d24896c",
    "tiles": "24f6dbe6ca9365cf81f977c8c7258d839b3e4e1d69b16de45218f501ec11a93b",
}
PROFILE = {"nodes": 2218, "affine_rows": 48, "growth_bytes": -18125, "static_filters": {}}


def frozen_header():
    source, rows = read(tiles.SOURCE), read(ROWS)
    prefix = source[:source.index(b"Ort::Status rows(")]
    drain = source[source.index(b'extern "C" ORT_EXPORT int D49Drain'):source.index(b'extern "C" ORT_EXPORT OrtStatus')]
    start = rows.index(b"struct AffineRows {")
    body = rows[start:rows.index(b"\n};\n", start) + 4]
    require(sha(body) == ROWS_SHA and b"struct TiledConv {" in prefix and b"distribute(" in prefix, "frozen_rows")
    return prefix + body + b"}\n\n" + drain


def shared_ast():
    sources = {
        "scripts/decode_d48.py": {"turn"},
        "scripts/decode_d49.py": {"run", "serve", "cycle", "measured_voice", "inspect_engine"},
        "scripts/decode_d49_results.py": {"speech", "summary"},
    }
    digests = {}
    for name, keys in sources.items():
        definitions = [n for n in ast.parse(read(Path(name))).body if isinstance(n, ast.FunctionDef) and n.name in keys]
        require(len(definitions) == len(keys) and {n.name for n in definitions} == keys, "shared_definitions")
        digests[name] = pin([ast.dump(n, include_attributes=False) for n in definitions])
    old, new = (read(Path(f"scripts/decode_d{i}_guard.py")) for i in (49, 50))
    require(new.count(b'"scripts.decode_d50"') == 1, "guard_command")
    launchers = []
    for script in (old, new.replace(b'"scripts.decode_d50"', b'"scripts.decode_d49"')):
        main, = (n for n in ast.parse(script).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        launchers.append(ast.dump(main, include_attributes=False))
    require(launchers[0] == launchers[1], "guard_ast")
    digests["shared_guard_main"] = pin(launchers[0])
    return digests


def design():
    prior = tiles.design()
    raw = committed(PLAN)
    plan = parse(raw)
    match(plan, study="D50", protocol_sha256=PROTOCOL_SHA, d48_sha256=PRIOR_SHA, d49_sha256=CONTEXT_SHA,
          playback=False, production_changed=False, promotion=False, max_combined_mib=6144)
    for name, digest in plan["sources"].items():
        require(sha(read(Path(name))) == digest, "d50_source")
    spec, context = committed(PROTOCOL), committed(CONTEXT)
    require(sha(spec) == PROTOCOL_SHA and sha(context) == CONTEXT_SHA, "d50_protocol")
    policy = parse(spec)
    reference = parse(context)
    match(policy, control=prior.policy["control"], guard=prior.policy["guard"])
    match(policy["analysis"], **{k: v for k, v in prior.policy["analysis"].items() if k != "report"})
    match(policy["context"], result_sha256=CONTEXT_SHA, native_sha256=sha(committed(tiles.NATIVE)),
          plan_sha256=prior.plan, pool=False)
    match(reference, study="D49", matched=True, plan_sha256=prior.plan, turns=9, order=list(ORDER),
          native_sha256=policy["context"]["native_sha256"], pcm_sha256=policy["control"]["output_pcm_sha256"])
    match(reference["summary"], timing_screen=False, paired_ready_median_ns=policy["context"]["paired_ready_median_ns"])
    match(policy["treatment"], graph_sha256=GRAPHS["tiles"], graph_profile=PROFILE)
    match(policy["control"], graph_sha256=GRAPHS["control"], dylib_sha256=CONTROL_SHA)
    reserved = read(Path("experiments/synthesis/fast/reserved.json"))
    require(sha(reserved) == policy["context"]["prior_other_setup"]["reserved_sha256"], "prior_graph")
    match(parse(reserved)["bundles"]["fused"], mode="fused", graph_sha256=GRAPHS["tiles"],
          control={GRAPH: GRAPHS["control"], LIBRARY: CONTROL_SHA}, **PROFILE)
    shapes = []
    for item in reference["evidence"]:
        if item["variant"] == "tiles":
            voice = item["voice"]
            shapes.append([op["dimensions_sha256"] for op in (voice["warm"], *(j["ops"] for j in voice["jobs"]))])
    require(len(shapes) == 4 and all(s == shapes[0] for s in shapes), "prior_shapes")
    return SimpleNamespace(plan=sha(raw), policy=policy, previous=prior.previous, segments=prior.segments,
                           dimensions=shapes[0])


def graph_hash(folder):
    path = folder / GRAPH
    require(path.resolve(strict=True) == path and path.is_file(), "graph_path")
    return checkpoint(path)


def completed(phase, plan):
    raw = read(BUILD / (phase + ".json"))
    report = parse(raw)
    match(report, study="D50", phase=phase, status="matched", plan_sha256=plan, protocol_sha256=PROTOCOL_SHA,
          machine="arm64", runtime="1.32.0", control_sha256=CONTROL_SHA, MLX_ENABLE_TF32="0")
    require(raw == encoded(report) + b"\n" and "error" not in report, "native_encoding")
    preview.numbers(report, "wall_ns process_cpu_ns peak_rss_bytes", 1)
    preview.numbers(report, "children_cpu_ns peak_child_rss_bytes")
    return report, sha(raw)


def built(plan):
    from scripts.build_synthesis_cpu import HEADERS

    build, digest = completed("build", plan)
    match(build, source_sha256=sha(read(SOURCE)), headers=HEADERS, dylib_sha256=binary(BUILD / LIBRARY),
          frozen_header_sha256=sha(frozen_header()), affine_rows_sha256=ROWS_SHA, shared_ast=shared_ast(),
          compiler_calls=1)
    require(binary(CONTROL / LIBRARY) == CONTROL_SHA != build["dylib_sha256"], "control_binary")
    return build, digest


def fixtures(plan, build, build_hash):
    data, digest = completed("fixture", plan)
    match(data, seed=49001, dylib_sha256=build["dylib_sha256"], build_sha256=build_hash)
    tiles.check_fixtures(data["cases"])
    graphs = set()
    for case in data["cases"]:
        match(case, rounded_zero=True, inputs_unchanged=True)
        require(all(preview.digest(case[k]) for k in ("control_graph", "tiles_graph"))
                and case["control_graph"] != case["tiles_graph"], "fixture_graphs")
        graphs.update((case["control_graph"], case["tiles_graph"]))
    require(len(graphs) == 40, "duplicate_graph")
    return data, digest


def native_receipt(plan):
    build, build_hash = built(plan)
    fixture, fixture_hash = fixtures(plan, build, build_hash)
    graph, graph_hash_value = completed("graph", plan)
    match(graph, build_sha256=build_hash, fixture_sha256=fixture_hash, dylib_sha256=build["dylib_sha256"],
          graph_sha256=GRAPHS, profile=PROFILE)
    audit = graph["audit"]
    match(audit, fused=48, removed=96, preserved=2170)
    for k in ("ordered_nodes_sha256", "unchanged_fields_sha256", "original_model_fields_sha256"):
        require(preview.digest(audit[k]), "graph_proof")
    preview.numbers(graph, "transform_ns transform_cpu_ns audit_ns audit_cpu_ns", 1)
    require(graph["transform_ns"] + graph["audit_ns"] <= graph["wall_ns"]
            and graph["transform_cpu_ns"] + graph["audit_cpu_ns"] <= graph["process_cpu_ns"], "graph_clocks")
    costs = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes")
    return {
        "study": "D50", "plan_sha256": plan, "protocol_sha256": PROTOCOL_SHA, "build_sha256": build_hash,
        "fixture_sha256": fixture_hash, "graph_receipt_sha256": graph_hash_value,
        "control_sha256": CONTROL_SHA, "dylib_sha256": build["dylib_sha256"], "graph_sha256": GRAPHS,
        "shared_ast": build["shared_ast"], "frozen_header_sha256": build["frozen_header_sha256"],
        "affine_rows_sha256": ROWS_SHA, "profile": PROFILE, "audit": audit,
        "cases": 20, "matched_outputs": 40, "inference_on_user_data": False,
        "build": {k: build[k] for k in costs}, "fixture": {k: fixture[k] for k in costs},
        "graph": {k: graph[k] for k in (*costs, "transform_ns", "transform_cpu_ns", "audit_ns", "audit_cpu_ns")},
    }


def registration(*, report=None):
    from scripts import decode_d48_results as previous

    seal = design()
    native = native_receipt(seal.plan)
    raw = committed(NATIVE)
    require(raw == preview.encode(native), "unsealed_native")
    start, cpu = perf_counter_ns(), process_time_ns()
    try:
        require(graph_hash(CONTROL) == GRAPHS["control"] and graph_hash(BUILD) == GRAPHS["tiles"], "changed_graph")
    finally:
        if report is not None:
            phase = "graph_recheck" if report["runs"] else "graph_validation"
            require(phase + "_ns" not in report, "duplicate_graph_check")
            report[phase + "_ns"] = perf_counter_ns() - start
            report[phase + "_cpu_ns"] = process_time_ns() - cpu
    contract = previous.registration()
    require(contract.plan == seal.previous, "d48_plan")
    contract.plan, contract.native = seal.plan, sha(raw)
    contract.candidate = native["dylib_sha256"]
    contract.segments, contract.control = seal.segments, seal.policy["control"]
    contract.dimensions, contract.graph_setup = seal.dimensions, native["graph"]
    return contract
