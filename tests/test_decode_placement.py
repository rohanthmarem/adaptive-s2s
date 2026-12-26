import csv
import json
import re
import struct
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_gguf import Header, Tensor, adapter_targets, directory, read_index
from profile_decode_placement import (
    BUDGET_MIB,
    CORE,
    MANIFEST,
    MIN_SLOTS,
    Layout,
    minimize_host_visits,
    placement,
    summarize_archive,
    verify_server,
)


def fixture_file(path, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, shape, kind, raw in tensors:
        header.extend(struct.pack("<Q", len(name)) + name.encode())
        header.extend(struct.pack("<I" + "Q" * len(shape), len(shape), *shape))
        header.extend(struct.pack("<IQ", kind, len(data)))
        data.extend(raw + bytes(-len(raw) % 32))
    header.extend(bytes(-len(header) % 32))
    path.write_bytes(header + data)
    return Header(path.stat().st_size, 24, len(header), sha256(header).hexdigest())


def test_inspection_reads_only_the_pinned_directory_and_checks_structure(tmp_path):
    path = tmp_path / "weights"
    spec = fixture_file(path, [("a", (8,), 0, b"x" * 32), ("b", (16,), 0, b"y" * 64)])
    header, tensors = read_index(path, spec)
    assert len(header) + 96 == path.stat().st_size
    assert tensors["a"].offset == 0 and tensors["b"].offset == 32 and tensors["b"].size == 64
    modified = bytearray(header)
    struct.pack_into("<Q", modified, tensors["b"].field + 4, 0)
    with pytest.raises(ValueError, match="extent"):
        directory(modified, 24, spec.file_bytes)
    path.write_bytes(modified + bytes(96))
    with pytest.raises(ValueError, match="SHA-256"):
        read_index(path, spec)
    path.write_bytes(header)
    with pytest.raises(ValueError, match="size"):
        read_index(path, spec)


def test_adapter_requires_complete_pairs_and_compatible_base_shapes():
    base = {"q": Tensor((32, 16), 8, 0, 0, 544)}
    compact = {"q": Tensor((32, 16), 1, 0, 0, 1024)}
    adapter = {"q.lora_a": Tensor((32, 8), 1, 0, 0), "q.lora_b": Tensor((8, 16), 1, 0, 0)}
    assert adapter_targets(compact, base, adapter) == {"q"}
    with pytest.raises(ValueError, match="complete"):
        adapter_targets(compact, base, {"q.lora_a": adapter["q.lora_a"]})
    with pytest.raises(ValueError, match="rank-8"):
        adapter_targets(compact, base, {**adapter, "q.lora_b": replace(adapter["q.lora_b"], shape=(4, 16))})
    with pytest.raises(ValueError, match="Mismatched"):
        adapter_targets({"q": replace(compact["q"], shape=(16, 32))}, base, adapter)
    with pytest.raises(ValueError, match="Q8_0"):
        adapter_targets(compact, compact, adapter)


def test_seven_measured_cache_allocations_and_equal_budget_optimum_are_reproducible():
    report = json.loads(MANIFEST.read_text())
    plans = report["predicted_allocations"]
    q2, q4 = ([Layout(**layout) for layout in report[f"{model}_layouts"]] for model in ("q2", "q4"))
    by_block = [
        {i: tuple(t for t in layout.types if t != 0) for layout in layouts for i in layout.blocks}
        for layouts in (q2, q4)
    ]
    changed = sum(a != b for i in range(24) for a, b in zip(by_block[0][i], by_block[1][i], strict=True))
    descriptors = report["tensor_descriptors"]
    assert changed == descriptors["different_expert_types"] == 37
    assert descriptors["different_types"] == (
        changed
        + report["attention_lora"]["q2_changed_types"]
        + len(descriptors["other_changes_outside_experts_and_lora"])
    )
    assert descriptors["routers_fp32_in_both"] == 24 and not descriptors["routing_decisions_compared"]
    assert plans["q4_cache"] == placement(q4, (), 4096)
    assert plans["q4_loop2"] == placement(q4, range(6, 8), 512)
    assert plans["q4_loop4"] == placement(q4, range(6, 10), 1024)
    assert plans["q4_loop6"] == placement(q4, range(6, 12), 1536)
    assert plans["q4_loop8"] == placement(q4, range(6, 14), 1024)
    q4_challenger = minimize_host_visits(
        q4, report["q4_expert_budget_mib"], report["q4_minimum_cache_slots_per_layout"]
    )
    assert q4_challenger == plans["q4_equal_budget_optimized"] == placement(q4, range(6, 15), 478)
    assert q4_challenger["expert_allocation_mib"] == pytest.approx(plans["q4_loop8"]["expert_allocation_mib"], abs=5)
    assert plans["q2_loop8"] == placement(q2, range(6, 14), 512)
    assert plans["q2_loop12"] == placement(q2, CORE, 768)
    assert len(report["observed_allocations"]) == 7
    for name, recorded in report["observed_allocations"].items():
        for field, value in recorded.items():
            assert plans[name][field] == pytest.approx(value, abs=0.0051)
    before, after = plans["q2_equal_budget_loop"], plans["q2_equal_budget_optimized"]
    assert before == placement(q2, CORE, 1858)
    assert after == minimize_host_visits(q2, BUDGET_MIB, MIN_SLOTS)
    assert after["host_expert_layers"] == [0, 1, 2, 3, 4, 21, 22, 23]
    assert before["expert_allocation_mib"] == pytest.approx(after["expert_allocation_mib"], abs=0.3)
    for plan in (before, after):
        assert plan["expert_allocation_mib"] <= BUDGET_MIB
        assert min(plan["cache_slots"]) >= MIN_SLOTS
        assert set(plan["host_expert_layers"]).isdisjoint(CORE)
    assert after["host_mib_counting_revisits"] < before["host_mib_counting_revisits"] * 0.57
    with pytest.raises(ValueError, match="No placement"):
        minimize_host_visits(q2, 8, MIN_SLOTS)
    with pytest.raises(ValueError, match="eight"):
        placement(q2, CORE, 8)


def test_server_must_verify_unmodified_recurrence_experts_lora_and_placement():
    log = """
inkling2_loop.loop.count u32 = 3
inkling2_loop.loop.start u32 = 6
inkling2_loop.loop.end u32 = 18
inkling2_loop.loop.varying bool = false
print_info: n_layer = 48
print_info: n_expert = 128
print_info: n_expert_used = 8
loaded 288 tensors from lora file
direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)
MTL0 MoE cache size = 346.82 MiB for 1984.50 MiB of host experts
"""
    expected = json.loads(MANIFEST.read_text())["predicted_allocations"]["q2_equal_budget_optimized"]
    assert verify_server(log, expected) == {"cache_allocated_mib": 346.82, "host_expert_mib": 1984.5}
    for field in ("= 3", "= 48", "= 8", "288", "direct I/O on", "346.82", "1984.50"):
        with pytest.raises(ValueError):
            verify_server(log.replace(field, "0"), expected)


def test_archived_pairs_match_the_prefill_trace_and_exclude_the_cancelled_control():
    archived = json.loads(MANIFEST.read_text())["archived_checkpoint_replays"]
    data = MANIFEST.with_name("placement_pairs.csv")
    assert sha256(data.read_bytes()).hexdigest() == archived["sha256"]
    with data.open() as source:
        rows = list(csv.DictReader(source))
    assert summarize_archive(rows) == archived["results"]
    assert [group["pairs"] for group in archived["results"]] == [8, 12, 10]
    assert not archived["equal_budget"] and not archived["append_prefill"]
    with MANIFEST.with_name("prefill.csv").open() as source:
        timings = {(r["run"], r["suite"], r["id"], r["round"]): r for r in csv.DictReader(source)}
    for row in rows:
        run = {"q2_loop8": "q2loop8", "q4_loop4": "loop4"}[row["reference"]]
        reference = timings[run, row["suite"], row["id"], row["iteration"]]
        assert row["id"] != "ev_hinv09"
        assert row["before_reply_sha256"] == row["after_reply_sha256"]
        assert (row["cache_n"], row["prompt_n"]) == (reference["cache_n"], reference["prompt_n"])
        assert 1000 * float(row["before_first_token_s"]) == pytest.approx(float(reference["first_token_ms"]), abs=0.001)


def measurement(suite, name, response, delay, *, hit=True):
    return {
        "id": name,
        "suite": suite,
        "prompt_sha256": sha256(name.encode()).hexdigest(),
        "prefix_tokens": 50,
        "prime_s": 1.0,
        "first_token_wall_s": delay,
        "first_phrase_s": delay + 0.2,
        "total_s": delay + 1,
        "text": response,
        "server": {"cache_n": 50 if hit else 0, "prompt_n": 30 if hit else 80, "predicted_n": 12},
    }


def test_timing_pairs_reject_prompt_drift_and_report_cold_and_changed_replies():
    from benchmark_decode_placement import pair_timings, timing_summary

    a = [measurement("live", "a", "Hi", 0.7), measurement("live", "b", "Go", 1)]
    b = [measurement("live", "b", "Hold", 2, hit=False), measurement("live", "a", "Hi", 0.4)]
    prompts = {("live", r["id"]): r["prompt_sha256"] for r in a}
    report = timing_summary(pair_timings(a, b, prompts))
    assert report["exact_replies"] == report["both_prefix_hits"] == 1
    assert report["distinct_prompts"] == report["pairs"] == 2
    assert report["loop"]["prefix_hits"] == 2 and report["optimized"]["prefix_hits"] == 1
    assert report["all_median_paired_reduction_s"]["first_phrase_s"] == pytest.approx(-0.35)
    assert report["both_hits_median_paired_reduction_s"]["prime_to_phrase_s"] == pytest.approx(0.3)
    assert report["exact_replies_median_paired_reduction_s"]["first_token_wall_s"] == pytest.approx(0.3)
    for invalid in (b[:1], b + b[:1], [b[0], b[0]]):
        with pytest.raises(ValueError, match="duplicate"):
            pair_timings(a, invalid, prompts)
    for field, value in (
        ("prompt_sha256", "changed"),
        ("prefix_tokens", 48),
        ("server", {"cache_n": 0, "prompt_n": 3}),
    ):
        with pytest.raises(ValueError, match="changed"):
            pair_timings(a, [b[0], {**b[1], field: value}], prompts)


def test_scheduling_control_pairs_reverse_the_correct_answer_with_one_time_change():
    from benchmark_decode_placement import scheduling_checks, scheduling_scores

    checks = scheduling_checks()
    rows = []
    assert len(checks) == 24
    for index in range(12):
        pair = [checks[f"gap-{index}-{v}"] for v in range(2)]
        assert {target for _, target in pair} == {"yes", "no"}
        assert len({re.sub(r"next call starts at \d\d:\d\d", "", prompt) for prompt, _ in pair}) == 1
    for key, (prompt, target) in checks.items():
        question = prompt.split("My first call starts at ")[1].split("minutes between calls?")[0]
        h1, m1, duration, h2, m2, gap = map(int, re.findall(r"\d+", question))
        available = 60 * (h2 - h1) + m2 - m1 - duration
        truth = available >= gap if "at least" in question else available < gap
        assert target == ("yes" if truth else "no")
        rows.append({"id": key, "suite": "scheduling", "text": f"  {target.title()}, here is why."})
    assert scheduling_scores(checks, rows)["both_correct"] == 12
    rows[0]["text"] = "Yesterday is irrelevant."
    report = scheduling_scores(checks, rows)
    assert report["correct"] == 23 and report["unparsed"] == 1 and report["both_correct"] == 11
    with pytest.raises(ValueError, match="Missing"):
        scheduling_scores(checks, rows[1:])


def test_complete_placement_protocol_alternates_order_then_scores_once_per_arm(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import benchmark_decode_placement as bench

    case = SimpleNamespace(example_id="case", group_id="g", condition="happy", render_inkling=lambda: ("case", "ok"))
    prompts = {("live", "a"): sha256(b"a").hexdigest(), ("engine", "e"): sha256(b"e").hexdigest()}
    launches, scored = [], []
    monkeypatch.setattr(bench, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(bench, "read_index", lambda *args: None)
    monkeypatch.setattr(bench, "frozen_inputs", lambda path: ([case], prompts))
    monkeypatch.setattr(bench, "benchmark_command", lambda args, append_prefill: ["local", args.cache_mib])
    monkeypatch.setattr(bench, "verify_server", lambda log, plan: plan["host_expert_mib"])
    monkeypatch.setattr(bench, "save_cases", lambda cases, path: path.write_text("[]"))

    def replay(args, *, scheduling):
        assert args.cache == "append" and args.ctx == 1024 and args.lora_scale == 1
        assert args.parity == (len(launches) < 2)
        launches.append((args.out.name, args.cache_mib))
        args.out.mkdir()
        (args.out / "server.log").write_text("")
        if args.controls:
            assert args.rounds == 0
            rows = [measurement("control", "case", "ok", 1)]
            for key, prompt in scheduling:
                row = measurement("scheduling", key, "Yes.", 1)
                row["prompt_sha256"] = sha256(prompt.encode()).hexdigest()
                rows.append(row)
        else:
            assert args.rounds == 1 and args.engine_prompt and not scheduling
            rows = [measurement(suite, key, "ok", 0.9) for suite, key in prompts]
        if args.parity:
            probe = {"id": "p", "prompt_ids": [42], "off": {"a": 0}, "on": {"b": 0}, "max_logprob_delta": 1}
            (args.out / "summary.json").write_text(json.dumps({"parity": [probe]}))
        (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def score(cases, runs, directory):
        assert len(launches) == 6 and runs == [directory] and cases == [case]
        scored.append(directory.name)
        row = {
            "id": "case",
            "action_hit": True,
            "reply": "ok",
            "cue_suffix": "",
            "condition": "happy",
            "prompt_family": "f",
            "group_id": "g",
            "allowed_action": "a",
        }
        (directory / "eval_final.jsonl").write_text(json.dumps(row) + "\n")

    monkeypatch.setattr(bench, "run_benchmark", replay)
    monkeypatch.setattr(bench, "score", score)
    args = SimpleNamespace(
        out=tmp_path / "run",
        comparison="q2-placement",
        inspect=True,
        controls=None,
        groups_per_pattern=None,
        rounds=2,
        port=1,
    )
    assert bench.benchmark(args)["controls"] == 1 and not args.out.exists() and not launches
    args.inspect = False
    result = bench.benchmark(args)
    assert launches == [
        ("live-0-loop", 1858),
        ("live-0-optimized", 349),
        ("live-1-optimized", 349),
        ("live-1-loop", 1858),
        ("controls-loop", 1858),
        ("controls-optimized", 349),
    ]
    assert scored == ["controls-loop", "controls-optimized"]
    assert result["timing"]["live"]["pairs"] == result["timing"]["engine"]["pairs"] == 2
    assert result["phase4"]["n"] == result["phase4"]["exact_text"] == 1
    assert result["timing"]["scheduling"]["pairs"] == result["scheduling_checks"] == 24
    assert result["scheduling"]["loop"]["correct"] == 12
    assert result["scheduling"]["optimized"]["both_correct"] == 0
    assert result["adapter"][0]["top1_match"] == {"off": True, "on": True}
    assert json.loads((args.out / "summary.json").read_text()) == result
    with pytest.raises(FileExistsError):
        bench.benchmark(args)
