import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_decode import LIVE, benchmark_command, engine_prompt, live_cases, stream_record
from decode_controls import compare, control_rows, ordered_replies, select_cases
from inkling_decode import add_server_options, check_sample, download, monitor_memory, server_command


def test_cached_artifacts_are_verified_even_if_already_present(tmp_path):
    artifact = tmp_path / "server.tar.gz"
    artifact.write_bytes(b"release")
    checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
    download("unused", checksum, artifact)
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download("unused", checksum, artifact)


def server_args(tmp_path, profile):
    parser = argparse.ArgumentParser()
    add_server_options(parser)
    args = parser.parse_args(["--profile", profile])
    args.server_bin = tmp_path / "llama-server"
    args.lora_gguf = tmp_path / "lora.gguf"
    args.base_gguf = tmp_path / "model.gguf"
    for path in (args.server_bin, args.lora_gguf, args.base_gguf):
        path.touch()
    return args


def test_cache_single_slot_and_warmup(tmp_path):
    args = server_args(tmp_path, "cache")
    command = server_command(args)
    assert command[command.index("--lora") + 1] == str(args.lora_gguf)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("-np") + 1] == "1"
    assert command[command.index("--moe-cache-mib") + 1] == "4096"
    assert "LLAMA_MOE_CACHE_WARMUP=0" in command and "--no-repack" in command
    assert "--cpu-moe" in command and "--special" in command
    args.cache_mib = 0
    with pytest.raises(ValueError):
        server_command(args)


def test_append_prefill_disables_only_rolling_checkpoints(tmp_path):
    args = server_args(tmp_path, "loop")
    default = server_command(args)
    assert "--ctx-checkpoints" not in default
    assert server_command(args, append_prefill=True) == [*default, "--ctx-checkpoints", "0"]
    args.profile = "reference"
    with pytest.raises(ValueError, match="b13718"):
        server_command(args, append_prefill=True)


def test_reference_distinguishes_original_layout_from_lower_metal_run(tmp_path):
    args = server_args(tmp_path, "reference")
    assert args.reference_cpu_layers == 20
    for count in (20, 24):
        args.reference_cpu_layers = count
        command = server_command(args)
        assert command[command.index("--n-cpu-moe") + 1] == str(count)
        assert "--moe-cache-mib" not in command and "-ot" not in command


def test_staged_reference_only_changes_the_pinned_server_environment(tmp_path, monkeypatch):
    args = server_args(tmp_path, "reference")
    args.staged_reference = True
    with pytest.raises(ValueError, match="original server"):
        benchmark_command(args)
    monkeypatch.setattr("inkling_decode.REFERENCE_SERVER", args.server_bin)
    model = args.base_gguf
    monkeypatch.setattr("inkling_decode.cached_model", lambda: model)
    args.base_gguf = args.server_bin = None
    library = tmp_path / "libggml-cpu.1.dylib"
    monkeypatch.setattr("benchmark_decode.LIBRARY", library)
    with pytest.raises(FileNotFoundError, match="build_decode_reference"):
        benchmark_command(args)
    library.touch()
    staged = benchmark_command(args)
    args.staged_reference = False
    assert staged == ["env", f"DYLD_LIBRARY_PATH={tmp_path}", *benchmark_command(args)]


def test_resident_profile_does_not_silently_switch_quantizations(tmp_path):
    args = server_args(tmp_path, "resident")
    command = server_command(args)
    assert command[command.index("-m") + 1] == str(args.base_gguf)
    assert "--moe-cache-mib" not in command
    args.base_gguf = None
    with pytest.raises(ValueError, match="base-gguf"):
        server_command(args)


@pytest.mark.parametrize("count", [1, 8, 12])
def test_loop_placement_leaves_selected_repeated_experts_on_device(tmp_path, count):
    args = server_args(tmp_path, "loop")
    args.loop_layers = count
    command = server_command(args)
    placement = command[command.index("-ot") + 1]
    pattern, backend = placement.split("=")
    assert backend == "CPU"
    for layer in range(24):
        for name in ("ffn_down_exps", "ffn_gate_up_exps"):
            placed_on_cpu = re.fullmatch(pattern, f"blk.{layer}.{name}.weight")
            assert bool(placed_on_cpu) == (layer < 6 or layer >= 6 + count)
        assert not re.fullmatch(pattern, f"blk.{layer}.attn_q.weight")
    assert "--cpu-moe" not in command


def test_sparse_host_placement_changes_only_the_expert_override(tmp_path):
    args = server_args(tmp_path, "loop")
    original = server_command(args)
    args.host_expert_layers = (0, 1, 2, 3, 4, 21, 22, 23)
    actual = server_command(args)
    index = actual.index("-ot") + 1
    assert original[:index] == actual[:index] and original[index + 1 :] == actual[index + 1 :]
    pattern, backend = actual[index].split("=")
    assert backend == "CPU"
    for layer in range(24):
        for name in ("ffn_down_exps", "ffn_gate_up_exps"):
            assert bool(re.fullmatch(pattern, f"blk.{layer}.{name}.weight")) == (layer in args.host_expert_layers)
        for name in ("attn_q", "ffn_gate_inp", "loop_msg_query"):
            assert not re.fullmatch(pattern, f"blk.{layer}.{name}.weight")
    for invalid in ((), (0, 0), (3, 24), (-1,), tuple(range(24))):
        args.host_expert_layers = invalid
        with pytest.raises(ValueError, match="host-expert-layers"):
            server_command(args)
    args.host_expert_layers = (0, 1)
    args.base_gguf = None
    with pytest.raises(ValueError, match="base-gguf"):
        server_command(args)
    args.profile = "cache"
    with pytest.raises(ValueError, match="profile loop"):
        server_command(args)


def test_append_benchmark_reserves_the_exact_committed_prefix_before_every_reply(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import benchmark_decode as bench

    args = server_args(tmp_path, "loop")
    args.out = tmp_path / "run"
    args.report = LIVE
    args.rounds = 1
    args.engine_prompt = True
    args.max_tokens = 56
    args.controls = None
    args.parity = args.staged_reference = False
    args.cache = "append"
    args.lora_scale = 1.0
    calls = []

    class Decoder:
        def __init__(self, url, **kwargs):
            assert kwargs["append_prefill"]
            self.client = SimpleNamespace(close=lambda: None)

        def set_lora(self, adapters):
            assert adapters == [{"id": 0, "scale": 1.0}]

        def prime_prefix(self, prefix):
            calls.append(prefix)
            return 123

    def reply(llm, prompt, cache):
        assert cache and calls[-1].endswith(bench.USER + bench.TEXT) and prompt.startswith(calls[-1])
        return {
            "text": "Go ahead.",
            "server": {"cache_n": 123},
            "first_token_s": 0.1,
            "first_phrase_s": 0.2,
            "total_s": 0.3,
        }

    monkeypatch.setattr(bench, "Inkling", Decoder)
    monkeypatch.setattr(bench, "guarded_server", lambda *args: nullcontext(("fake", 0.5)))
    monkeypatch.setattr(bench, "stream_record", reply)
    bench.run_benchmark(args)
    rows = list(map(json.loads, (args.out / "rows.jsonl").read_text().splitlines()))
    command = json.loads((args.out / "settings.json").read_text())["command"]
    assert command[command.index("--ctx-checkpoints") + 1] == "0"
    assert len(calls) == len(rows) == 5
    assert all(r["prefix_tokens"] == 123 and r["prime_s"] >= 0 for r in rows)


def test_control_scoring_joins_by_id_and_rejects_missing_or_duplicate_outputs():
    cases = [SimpleNamespace(example_id="a"), SimpleNamespace(example_id="b")]
    rows = [{"id": "b", "text": "B"}, {"id": "a", "text": "A"}]
    assert ordered_replies(cases, rows) == ["A", "B"]
    for invalid in (rows[:1], rows + rows[:1], rows[:1] * 2):
        with pytest.raises(ValueError):
            ordered_replies(cases, invalid)


def test_control_scoring_rejects_reused_ids_with_edited_prompts():
    cases = [SimpleNamespace(example_id="a", render_inkling=lambda: ("actual", "target"))]
    rows = [{"id": "a", "text": "response", "prompt_sha256": hashlib.sha256(b"other").hexdigest()}]
    with pytest.raises(ValueError, match="Prompt changed"):
        ordered_replies(cases, rows)
    rows[0]["prompt_sha256"] = hashlib.sha256(b"actual").hexdigest()
    assert ordered_replies(cases, rows) == ["response"]


def test_control_subsets_keep_pairs_together_and_resume_only_missing_ids():
    cases = [
        SimpleNamespace(example_id=group + condition, group_id=group, condition=condition)
        for group in ("first", "second")
        for condition in ("happy", "neutral")
    ]
    cases.append(SimpleNamespace(example_id="wait", group_id="wait", condition="explicit_hold"))
    assert select_cases(cases, 1, set()) == [cases[0], cases[1], cases[-1]]
    assert select_cases(cases, None, {"firsthappy"}) == cases[1:]


def test_paired_controls_use_scenario_groups_and_match_inputs():
    rows = [
        {
            "id": key,
            "group_id": "pair",
            "cue_suffix": key,
            "condition": key,
            "prompt_family": "p",
            "allowed_action": key,
            "prompt_sha256": key,
            "reply": key,
            "action_hit": key == "a",
        }
        for key in ("a", "b")
    ]
    changed = [dict(row, action_hit=not row["action_hit"]) for row in reversed(rows)]
    report = compare(rows, changed)
    assert report["candidate_only_hits"] == report["reference_only_hits"] == 1
    assert report["groups"] == 1
    assert report["group_bootstrap_95_pp"] == [0, 0]
    assert report["exact_text"] == 2
    for invalid in [
        rows[1:],
        rows + rows[:1],
        [rows[0], dict(rows[1], cue_suffix="modified")],
        [rows[0], dict(rows[1], prompt_sha256="modified")],
    ]:
        with pytest.raises(ValueError):
            compare(rows, invalid)


def test_memory_guard():
    sample = {"swap_mib": 6200, "free_pct": 38, "pressure": 1}
    check_sample(sample)
    check_sample(dict(sample, free_pct=28), 6200, 35)
    for update in ({"swap_mib": 7350}, {"free_pct": 25}, {"free_pct": 28}, {"pressure": 2}, {"swap_mib": 6330}):
        with pytest.raises(RuntimeError):
            check_sample({**sample, **update}, 6200, 27)


def test_pressure_stops_a_server_even_when_an_inflight_request_ignores_term(monkeypatch):
    events = []

    class Busy:
        def poll(self):
            return None

        def terminate(self):
            events.append("term")

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("server", timeout)
            events.append("reaped")

        def kill(self):
            events.append("kill")

    initial = {"free_pct": 42, "swap_mib": 6100, "pressure": 1}
    monkeypatch.setattr("inkling_decode.memory_sample", lambda: dict(initial, pressure=2))
    with pytest.raises(RuntimeError, match="memory pressure"):
        monitor_memory(Busy(), initial)
    assert events == ["term", "kill", "reaped"]


def test_frozen_live_prompts_match_the_benchmarked_renderings():
    report = json.loads(LIVE.read_text())
    measured = json.loads((LIVE.parent / "m5.json").read_text())
    prompts = {row["id"]: hashlib.sha256(row["prompt"].encode()).hexdigest() for row in live_cases(report)}
    assert prompts == {row["id"]: row["prompt_sha256"] for row in measured["live_cases"]}
    assert hashlib.sha256(engine_prompt(report).encode()).hexdigest() == measured["engine_prompt_sha256"]


def test_replay_renders_recorded_cues_without_injecting_the_answer():
    item = {
        "speaker": "sample",
        "sentence_code": "turn",
        "asr_text": "Friday works",
        "cue_suffix": '"Friday works" urgency=high evidence=good',
        "reply_adapted_lora_on": "Thanks for confirming!",
        "latency_ms": {"llm_total": 875},
    }
    (case,) = live_cases({"live_e2e_audio_demos": [item]})
    assert case["prompt"].count("Friday works") == 1
    assert item["cue_suffix"] in case["prompt"]
    assert case["expected"] not in case["prompt"]
    assert case["previous_s"] == 0.875


def test_engine_prompt_uses_the_separate_endpoint_transcript():
    cue = '"The flight is early." w1-w4 urgency=high evidence=good'
    report = {
        "duplex_engine": {"cue_suffix": cue, "endpoint_to_audio_s": 35.167},
        "live_e2e_audio_demos": [{"asr_text": "The flight is late."}],
    }
    prompt = engine_prompt(report)
    assert cue in prompt
    assert "late" not in prompt and "35.167" not in prompt


def test_replay_rejects_a_leaked_control_token():
    class FakeModel:
        def stream(self, prompt, stats, *, cache_prompt):
            yield "OK"
            yield "<|message_"
            yield "user|>"

    with pytest.raises(ValueError, match="Unexpected model output"):
        stream_record(FakeModel(), "test", True)


def test_interrupted_nonempty_stream_cannot_count_as_a_completed_control(tmp_path):
    class Interrupted:
        def stream(self, prompt, stats, *, cache_prompt):
            yield "Got it, we'll ship"

    with pytest.raises(RuntimeError, match="missing final server timings"):
        stream_record(Interrupted(), "test", True)
    completed = {"suite": "control", "id": "ok", "text": "OK", "server": {"predicted_n": 2}}
    aborted = {"suite": "control", "id": "bad", "text": "Got it, we'll ship", "server": {}}
    (tmp_path / "rows.jsonl").write_text(json.dumps(completed) + "\n" + json.dumps(aborted) + "\n")
    assert control_rows([tmp_path]) == [completed]
    cases = [SimpleNamespace(example_id=key) for key in ("ok", "bad")]
    with pytest.raises(ValueError, match="exactly one output"):
        ordered_replies(cases, control_rows([tmp_path]))
