import argparse
import csv
import json
import sys
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_decode_prefill as bench
from benchmark_decode import LIVE, engine_prompt, live_cases
from inkling_decode import add_server_options
from profile_decode_prefill import (
    matching_pass,
    preserves_reply,
    prompt_passes,
    summarize,
)

from inkling_duplex.llm import END, MODEL, TEXT, USER, Inkling


def test_recorded_checkpoint_intervals_reproduce_each_published_summary():
    manifest = json.loads(LIVE.with_name("prefill.json").read_text())
    data = LIVE.with_name("prefill.csv")
    assert sha256(data.read_bytes()).hexdigest() == manifest["sha256"]["prefill.csv"]
    groups = defaultdict(list)
    with data.open() as source:
        for row in csv.DictReader(source):
            assert row["last_n"] == "4" and row["passes"] == "2"
            times = {key: float(value) for key, value in row.items() if key.endswith("_ms")}
            assert times["prompt_ms"] == pytest.approx(times["before_last_ms"] + times["last_segment_ms"], abs=0.006)
            assert times["last_segment_ms"] == pytest.approx(
                times["checkpoint_interval_ms"] + times["after_checkpoint_ms"]
            )
            groups[row["run"], row["suite"]].append(dict(times, speech_retokenizes=int(row["speech_retokenizes"])))
    assert [{"run": key[0], "suite": key[1], **summarize(rows)} for key, rows in groups.items()] == manifest[
        "summaries"
    ]


def test_split_timing_uses_batch_boundaries_and_matches_logged_client_rows():
    lines = [
        "0.59.990.000 I slot op: id 0 | task 12 | new prompt, n_ctx_slot = 1024, task.n_tokens = 190",
        "0.59.993.000 I slot op: id 0 | task 12 | cached n_tokens = 143, memory_seq_rm [143, end)",
        "1.00.250.750 I slot op: id 0 | task 12 | cached n_tokens = 186, memory_seq_rm [186, end)",
        (
            "1.00.275.750 I slot op: id 0 | task 12 | created context checkpoint 2 of 32 "
            "(pos_min = 185, pos_max = 185, n_tokens = 186, size = 32.723 MiB)"
        ),
        "1.04.990.000 I slot print: id 0 | task 12 | prompt eval time =   402.42 ms /   47 tokens",
        "1.04.990.005 I slot release: id 0 | task 12 | stop processing: n_tokens = 196, truncated = 0",
    ]
    record = {"id": "case", "server": {"cache_n": 143, "prompt_n": 47, "prompt_ms": 402.424, "predicted_n": 7}}
    task = matching_pass(record, prompt_passes(lines))
    assert task["passes"] == 2 and task["last_n"] == 4
    assert task["before_last_ms"] == 260.75 and task["retained_n"] == 196
    assert task["checkpoint_interval_ms"] == 25.0
    record["server"]["prompt_n"] += 1
    with pytest.raises(ValueError, match="Missing matching"):
        matching_pass(record, prompt_passes(lines))
    lines[-1] = lines[-1].replace("truncated = 0", "truncated = 1")
    with pytest.raises(ValueError, match="Truncated task"):
        list(prompt_passes(lines))


def test_spoken_retokenization_flags_whitespace_changes_and_hidden_tokens():
    row = {"pieces": ["Y", "e", "s", "."], "server": {"predicted_n": 5}}
    assert preserves_reply(row, list)
    assert not preserves_reply({**row, "pieces": [" ", "Y", "e", "s"]}, list)
    assert not preserves_reply({**row, "server": {"predicted_n": 7}}, list)


def test_policy_prompts_keep_the_full_hint_but_use_plain_history():
    report = json.loads(LIVE.read_text())
    transcript = report["live_e2e_audio_demos"][0]["asr_text"]
    prefix = "system" + USER + TEXT
    tail = END + MODEL + TEXT
    prompt = prefix + transcript + " [Be concise.]" + tail
    plan = {"id": "live_p1052_A", "arm": "policy", "prompt": prompt, "direct_reply": ""}
    cases = list(bench.replay_cases(report, [plan, dict(plan, prompt="", direct_reply="OK.")]))
    assert len(cases) == 6
    assert cases[-1] == ("policy", "live_p1052_A", prompt, prefix + transcript + tail)
    inspection = list(bench.inspect_prefixes(cases, list))
    assert all(case["next_history_keeps_prompt"] for case in inspection[:-1])
    assert not inspection[-1]["next_history_keeps_prompt"]
    assert inspection[-1]["prefix_n"] == len(prefix)
    with pytest.raises(ValueError, match="strict token prefix"):
        list(bench.inspect_prefixes(cases, lambda text: [len(text)]))
    with pytest.raises(ValueError, match="Unrecognized policy"):
        list(bench.replay_cases(report, [dict(plan, prompt=prefix + "Other" + tail)]))


def test_paired_replay_rejects_missing_duplicate_and_mismatched_prompts():
    a = {"round": 0, "suite": "live", "id": "turn", "mode": "checkpoint", "prompt_sha256": "A"}
    b = dict(a, mode="append", prompt_sha256="B")
    for rows in ([a], [a, a], [a, b]):
        with pytest.raises(ValueError):
            bench.paired_summary(rows)


def test_paired_driver_records_full_requests_cache_hits_and_balanced_order(monkeypatch, tmp_path):
    commands, requests = [], []
    retained = b""
    report = json.loads(LIVE.read_text())
    expected = [case["prompt"] for case in live_cases(report)] + [engine_prompt(report)]

    @contextmanager
    def fake_server(command, directory, port):
        nonlocal retained
        retained = b""
        commands.append("--ctx-checkpoints" in command)
        yield "http://test.invalid", 1.0
        (directory / "server.log").write_text("".join(log))
        log.clear()

    log = []

    def respond(request):
        nonlocal retained
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(body["content"].encode())})
        if request.url.path == "/lora-adapters":
            assert body == [{"id": 0, "scale": 1.0}]
            return httpx.Response(200, json={})
        assert body["lora"] == [{"id": 0, "scale": 1.0}]
        prompt = body["prompt"]
        if body.get("stream"):
            requests.append(prompt)
            prompt = prompt.encode()
        else:
            prompt = bytes(prompt)
        cached = len(retained) if prompt.startswith(retained) else 0
        if not commands[-1] and body.get("stream") and prompt.startswith(retained[:-4]):
            cached = len(retained) - 4
        retained = prompt + b"Yes." if body.get("stream") else prompt
        n = len(prompt)
        task = len(log)
        events = [f"new prompt, task.n_tokens = {n}", f"cached n_tokens = {cached}, memory_seq_rm"]
        if not commands[-1] and n - cached > 4:
            events.append(f"cached n_tokens = {n - 4}, memory_seq_rm")
        events.extend(
            [
                f"prompt eval time = 200.00 ms / {n - cached} tokens",
                f"stop processing: n_tokens = {len(retained)}, truncated = 0",
            ]
        )
        log.extend(f"0.00.100.001 I slot op: id 0 | task {task} | {event}\n" for event in events)
        if not body.get("stream"):
            return httpx.Response(200, json={"content": "Discard"})
        timings = {"cache_n": cached, "prompt_n": n - cached, "prompt_ms": 200, "predicted_n": 5}
        end = json.dumps({"stop": True, "timings": timings})
        return httpx.Response(200, text='data: {"content":"Yes."}\n\ndata: ' + end + "\n\n")

    def offline_client(*args, **kwargs):
        llm = Inkling(*args, **kwargs)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(respond))
        return llm

    monkeypatch.setattr(bench, "Inkling", offline_client)
    monkeypatch.setattr(bench, "guarded_server", fake_server)
    parser = argparse.ArgumentParser()
    add_server_options(parser)
    args = parser.parse_args([])
    args.lora_gguf = args.base_gguf = args.server_bin = tmp_path / "offline"
    args.server_bin.touch()
    args.out, args.rounds, args.plans, args.inspect = tmp_path / "run", 2, None, False
    bench.benchmark(args)
    assert commands == [False, True, True, False]
    assert requests == expected * 4
    summary = json.loads((args.out / "summary.json").read_text())["summary"]
    rows = [json.loads(line) for file in args.out.glob("*/rows.jsonl") for line in file.read_text().splitlines()]
    assert bench.paired_summary(rows) == summary
    assert summary["engine"]["pairs"] == 2
    assert summary["live"]["exact_text"] == 8
    assert summary["live"]["append"]["full_prefix_hits"] == summary["live"]["append"]["single_pass"] == 8
    assert summary["live"]["checkpoint"]["single_pass"] == 0
    assert summary["live"]["append"]["next_extension_hits"] == 8
