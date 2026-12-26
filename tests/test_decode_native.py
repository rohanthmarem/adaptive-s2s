import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_decode_native as native
from reasoning_challenge import contrast_cases
from report_decode_native import grade, parser_failures, verify_segments


@pytest.mark.skipif(not shutil.which("clang++"), reason="Native gate tests need clang++")
def test_native_gate(tmp_path):
    binary = tmp_path / "gate"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Iscripts",
            "tests/decode_native_gate.cpp",
            "-o",
            binary,
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
    subprocess.run([binary], check=True, timeout=5)


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("clang++"), reason="Native decoder targets Darwin")
def test_complete_native_executable_with_fake_logits(tmp_path):
    include = native.ARTIFACTS / "native/include"
    if not (include / "llama.h").is_file():
        pytest.skip("Run scripts/build_decode_native.py first to install the pinned headers")
    binary = tmp_path / "synthetic"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-isystem",
            include,
            "scripts/decode_native.cpp",
            "tests/decode_native_fixture.cpp",
            "-o",
            binary,
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
    plan, results = tmp_path / "input.txt", tmp_path / "rows.jsonl"
    plan.write_text(
        "0 1 2 7 200000 200004 3 4 200010 200001 200004\n"
        + "".join(f"{i} 0 2 5 200000 200004 3 4 200010\n" for i in range(1, 7))
    )
    debug = {
        "LLAMA_BATCH_DEBUG": "1",
        "LLAMA_TRACE": "1",
        "LLAMA_MOE_CACHE_TRACE": str(tmp_path / "trace"),
        "GGML_METAL_CAPTURE_COMPUTE": "1",
    }
    proc = subprocess.run(
        [binary, "fixture", "fixture", plan, results],
        capture_output=True,
        check=True,
        timeout=8,
        env={**os.environ, **debug},
    )
    assert not proc.stdout and not proc.stderr
    rows = list(map(json.loads, results.read_text().splitlines()))
    for i, row in enumerate(rows):
        native.validate(row, i, "direct" if i == 0 else "native_low")
        assert row["text"] == ("Yes." if i in (0, 1, 2, 5) else "")
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "capped", "malformed", "ok", "invalid_text"]
    assert [r["generated"] for r in rows[:3]] == [3, 5, 10]
    assert rows[3]["private_count"] == 190


def test_isolated_launch_excludes_unrecognized_debug_flags(monkeypatch):
    monkeypatch.setenv("LLAMA_FUTURE_TRACE", "1")
    command = native.isolated_command("/usr/bin/env", "A=1", "B=2", "C=3", "D=4")
    proc = subprocess.run(command, capture_output=True, check=True, text=True, timeout=5)
    assert "A=1" in proc.stdout and "LLAMA_" not in proc.stdout


@pytest.mark.parametrize("effort", [0.0, 0.2])
def test_official_sft_and_parser_accept_speech_before_separate_sampling_marker(effort):
    pytest.importorskip("tml_renderers")
    from pilot_dataset import _to_tml_messages, make_inkling2_renderer
    from tml_renderers.parse_errors import ParseError

    renderer = make_inkling2_renderer(effort)
    example = replace(native.model_inputs(contrast_cases())[0], target_reply="Yes.")
    prefix, parser = renderer.render_for_completion(_to_tml_messages(example, text_only=True, include_target=False))
    sft = renderer.render_for_sft(_to_tml_messages(example, text_only=True))[0]
    prompt_ids = [token for span in prefix for token in span.span.tokens]
    sft_ids = [token for span in sft.input_token_spans for token in span.span.tokens]
    assert sft_ids[: len(prompt_ids)] == prompt_ids
    reply = sft_ids[len(prompt_ids) :]
    assert reply == [200001, 200004, 4393, 13, 200010]
    assert renderer.stop() == [200006]
    complete = parser.parse_tokens(reply)
    assert len(complete.messages) == 1 and complete.messages[0].content.text == "Yes."
    sampled = parser.parse_tokens(reply + renderer.stop())
    assert [type(m.content).__name__ for m in sampled.messages] == ["Text", "ModelEndSampling"]
    assert sampled.messages[0].content.text == complete.messages[0].content.text
    with pytest.raises(ParseError):
        parser.parse_tokens(reply[:-1])


def test_public_inputs_are_paired_on_the_actual_question():
    pytest.importorskip("tml_renderers")
    protocol = native.render_protocol()
    assert native.requests(native.frozen_protocol()) == native.requests(protocol)
    assert native.encode(protocol) == (native.EXPERIMENT / "native/protocol.json").read_text()
    requests = native.requests(protocol)
    assert len(requests) == 300
    assert len({tuple(ids) for _, _, _, ids in requests}) == 300
    positions = {name: Counter() for name in native.ARMS}
    for start in range(0, len(requests), 3):
        group = requests[start : start + 3]
        assert len({key for key, _, _, _ in group}) == 1
        inputs = {arm: ids for _, arm, _, ids in group}
        assert inputs["direct"] == inputs["native_none"] + [200001, 200004]
        assert inputs["native_low"][145:] == inputs["native_none"][143:]
        assert inputs["native_none"][-1] == 200010
        for j, (_, arm, prefix, ids) in enumerate(group):
            assert ids[prefix - 2 : prefix] == [200000, 200004]
            assert ids[prefix] < 199998
            positions[arm][j] += 1
    assert set(native.ORDERS) == set(permutations(native.ARMS))
    assert all(sorted(counts.values()) == [33, 33, 34] for counts in positions.values())


def test_runtime_executes_the_exact_frozen_plan_without_the_renderer(tmp_path, monkeypatch):
    payload = native.frozen_protocol()
    records = native.requests(payload)
    assert len(records) == 300
    directory = tmp_path / "native"
    directory.mkdir()
    payload["questions"][records[0][0]]["suffix_ids"][0] += 1
    (directory / "protocol.json").write_text(native.encode(payload))
    monkeypatch.setattr(native, "EXPERIMENT", tmp_path)
    with pytest.raises(ValueError, match="preregistered"):
        native.frozen_protocol()


def synthetic_row(**updates):
    row = {
        "index": 0,
        "generated": 3,
        "private_count": 0,
        "private_blocks": 0,
        "speech_count": 2,
        "prime_s": 1,
        "prefill_s": 0.5,
        "total_s": 2,
        "status": "ok",
        "text": "Yes.",
    }
    return {**row, **updates}


def test_total_budget_and_fail_closed():
    native.validate(synthetic_row(), 0, "direct")
    native.validate(synthetic_row(generated=192, private_count=184, private_blocks=1), 0, "native_low")
    capped = synthetic_row(status="capped", text="", generated=192, speech_count=0, private_count=190, private_blocks=1)
    native.validate(capped, 0, "native_low")
    for change in ({"text": "Yes."}, {"generated": 191}, {"generated": 193}, {"private_blocks": 0}):
        with pytest.raises(ValueError):
            native.validate({**capped, **change}, 0, "native_low")
    with pytest.raises(ValueError):
        native.validate(capped, 0, "direct")


@pytest.mark.parametrize(
    "change",
    [
        {"index": 1},
        {"private_count": 1},
        {"speech_count": 3},
        {"text": "<|message_model|>"},
        {"status": "malformed"},
        {"text": " "},
        {"total_s": 1.4},
        {"total_s": float("nan")},
        {"tokens": []},
        {"generated": True},
    ],
)
def test_reject_malformed_or_unapproved_fields(change):
    with pytest.raises(ValueError):
        native.validate(synthetic_row(**change), 0, "direct")


def test_resume_requires_a_contiguous_verified_prefix(tmp_path):
    records = [("a", "direct", 143, []), ("b", "direct", 143, [])]
    for i in range(2):
        folder = tmp_path / f"segment-{i:04d}"
        folder.mkdir()
        rows = folder / "rows.jsonl"
        rows.write_text(json.dumps(synthetic_row(index=i)) + "\n")
        assert len(native.read_rows(tmp_path, records)) == i + 1
    assert [r["id"] for r in native.read_rows(tmp_path, records)] == ["a", "b"]
    rows.write_text(json.dumps(synthetic_row()) + "\n")
    with pytest.raises(ValueError):
        native.read_rows(tmp_path, records)


def test_paired_scores_keep_every_failure_and_distinguish_last_token_success():
    cases = contrast_cases()
    rows = []
    for case in cases:
        for arm in native.ARMS:
            reply = synthetic_row(arm=arm, id=case.key, text=case.expected)
            if arm == "native_none":
                reply.update(generated=192, private_blocks=1, private_count=184)
            if arm == "native_low":
                reply.update(
                    generated=192, private_blocks=1, private_count=190, speech_count=0, text="", status="capped"
                )
            rows.append(reply)
    report = grade(cases, rows)
    none, low = (report["arms"][name] for name in ("native_none", "native_low"))
    assert none["at_budget_rate"] == low["at_budget_rate"] == 1
    assert none["cap_failure_rate"] == 0 and low["cap_failure_rate"] == 1
    assert none["totals"]["control_tokens"] == 6 * len(cases)
    assert low["totals"]["control_tokens"] == 2 * len(cases)
    assert low["totals"]["private_count"] == 190 * len(cases)
    assert low["totals"]["generated"] == 192 * len(cases)
    assert low["totals"]["total_s"] == 2 * len(cases)
    assert none["lead_yes_no"]["all"]["pairs_correct"] == 50
    assert low["lead_yes_no"]["all"]["correct"] == low["lead_yes_no"]["all"]["parsed"] == 0
    assert low["seconds_to_valid_speech"] is None
    assert report["comparisons"]["native_none_vs_native_low"]["losses"] == 100
    with pytest.raises(ValueError):
        grade(cases, rows[1:])


def test_segment_audit_reconstructs_conditioned_inputs(tmp_path):
    records = [("a", "direct", 2, [200000, 200004, 4, 200010, 200001, 200004])]
    folder = tmp_path / "segment-0000"
    folder.mkdir()
    plan = folder / "input.txt"
    plan.write_text("0 1 2 6 200000 200004 4 200010 200001 200004\n")
    run = {
        "start": 0,
        "stop": 1,
        "exit": 0,
        "input_sha256": native.file_sha256(plan),
        "memory": [{"swap_mib": 4000, "free_pct": 60, "pressure": 1}],
    }
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "rows.jsonl").write_text(json.dumps(synthetic_row()) + "\n")
    complete = verify_segments(tmp_path, records)[0]
    assert complete["completed"] == 1 and not complete["memory_guard_stop"]
    run["memory"].append({"swap_mib": 4000, "free_pct": 31, "pressure": 2})
    (folder / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="memory guard"):
        verify_segments(tmp_path, records)
    run["exit"] = None
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "rows.jsonl").write_text("")
    interrupted = verify_segments(tmp_path, records)[0]
    assert interrupted["completed"] == 0 and interrupted["memory_guard_stop"]
    plan.write_text(plan.read_text().replace(" 4 ", " 5 "))
    with pytest.raises(ValueError):
        verify_segments(tmp_path, records)


def test_parser_failure_audit_keeps_unscored_attempts_and_checks_their_replacements(tmp_path):
    protocol = native.frozen_protocol()
    (tmp_path / "protocol.json").write_text(native.encode(protocol))
    folder = tmp_path / "segment-0000"
    folder.mkdir()
    key, arm, prefix, ids = native.requests(protocol)[0]
    assert arm == "direct"
    plan = folder / "input.txt"
    plan.write_text(" ".join(map(str, (0, 1, prefix, len(ids), *ids))) + "\n")
    run = {
        "start": 0,
        "stop": 1,
        "exit": None,
        "input_sha256": native.file_sha256(plan),
        "memory": [{"swap_mib": 4000, "free_pct": 60, "pressure": 1}],
    }
    (folder / "run.json").write_text(json.dumps(run))
    first = folder / "rows.jsonl"
    failed = synthetic_row(status="malformed", text="", generated=4)
    first.write_text(json.dumps(failed) + "\n")
    corrected = synthetic_row(id=key, arm=arm)
    audit, archived = parser_failures(tmp_path, protocol, [corrected])
    assert json.loads(archived) == {
        **failed,
        "status": "parser_failure",
        "decoder_status": "malformed",
        "id": key,
        "arm": arm,
    }
    assert audit["rows_sha256"] == native.digest(archived)
    assert audit["attempts"] == audit["corrected_ok_matching_speech_count"] == 1
    assert not audit["included_in_corrected_scores"]
    assert audit["segments"][0]["completed"] == 1
    for bad in ([], [{**corrected, "id": "different"}]):
        with pytest.raises(ValueError):
            parser_failures(tmp_path, protocol, bad)
    for other in (synthetic_row(), {**failed, "text": "Yes."}, {**failed, "generated": 3}):
        first.write_text(json.dumps(other) + "\n")
        with pytest.raises(ValueError):
            parser_failures(tmp_path, protocol, [corrected])


def test_published_native_scores_replay_against_frozen_questions_and_http_hashes():
    folder = native.EXPERIMENT / "native"
    protocol = native.frozen_protocol()
    plan = native.requests(protocol)
    report = json.loads((folder / "summary.json").read_text())
    assert report["protocol_sha256"] == native.PROTOCOL_SHA
    assert report["overall_token_budget"] == native.CAP
    assert report["terminal"]["renderer_sampling_stop_id"] == protocol["stop_id"]
    assert report["terminal"]["end_message_id"] == 200010
    assert not report["release_after_sampling_stop"]
    assert len({s["binary_sha256"] for s in report["segments"]}) == 1
    assert all(s["exit"] == 0 and not s["memory_guard_stop"] for s in report["segments"])

    def checked_rows(path, expected_hash, failures=False):
        assert native.file_sha256(path) == expected_hash
        rows = []
        for i, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line)
            key, arm = row.pop("id"), row.pop("arm")
            assert (key, arm) == plan[i][:2]
            if failures:
                assert row["status"] == "parser_failure"
                row["status"] = row.pop("decoder_status")
                assert row["status"] == "malformed" and row["text"] == ""
            native.validate(row, i, arm)
            rows.append({"id": key, "arm": arm, **row})
        return rows

    rows = checked_rows(folder / "rows.jsonl", report["rows_sha256"])
    assert len(rows) == len(plan) == sum(s["completed"] for s in report["segments"])
    for key, score in grade(contrast_cases(), rows).items():
        assert score == report[key]
    audit = report["initial_parser_failures"]
    failed = checked_rows(folder / audit["rows_file"], audit["rows_sha256"], failures=True)
    assert len(failed) == audit["attempts"] == sum(s["completed"] for s in audit["segments"]) == 53
    assert not audit["included_in_corrected_scores"]
    assert Counter(r["arm"] for r in failed) == audit["by_arm"]
    assert audit["corrected_ok_matching_speech_count"] == sum(
        b["status"] == "ok" and a["speech_count"] == b["speech_count"] for a, b in zip(failed, rows)
    )
    reference = json.loads((ROOT / "experiments/reasoning/q2_comparison.json").read_text())["decoder"]
    parity = report["direct_parity"]
    assert parity["source_rows_sha256"] == reference["source_rows"]
    assert parity["settings_sha256"] == reference["settings_sha256"]
    direct = {r["id"]: native.digest(r["text"]) for r in rows if r["arm"] == "direct"}
    assert direct.keys() == reference["rows"].keys()
    assert all(
        protocol["questions"][k]["direct_prompt_sha256"] == r["prompt_sha256"] for k, r in reference["rows"].items()
    )
    assert parity["exact"] == sum(direct[k] == r["response_sha256"] for k, r in reference["rows"].items())
