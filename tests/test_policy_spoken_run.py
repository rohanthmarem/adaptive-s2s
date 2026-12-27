import io
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import policy_spoken_capture as capture
import policy_spoken_data as data
import policy_spoken_ledger as ledger
import policy_spoken_report as report
import policy_spoken_run as run
from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import Turn
from policy_spoken_arms import ARMS, prepare


class Recognizer:
    def __init__(self):
        self.calls = 0

    def words(self, audio):
        self.calls += 1
        return [(t, i * 0.1, (i + 1) * 0.1) for i, t in enumerate("Where is the museum?".split())]


class FakeStream:
    tick_samples = 1280

    def __init__(self):
        self.ticks = 0

    def push(self, samples):
        assert len(samples) == self.tick_samples
        self.ticks += 1

    def complete(self, samples):
        assert self.ticks == len(samples) // self.tick_samples
        return self


class FakeAnalyzer:
    affect = None

    def reset(self):
        self.state = SimpleNamespace(clone=lambda: SimpleNamespace())
        self.until = 0

    def analyze(self, samples, text, words, affect_stream):
        assert self.until == 0 and len(words) == 4 and affect_stream.ticks == 6
        self.until = len(samples)
        return SimpleNamespace(formatted=f'"{text}" w2-w4 urgency=high evidence=good')


class FakeClient:
    def __init__(self, pieces, cached=0):
        self.pieces = pieces
        self.calls = []
        self.cached = cached

    def stream(self, prompt, stats, cache_prompt=True):
        self.calls.append((prompt, cache_prompt))
        stats.server_timings = {"cache_n": self.cached, "predicted_n": len(self.pieces) + 1, "prompt_n": 12}
        yield from self.pieces


def test_one_asr_and_new_stream_per_full_recording(monkeypatch):
    analyzer, asr = FakeAnalyzer(), Recognizer()
    settings = Settings(reply_policy="guarded", use_prosody=True, use_reasoning=True)
    monkeypatch.setattr(settings, "affect_stream", lambda _: FakeStream())
    buf = io.BytesIO()
    sf.write(buf, np.zeros(8100, dtype=np.float32), 16000, format="WAV")
    for i in range(2):
        record = capture.capture_one(settings, asr, analyzer, f"0/{i}", buf.getvalue())
        assert record["samples"] == 8100 and asr.calls == i + 1
        assert set(record["requests"]) == set(ARMS)
        for arm, request in record["requests"].items():
            assert request["prompt"].count(record["heard"]) == 1
            assert ("urgency=high evidence=good" in request["prompt"]) == (arm in ("guarded", "anchored"))


def test_offline_text_matches_spoken_phrases():
    settings = Settings(reply_policy="guarded", use_prosody=True, use_reasoning=True)
    text = "Who wrote this book?"
    cue = f'"{text}" evidence=noisy'
    fake = FakeClient(["<|content_thinking|>hidden", "<|content_text|>", "It was **Liz**. ", "Yes!"])
    phrases = []
    generate_reply(fake, settings, [Turn("user", text, cue)], lambda phrase, _: phrases.append(phrase))
    job = prepare(settings, text, cue, "guarded")
    line = run.spoken_reply(fake, job, token_limit=5)
    assert fake.calls == [(job["prompt"], True), (job["prompt"], False)]
    assert line["reply"] == " ".join(phrases) == "It was Liz. Yes!"
    assert line["capped"]


def test_silent_and_direct_not_dropped_and_no_warm_cache():
    fake = FakeClient([])
    for direct in ("", "I don't have those details."):
        assert run.spoken_reply(fake, {"prompt": "", "direct": direct}, 56)["reply"] == direct
    assert not fake.calls
    assert run.spoken_reply(fake, {"prompt": "hello"}, 56)["reply"] == ""
    with pytest.raises(RuntimeError, match="non-cold"):
        run.spoken_reply(FakeClient([], cached=2), {"prompt": "hello"}, 56)


def test_validate_launcher_and_assets(monkeypatch):
    from inkling_decode import loop_placement

    spec = data.read(data.PROTOCOL)["runtime"]
    decoder = spec["decoder"]
    launch = [
        "llama-server", "--host", "127.0.0.1", "--port", "18094", "-np", "1",
        "-c", "1024", "-ot", loop_placement(8, None), "--moe-cache-mib", "512", "--ctx-checkpoints", "0",
    ]
    monkeypatch.setattr(run.subprocess, "check_output", lambda cmd, **k: "3444" if cmd[0] == "lsof" else " ".join(launch))
    run.validate_launcher(decoder)
    with pytest.raises(ValueError, match="loop8"):
        run.validate_launcher(decoder | {"cache_mib": 1024})
    with pytest.raises(ValueError, match="loop8"):
        run.validate_launcher(decoder | {"loop_layers": 4})
    routes = {
        "/props": {
            "build_info": decoder["build"], "model_path": decoder["gguf"], "total_slots": 1,
            "default_generation_settings": {"n_ctx": 1024},
        },
        "/health": {"status": "ok"},
        "/v1/models": {"data": [{"id": decoder["gguf"]}]},
        "/lora-adapters": [{"id": 0, "scale": 1, "path": decoder["adapter"]["file"]}],
    }

    def get(url, timeout):
        assert url.startswith("http://127.0.0.1:18094/") and timeout == 5
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: routes[url.removeprefix(run.URL)])

    client = SimpleNamespace(get=get)
    run.validate_server(client, decoder)
    routes["/lora-adapters"][0]["scale"] = 0
    with pytest.raises(ValueError, match="adapter"):
        run.validate_server(client, decoder)


@pytest.mark.parametrize("split,arms", [("dev", ARMS), ("test", ARMS[:3])])
def test_balanced_positions_and_resume_rejects_substitutions(tmp_path, split, arms):
    panel = [p for p in data.read(data.PANEL)["questions"] if p["split"] == split]
    inputs = {
        f"{p['row']}/{r}": {
            "requests": {a: {"source": "model", "prompt": f"{r}/{a}"} for a in arms},
            "pcm_sha256": data.digest(str(p["row"]) + r),
        } for p in panel for r in data.REGIONS
    }
    jobs = list(run.requests(panel, inputs, arms))
    assert len(jobs) == len(inputs) * len(arms)
    positions = Counter((meta["arm"], i % len(arms)) for i, (meta, _) in enumerate(jobs))
    assert set(positions.values()) == {len(inputs) // len(arms)}
    rows = [meta | {"reply": "", "cached": 0} for meta, _ in jobs]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n")
    assert run.validated_rows(path, jobs, partial=True) == rows[:1]
    with pytest.raises(ValueError, match="Incomplete"):
        run.validated_rows(path, jobs)
    path.write_text(json.dumps(rows[0] | {"pcm": "different"}) + "\n")
    with pytest.raises(ValueError, match="scheduled"):
        run.validated_rows(path, jobs, partial=True)


def test_capture_failure_cannot_reassign_audio(tmp_path, monkeypatch):
    path = tmp_path / "inputs.jsonl"
    panel = [{"row": 1}]
    monkeypatch.setattr(capture, "INPUTS", path)
    path.write_text("".join(json.dumps({"key": f"1/{r}"}) + "\n" for r in data.REGIONS))
    assert len(capture.load_inputs(panel)) == 3
    with path.open("a") as out:
        out.write(json.dumps({"key": "1/usa"}) + "\n")
    with pytest.raises(ValueError, match="duplicated"):
        capture.load_inputs(panel)


def test_reproduce_blinded_results_without_model(tmp_path):
    panel = [{"row": 0, "group": "year", "speakers": {region: i for i, region in enumerate(data.REGIONS)}}]
    metadata = [{"prompt": "When was it built?", "reference": "1999"}]
    spec = data.read(data.PROTOCOL)
    inputs = {
        f"0/{r}": {"heard": "When was it built?", "cue": "test", "pcm_sha256": data.digest(r),
                  "pcm16_sha256": data.digest(r)}
        for r in data.REGIONS
    }
    rows = [
        {
            "key": k, "arm": arm, "source": "model", "request": "request",
            "tokens": 4, "capped": False, "reply": "1999." if arm == "anchored" else "1900.",
        } for k in inputs for arm in ARMS
    ]
    path = tmp_path / "trial.jsonl"
    report.save_trials(path, report.evidence(inputs, rows))
    trials = report.load_trials(path)
    graded, blind = report.score_trials(trials, panel, metadata, spec, ARMS)
    assert len(blind) == 2
    codes = {k: "C" if v[-1] == "1999." else "W" for k, v in blind.items()}
    spec["design"]["uncertainty"]["n"] = 100
    result = report.summary(trials, graded, ARMS, spec, codes)
    assert json.loads(json.dumps(result)) == result
    assert result["paired"]["anchored-guarded"]["first_hit"]["delta"] == 1.0
    assert result["arms"]["text"]["review_W"] == 3


def test_official_waveform_ids_are_complete_and_distinct():
    from policy_spoken_provenance import SOURCE, compare

    ids = data.read(SOURCE)["pcm16"]
    assert len(ids) == len(set(ids.values())) == 144
    assert set(ids) == {
        f"{row['row']}/{region}" for row in data.read(data.PANEL)["questions"] for region in data.REGIONS
    }
    assert compare(ids, ids) == {"same": 144, "misassigned": {}, "duplicates": []}
    wrong = compare({"x": "a", "y": "b"}, {"x": "b", "y": "b"})
    assert wrong == {"same": 1, "duplicates": [["x", "y"]], "misassigned": {"x": []}}
    with pytest.raises(ValueError, match="inventory"):
        compare(ids, {})


def test_dev_decision_seals_test_set_and_replays_archives(tmp_path, monkeypatch):
    spec = data.read(data.PROTOCOL)
    spec["design"]["uncertainty"]["n"] = 100
    choice, captured, source = (tmp_path / name for name in ("choice.json", "capture.json", "sources.json"))
    panel = [
        {"row": i, "question": data.digest(s), "split": s, "group": "year",
         "speakers": {r: 3 * i + j for j, r in enumerate(data.REGIONS)}}
        for i, s in enumerate(data.SPLITS)
    ]
    spec["selection"]["aliases"] = {}
    metadata = [{"prompt": f"When was example {i}?", "reference": str(1990 + i)} for i in range(2)]
    inputs = {
        f"{i}/{r}": {
            "heard": metadata[i]["prompt"], "cue": "", "pcm_sha256": data.digest(f"{i}/{r}"),
            "pcm16_sha256": data.digest(f"pcm16/{i}/{r}"),
            "requests": {a: {"prompt": f"prompt/{a}", "source": "model"} for a in ARMS},
        }
        for i in range(2) for r in data.REGIONS
    }
    data.write_new(captured, {"dataset": "synthetic"})
    data.write_new(source, {"pcm16": {k: t["pcm16_sha256"] for k, t in inputs.items()}})
    for module in (run, report):
        monkeypatch.setattr(module, "CHOICE", choice)
        monkeypatch.setattr(module, "BINDING", captured)
        monkeypatch.setattr(module, "RUNS", tmp_path)
    monkeypatch.setattr(report, "BASE", tmp_path)
    monkeypatch.setattr(report, "SOURCE", source)
    monkeypatch.setattr(report, "preflight", lambda scoring: spec)
    monkeypatch.setattr(report, "acquire", lambda *_: None)
    monkeypatch.setattr(report, "locked_panel", lambda *_: (panel, metadata))
    monkeypatch.setattr(report, "verify_inputs", lambda: inputs)
    with pytest.raises(FileNotFoundError):
        run.arms_for("test", spec)
    for i, split in enumerate(data.SPLITS):
        arms = run.arms_for(split, spec)
        if split == "test":
            assert arms == ["text", "guarded", "compact"]
        with (tmp_path / f"{split}.jsonl").open("w") as fp:
            for meta, _ in run.requests([panel[i]], inputs, arms):
                reply = metadata[i]["reference"] if meta["arm"] == "compact" else "1922"
                row = meta | {"reply": reply, "tokens": 3, "cached": 0, "capped": False}
                fp.write(json.dumps(row) + "\n")
        if split == "dev":
            report.run(split, "select")
        report.run(split, "mask")
        blind = data.read(tmp_path / f"{split}_blind.json")
        codes = {k: "C" if v[1] == v[3] else "W" for k, v in blind.items()}
        data.write_new(tmp_path / f"{split}_codes.json", codes)
        report.run(split, "archive")
        report.run(split, "verify")
    with (tmp_path / "dev.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="mismatched evidence"):
        run.arms_for("test", spec)


def test_no_changes_on_existing_language_or_format_lookup_controls():
    settings = Settings(reply_policy="guarded", use_prosody=True, use_reasoning=True)
    prompts = []
    for name in ("grounding_scope_cases", "grounding_scope_paraphrases"):
        groups = data.read(data.BASE.parent / f"{name}.json")
        prompts.extend(q for k, examples in groups.items() if k.endswith("current") for q in examples)
    assert len(prompts) == 54
    for text in prompts:
        cue = json.dumps(text, ensure_ascii=False) + " w1-w3 urgency=high evidence=good"
        before = prepare(settings, text, cue, "guarded")
        assert before == prepare(settings, text, cue, "anchored") == prepare(settings, text, cue, "compact")


def test_ledger_restores_exact_input_and_cold_output_bytes(monkeypatch):
    settings = Settings(reply_policy="guarded", use_prosody=True, use_reasoning=True)
    monkeypatch.setattr(settings, "affect_stream", lambda _: FakeStream())
    buf = io.BytesIO()
    sf.write(buf, np.zeros(8100, dtype=np.float32), 16000, format="WAV")
    captured = {
        k: capture.capture_one(settings, Recognizer(), FakeAnalyzer(), k, buf.getvalue())
        for k in [f"1/{r}" for r in data.REGIONS]
    }
    panel = [{"question": "hash", "row": 1}]
    rows = []
    for meta, job in run.requests(panel, captured, ARMS):
        row = run.spoken_reply(FakeClient(["Example"]), job, 56)
        rows.append(meta | row | {"seconds": 0.15})
    trials = report.evidence(captured, rows)
    headers = {k: [r["source_rate"], r["samples"], r["audio_sha256"]] for k, r in captured.items()}
    extras = [[r["prompt_tokens"], r["seconds"]] for r in rows]
    spec = data.read(data.PROTOCOL)["runtime"]["settings"]
    restored = ledger.restore_inputs(headers, trials, SimpleNamespace(**spec, planner=None, check=None, join_unspoken=False))
    assert json.dumps(restored) == json.dumps(captured)

    def replay():
        return ledger.restore_rows(run.requests(panel, restored, ARMS), trials, extras)

    stamp = data.digest("".join(json.dumps(r) + "\n" for r in rows))
    ledger.check_lines(replay(), stamp)
    extras[0][1] = 0.14
    with pytest.raises(ValueError, match="hash mismatch"):
        ledger.check_lines(replay(), stamp)
    trials["1/usa"]["arms"]["guarded"]["request"] = "changed"
    with pytest.raises(ValueError, match="reconstructed prompt"):
        list(replay())


def test_ledger_preserves_direct_and_empty_records():
    meta = {"key": "1/usa", "arm": "guarded", "request": "hash", "source": "silent"}
    trial = {**meta, "reply": "", "tokens": 0, "capped": False}
    trials = {"1/usa": {"arms": {"guarded": trial}}}
    jobs = [(meta, {"prompt": "", "direct": ""})]
    assert list(ledger.restore_rows(jobs, trials, [[None, 0.0]])) == [trial | {"cached": 0, "seconds": 0.0}]
    trial["reply"] = "unexpected"
    with pytest.raises(ValueError, match="direct response"):
        list(ledger.restore_rows(jobs, trials, [[None, 0.0]]))
