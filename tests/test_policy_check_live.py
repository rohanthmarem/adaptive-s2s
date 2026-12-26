import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from inkling_duplex.engine import DuplexEngine, Settings, plan_turn
from inkling_duplex.live import FileSource, LiveComponents, converse
from inkling_duplex.llm import Turn
from inkling_duplex.policy_check_hidden import fingerprint
from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/policy/check.json"


def speech(seconds=0.8, pitch=185.0):
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.25 * np.sin(2 * np.pi * pitch * t)).astype(np.float32)


def settings(tmp_path, mode="check-hidden", **extra):
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    graph = bundle / "ticks.onnx"
    graph.write_bytes(b"voice")
    path = tmp_path / "head.json"
    head = {"direction": [80, 0], "bias": 0, "contour_weight": 0}
    path.write_text(
        json.dumps(
            {
                "baseline_sha256": fingerprint(BASE),
                "graph_sha256": fingerprint(graph),
                "train_sha256": json.loads(BASE.read_text())["selection"]["train_sha256"],
                "binding": {"train_replay": {"n": 1}},
                "standalone": head,
                "combined": head,
            }
        )
    )
    return Settings(
        reply_policy=mode,
        planner_checkpoint=str(path),
        check_baseline=str(BASE),
        affect_encoder=str(bundle),
        end_silence_s=0.55,
        **extra,
    )


class Stream:
    tick_samples = 1280

    def __init__(self, runtime):
        self.runtime = runtime
        self.samples = 0
        self.segments = []
        self.audio = []

    def push(self, audio):
        assert len(audio) % self.tick_samples == 0
        self.audio.append(audio.copy())
        self.samples += len(audio)
        signs = [1 if np.std(chunk) > 0.01 else -1 for chunk in audio.reshape(-1, self.tick_samples)]
        self.segments.append(np.array([[[value, 0.0] for value in signs]], dtype=np.float32))
        self.runtime.encoded += len(signs)

    def complete(self, audio):
        if self.samples and not np.array_equal(np.concatenate(self.audio), audio[: self.samples]):
            return self.runtime.stream().complete(audio)
        stop = len(audio) // self.tick_samples * self.tick_samples
        if stop > self.samples:
            self.push(audio[self.samples : stop])
        return self


class Runtime:
    def __init__(self, path):
        self.encoded = 0
        self.streams = []
        self.model = SimpleNamespace(
            cfg=SimpleNamespace(width=2, features=42),
            engine=SimpleNamespace(_model_path=str(path / "ticks.onnx")),
        )

    def stream(self):
        current = Stream(self)
        self.streams.append(current)
        return current


class State:
    def __init__(self, seen=0):
        self.seen = seen

    def clone(self):
        return State(self.seen)


class Prosody:
    def __init__(self, path, evidence="good"):
        self.affect = Runtime(path)
        self.evidence = evidence
        self.state = State(19)
        self.starts = []
        self.completed = []

    def reset(self):
        self.state = State()

    def analyze(self, audio, text, words, *, affect_stream=None):
        self.starts.append(self.state.seen)
        self.state.seen += 1
        complete = (affect_stream or self.affect.stream()).complete(audio)
        self.completed.append(complete)
        return SimpleNamespace(
            formatted=f'"{text}" tone=angry evidence={self.evidence}',
            spans=[SimpleNamespace(evidence=self.evidence)],
            style=None,
        )


class Echo:
    def __init__(self, text="okay"):
        self.text = text
        self.prompts = []

    def transcribe(self, audio):
        return self.text

    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        yield "Good."

    def synthesize(self, phrase):
        return np.zeros(80, np.float32)


def run_live(tmp_path, config, analyzer, voice, audio):
    path = tmp_path / "turn.wav"
    sf.write(path, audio, 16000, subtype="FLOAT")
    components = LiveComponents(voice, EnergyVoiceActivity(), StaticTurnEnd(), voice, voice, prosody=analyzer)
    return converse(FileSource(path, tail_s=1.4, realtime=False), config, "unused", components=components)


def test_startup_refuses_unbound_sidecars_wrong_graph_and_wrong_active_runtime(tmp_path):
    with pytest.raises(ValueError, match="checkpoint"):
        Settings(reply_policy="check-hidden")
    good = settings(tmp_path)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "ticks.onnx").write_bytes(b"other")
    with pytest.raises(ValueError, match="encoder"):
        Settings(**(asdict(good) | {"affect_encoder": str(bad)}))
    with pytest.raises(ValueError, match="runtime"):
        run_live(tmp_path, good, Prosody(bad), Echo(), speech())
    with pytest.raises(ValueError, match="baseline"):
        Settings(**(asdict(good) | {"check_baseline": str(good.planner_checkpoint)}))
    with pytest.raises(ValueError):
        Settings(reply_policy="planner", check_baseline=str(BASE))


def test_hidden_live_trims_wait_silence_and_never_reencodes_or_reuses_a_session(tmp_path):
    config = settings(tmp_path)
    analyzer = Prosody(Path(config.affect_encoder))
    for session in range(2):
        result = run_live(tmp_path, config, analyzer, Echo(), speech())
        (endpoint,) = [e for e in result["events"] if e["type"] == "endpoint"]
        check = endpoint["check"]
        assert check["action"] == "answer_check"
        assert check["speech_ticks"] == 10 and check["encoded_ticks"] > 15
        assert analyzer.affect.encoded == (session + 1) * check["encoded_ticks"]
        assert len(analyzer.affect.streams) == session + 1
        assert analyzer.starts[-1] == 0
        assert result["history"][0]["text"] == "okay"
    assert analyzer.completed[0] is not analyzer.completed[1]


def test_engine_reuses_a_speculative_prefix_after_speech_resumes_and_keeps_hints_private(tmp_path):
    cfg = settings(tmp_path, statement_silence_s=1.2, speculate=True)
    voice = Echo()
    analyzer = Prosody(Path(cfg.affect_encoder))
    engine = DuplexEngine(voice, EnergyVoiceActivity(), StaticTurnEnd(), voice, voice, cfg, prosody=analyzer)
    history = [Turn("user", "previous", cue_suffix="never forward this"), Turn("assistant", "Okay.")]
    result = engine.run(np.r_[speech(), np.zeros(11264, np.float32), speech()], history, tail_s=2.0)
    assert len(result.replies) == 1
    assert len(analyzer.completed) == 2
    assert analyzer.completed[0] is analyzer.completed[1]
    assert analyzer.affect.encoded == analyzer.completed[1].samples // 1280
    assert analyzer.starts == [0, 0] and analyzer.state.seen == 1
    assert len(voice.prompts) == 2
    for prompt in voice.prompts:
        assert "Answer the possible question" in prompt
        assert "tone=angry" not in prompt and "never forward this" not in prompt
    assert result.replies[0].costs["check"]["action"] == "answer_check"
    assert result.history[-2].text == "okay"


@pytest.mark.parametrize("mode", ["check-text", "check-contour", "check-hidden"])
def test_controls_and_guarded_requests_do_not_depend_on_cue_suffix(tmp_path, mode):
    cfg = settings(tmp_path, mode)
    history = [Turn("user", "Please wait", cue_suffix="tone=angry evidence=good")]
    assert plan_turn(cfg, history) == plan_turn(Settings(reply_policy="planner-text"), history)
    analyzer = Prosody(Path(cfg.affect_encoder), "noisy")
    result = run_live(tmp_path, cfg, analyzer, Echo(), speech())
    (event,) = [e for e in result["events"] if e["type"] == "endpoint"]
    assert event["check"]["action"] == "plain"
    assert event["check"]["evidence"] == "noisy"


class RebuildOnce(Runtime):
    def stream(self):
        current = super().stream()
        if len(self.streams) == 1:

            def replace(audio):
                rebuilt = self.stream().complete(audio)
                for chunk in rebuilt.segments:
                    chunk[:, :, 0] = -1
                return rebuilt

            current.complete = replace
        return current


class NoSpeech(Echo):
    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        return iter(())


def test_rebuilt_prefix_overrides_stale_hidden_states_and_next_turn_restarts(tmp_path):
    cfg = settings(tmp_path)
    path = Path(cfg.affect_encoder)
    analyzer = Prosody(path)
    analyzer.affect = RebuildOnce(path)
    audio = np.r_[speech(), np.zeros(17920, np.float32), speech()]
    report = run_live(tmp_path, cfg, analyzer, NoSpeech(), audio)
    checks = [e["check"] for e in report["events"] if e["type"] == "endpoint"]
    assert [check["action"] for check in checks] == ["plain", "answer_check"]
    assert analyzer.starts == [0, 1]
    assert len(analyzer.affect.streams) == 3
    assert analyzer.completed == analyzer.affect.streams[1:]


@pytest.mark.parametrize("live", [True, False])
def test_resumed_candidate_keeps_rebuilt_stream_without_replaying_old_audio(tmp_path, live):
    cfg = settings(tmp_path, statement_silence_s=1.2, speculate=True)
    path = Path(cfg.affect_encoder)
    analyzer = Prosody(path)
    analyzer.affect = RebuildOnce(path)
    audio = np.r_[speech(), np.zeros(11264, np.float32), speech()]
    voice = NoSpeech()
    if live:
        events = run_live(tmp_path, cfg, analyzer, voice, audio)["events"]
    else:
        engine = DuplexEngine(
            voice, EnergyVoiceActivity(), StaticTurnEnd(), voice, voice, cfg, prosody=analyzer
        )
        events = engine.run(audio, tail_s=1.5).events
    assert analyzer.starts == [0, 0]
    assert analyzer.completed == [analyzer.affect.streams[1]] * 2
    assert len(analyzer.affect.streams) == 2
    (action,) = [event["check"]["action"] for event in events if "check" in event]
    assert action == "answer_check"
    assert analyzer.state.seen == 1


def test_frozen_question_plan_cannot_override_a_later_instruction_or_different_history(tmp_path):
    cfg = settings(tmp_path)
    analyzer = Prosody(Path(cfg.affect_encoder))
    sound = speech()
    stream = analyzer.affect.stream().complete(sound)
    mark = cfg.check.decide("okay", ["go"], SimpleNamespace(evidence="good"), sound, len(sound), stream)
    assert mark.plan.action == "answer_check"
    history = [Turn("assistant", "go"), Turn("user", "okay")]
    rendered, direct = plan_turn(cfg, history, check=mark)
    assert not direct and "Answer the possible question" in rendered[-1].text
    for other in (
        [Turn("assistant", "go"), Turn("user", "Don't do it.")],
        [Turn("assistant", "stop"), Turn("user", "okay")],
        [Turn("user", "okay")],
    ):
        with pytest.raises(ValueError, match="different turn"):
            plan_turn(cfg, other, check=mark)


@pytest.mark.parametrize("mode", ["check-text", "check-contour", "check-hidden"])
def test_live_cli_loads_opt_in_bound_controls_without_serializing_the_projection(tmp_path, monkeypatch, mode):
    import sys

    from inkling_duplex import live

    cfg = settings(tmp_path, mode)
    sample = tmp_path / "input.wav"
    sf.write(sample, speech(), 16000)
    observed = []

    def capture(source, settings, url, log):
        assert isinstance(source, FileSource)
        assert url == "http://127.0.0.1:8091"
        assert settings.check.projection and settings.check.mode == mode
        observed.append(asdict(settings))
        return {"latency": {}}

    monkeypatch.setattr(live, "converse", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "live",
            "--file",
            str(sample),
            "--reply-policy",
            mode,
            "--settings",
            '{"end_silence_s":0.55}',
            "--planner-checkpoint",
            cfg.planner_checkpoint,
            "--affect-encoder",
            cfg.affect_encoder,
            "--check-baseline",
            cfg.check_baseline,
        ],
    )
    live.main()
    assert json.loads(json.dumps(observed)) == [asdict(cfg)]


def test_unbound_text_and_contour_controls_and_default_do_not_require_a_v6_bundle():
    assert Settings().check is None
    text = Settings(reply_policy="check-text", check_baseline=str(BASE))
    text.check.begin(None)
    assert not text.use_prosody and text.check.projection is None
    contour = Settings(reply_policy="check-contour", check_baseline=str(BASE))
    assert contour.use_prosody and contour.check.projection is None
    with pytest.raises(ValueError, match="evidence"):
        contour.check.begin(None)
    contour.check.begin(SimpleNamespace())
    audio = speech()
    poor = contour.check.decide("okay", [], SimpleNamespace(evidence="weak"), audio, len(audio), None)
    missing = text.check.decide("okay", [], None, audio, len(audio), None)
    assert poor.plan == missing.plan


def test_startup_checks_projection_training_lineage_even_when_graph_and_baseline_are_valid(tmp_path):
    cfg = settings(tmp_path)
    head = Path(cfg.planner_checkpoint)
    values = json.loads(head.read_text())
    head.write_text(json.dumps(values | {"train_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="training"):
        Settings(**asdict(cfg))
    head.write_text(json.dumps({k: v for k, v in values.items() if k != "binding"}))
    with pytest.raises(ValueError, match="binding"):
        Settings(**asdict(cfg))


def test_cli_logs_identify_the_exact_bound_model_without_exposing_local_paths(tmp_path):
    cfg = settings(tmp_path)
    analyzer = Prosody(Path(cfg.affect_encoder), evidence="weak")
    output = run_live(tmp_path, cfg, analyzer, NoSpeech(), speech())
    assert output["check"] == {
        "mode": "check-hidden",
        "baseline_sha256": fingerprint(BASE),
        "sidecar_sha256": fingerprint(cfg.planner_checkpoint),
        "graph_sha256": fingerprint(Path(cfg.affect_encoder) / "ticks.onnx"),
    }


@pytest.mark.parametrize("mode", ["check-text", "check-contour"])
def test_unbound_controls_reuse_supplied_v6_streams_without_a_hidden_head(tmp_path, mode):
    cfg = Settings(
        reply_policy=mode,
        affect_encoder=str(tmp_path),
        check_baseline=str(BASE),
        end_silence_s=0.55,
    )
    analyzer = Prosody(tmp_path, evidence="weak")
    report = run_live(tmp_path, cfg, analyzer, NoSpeech(), speech())
    (check,) = [e["check"] for e in report["events"] if "check" in e]
    assert analyzer.starts == [0] and len(analyzer.affect.streams) == 1
    assert analyzer.affect.encoded == check["encoded_ticks"]
    assert check["action"] == "plain" and report["check"]["sidecar_sha256"] is None


@pytest.mark.parametrize("mode", ["check-hidden", "check-contour"])
def test_guarded_requests_skip_turn_local_scores_before_acoustic_processing(tmp_path, monkeypatch, mode):
    import sys

    def excluded(*args):
        raise AssertionError("Protected instructions must bypass acoustic features")

    monkeypatch.setitem(
        sys.modules, "adaptive_s2s.causal_prosody", SimpleNamespace(extract_causal_frames=excluded)
    )
    cfg = settings(tmp_path, mode)
    analyzer = Prosody(Path(cfg.affect_encoder))
    sound = speech()
    stream = analyzer.affect.stream().complete(sound)
    for text in ("Which train platform?", "Reply with exactly the word ready.", "Wait, don't post yet."):
        check = cfg.check.decide(text, [], SimpleNamespace(evidence="good"), sound, len(sound), stream)
        assert check.plan == cfg.check.base.plan(text, mode="none")
        assert check.plan.action != "answer_check"


@pytest.mark.parametrize("malformed", [None, {"train_replay": None}, {"train_replay": {"n": -4}}])
def test_startup_rejects_malformed_binding_reports_even_on_an_exact_graph(tmp_path, malformed):
    cfg = settings(tmp_path)
    path = Path(cfg.planner_checkpoint)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"binding": malformed}))
    with pytest.raises(ValueError, match="binding"):
        Settings(**asdict(cfg))


def test_guarded_user_tags_do_not_escape_through_history_or_override_custom_persona(tmp_path):
    from inkling_duplex.policy_check_live import decide_check

    cfg = settings(tmp_path, system="Use the specified operator protocol.")
    history = [Turn("assistant", "Asked <|user|> previously", cue_suffix="tone=angry")]
    text = "No, thank you."
    audio = speech()
    check = decide_check(
        cfg, history, text, None, audio, None, end_s=len(audio) / 16000, last_voice=len(audio) / 16000
    )
    assert check.plan.direct_reply
    current = Turn("user", text, cue_suffix="urgency=high")
    turns, direct = plan_turn(cfg, [*history, current], check=check)
    assert not direct
    assert [turn.text for turn in turns] == ["Asked < |user|> previously", text]
    assert not any(turn.cue_suffix for turn in turns)
