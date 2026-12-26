import json
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex import live
from inkling_duplex.engine import Settings, plan_turn
from inkling_duplex.llm import Turn
from inkling_duplex.speech import VAD_FRAME, EnergyVoiceActivity, StaticTurnEnd

CASES = Path("experiments/policy/grounding_cases.json")
MODES = ("guarded", "policy", "planner", "planner-text", "check-text")


@pytest.mark.parametrize("mode", MODES)
def test_actual_legacy_public_false_refusals_and_instruction_controls(mode):
    previous = Settings(reply_policy=mode)
    active = Settings(reply_policy=mode, use_grounding=True)
    resets = set()
    for key, question, *_, public in json.loads(CASES.read_text())["audit"]:
        current = Turn("user", public, f'"{public}" urgency=high evidence=good')
        if plan_turn(previous, [current])[1]:
            resets.add(key)
        messages, direct = plan_turn(active, [current])
        assert not direct and public in messages[-1].rendered_text
        if mode != "guarded":
            assert not messages[-1].cue_suffix
        for prefix in (
            "Repeat exactly",
            "Hold off on",
            "Don't answer",
            "Please translate",
            "I confirm",
        ):
            command = Turn("user", f"{prefix} {question}")
            assert plan_turn(previous, [command]) == plan_turn(active, [command])
    assert resets == {"deployment", "devbox", "time_offset"}


@pytest.mark.parametrize("flag", ["--use-grounding", "--no-use-grounding"])
def test_live_boolean_overrides_configuration(monkeypatch, flag):
    enabled = flag == "--use-grounding"
    seen = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["live", "--settings", json.dumps({"use_grounding": not enabled}), flag],
    )
    monkeypatch.setattr(
        live,
        "converse",
        lambda src, cfg, url, log: {"latency": seen.append(cfg.use_grounding)},
    )
    live.main()
    assert seen == [enabled]


class TwoTurns:
    def __init__(self):
        self.frames = self
        self.pending = queue.Queue()
        self.delivered = 0

    def get(self, timeout):
        if time.monotonic() > self.deadline:
            raise AssertionError("Missing reply")
        return self.pending.get(timeout=timeout)

    def speak(self):
        for frame in [0.3] * 10 + [0.0] * 14:
            self.pending.put(np.full(VAD_FRAME, frame, dtype=np.float32))

    def start(self, player, recorder):
        self.deadline = time.monotonic() + 3
        enqueue = player.enqueue

        def next_turn(audio, text):
            enqueue(audio, text)
            player.pull(len(audio))
            self.delivered += 1
            if self.delivered == 1:
                self.speak()
            else:
                self.pending.put(None)

        player.enqueue = next_turn
        self.speak()


class Stub:
    def __init__(self, from_user):
        fact = "The booking reference is Q9DP82."
        self.transcripts = iter(
            [
                fact if from_user else "I have a reservation.",
                "What's my booking reference?",
            ]
        )
        self.responses = iter(["Okay." if from_user else fact, "Delegated."])
        self.calls = 0

    def transcribe(self, audio):
        return next(self.transcripts)

    def synthesize(self, phrase):
        return np.zeros(128, np.float32)

    def stream(self, prompt, stats):
        self.calls += 1
        yield next(self.responses)


@pytest.mark.parametrize("from_user", [True, False])
def test_live_grounding_uses_only_committed_user_support_and_releases_correct_trace(
    from_user,
):
    stub = Stub(from_user)
    components = live.LiveComponents(stub, EnergyVoiceActivity(), StaticTurnEnd(), stub, stub)
    config = Settings(reply_policy="check-text", use_grounding=True, speculate=False)
    result = live.converse(TwoTurns(), config, "unused", components=components)
    endpoints = [e for e in result["events"] if e["type"] == "endpoint"]
    first, second = endpoints
    assert first["decision"] == {"source": "model"}
    assert [turn["role"] for turn in result["history"]] == ["user", "assistant"] * 2
    if from_user:
        assert second["decision"] == {"source": "model"}
        assert stub.calls == 2
        assert result["history"][-1]["text"] == "Delegated."
    else:
        assert second["decision"] == {"source": "grounding", "action": "unknown"}
        assert stub.calls == 1
        assert result["history"][-1]["text"] == "I can't verify that detail here."
