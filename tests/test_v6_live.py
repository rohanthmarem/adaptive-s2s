from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def test_measured_onset_uses_output_samples_and_refuses_missing_audio(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from types import SimpleNamespace

    from v6_live import measure

    log = tmp_path / "timing.json"
    path = log.with_suffix(".wav")
    summary = dict(
        events=[dict(type="endpoint", heard="what is that", t=1.0)],
        history=[dict(role="user", text="what is that", cue_suffix="evidence=good"),
                 dict(role="assistant", text="I see.")],
        timings=[dict(kind="affect", seconds=0.001)], endpoint_to_audio_s=[0.1],
    )
    llm = SimpleNamespace(streams=[dict(complete=True, first_token_s=0.08)])
    voice = SimpleNamespace(calls=[dict(style={"speed": 1.01})])
    signal = np.zeros(48000, np.float32)
    sf.write(path, signal, 24000)
    assert not measure(summary, log, llm, voice)["valid"]
    signal[30000:33000] = 0.25
    sf.write(path, signal, 24000)
    report = measure(summary, log, llm, voice)
    assert report["audio_after_endpoint_s"] == pytest.approx(0.25)
    assert report["valid"] and report["styles"] == 1
    summary["history"][-1]["text"] = "tone=angry"
    assert not measure(summary, log, llm, voice)["valid"]
