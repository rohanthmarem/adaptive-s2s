import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf


def test_asr_is_completed_before_loading_encoder(tmp_path):
    path = tmp_path / "clip.wav"
    sf.write(path, np.zeros(8000), 16000)
    code = """
import sys
from types import SimpleNamespace
from scripts import v6_recorded_note as note

class Heard(Exception):
    pass

def intercept(pcm, options):
    assert "torch" not in sys.modules
    assert "adaptive_s2s.affect_runtime" not in sys.modules
    assert pcm.shape == (8000,)
    raise Heard

note.transcribe = intercept
try:
    note.record(SimpleNamespace(audio=sys.argv[1],bounded_asr=True))
except Heard:
    pass
else:
    raise AssertionError("ASR never ran")
"""
    subprocess.run([sys.executable, "-c", code, str(path)], check=True, timeout=20)


@pytest.mark.parametrize("channels", [1, 2])
def test_prepared_speech_matches_original_downmix_and_rate(tmp_path, channels):
    import soxr

    from scripts.v6_recorded_note import prepare_audio

    samples = np.random.default_rng(31).normal(size=(8000, channels)).astype("float32")
    path = tmp_path / "input.wav"
    sf.write(path, samples, 8000, subtype="FLOAT")
    expected = soxr.resample(samples.mean(axis=1), 8000, 16000)
    np.testing.assert_array_equal(prepare_audio(path), expected)


def test_empty_input_does_not_load_voice_models(tmp_path):
    from scripts.v6_recorded_note import prepare_audio

    path = tmp_path / "empty.wav"
    sf.write(path, np.zeros(0), 16000)
    with pytest.raises(ValueError, match="nonempty"):
        prepare_audio(path)
