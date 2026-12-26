import io
import sys
from pathlib import Path
from tarfile import TarInfo
from tarfile import open as open_tar

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_check_prompts import listening_pairs


def test_listening_pairs_hide_source_and_target_and_only_contain_the_target_span(tmp_path):
    path = tmp_path / "corpus.tar.gz"
    audio = np.zeros((441 * 12, 2), np.float32)
    audio[: 441 * 4, 1] = 0.6
    audio[441 * 6 :, 0] = -0.4
    wav = io.BytesIO()
    sf.write(wav, audio, 22050, format="WAV")
    with open_tar(path, "w:gz") as archive:
        item = TarInfo("WAV/ABC.wav")
        item.size = wav.tell()
        wav.seek(0)
        archive.addfile(item, wav)
    high = {"id": "b", "paired_id": "a", "key": "ABC/0", "text": "okay", "frames": [1, 4], "target": 1}
    low = {"id": "a", "paired_id": "b", "key": "ABC/1", "text": "okay", "frames": [6, 10], "target": 0}
    pairs = listening_pairs(path, tmp_path, [high, low])
    assert pairs == [{"text": "okay", "a": "clips/a.wav", "b": "clips/b.wav"}]
    for name, value, n in (("a", -0.2, 4), ("b", 0.3, 3)):
        clip, rate = sf.read(tmp_path / pairs[0][name])
        assert rate == 22050 and clip.shape == (441 * n,)
        np.testing.assert_allclose(clip, value, atol=1e-4)
    assert listening_pairs(tmp_path / "absent.gz", tmp_path, [low, high]) == pairs
    with pytest.raises(ValueError, match="Truncated"):
        listening_pairs(path, tmp_path, [high, low | {"frames": [7, 13]}])
    with pytest.raises(ValueError, match="Missing"):
        listening_pairs(path, tmp_path / "new", [high, low | {"key": "XYZ/1"}])
