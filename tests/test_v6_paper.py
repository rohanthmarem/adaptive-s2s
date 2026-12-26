from pathlib import Path

import pytest
import torch


def test_excludes_ravdess_tuned_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import require_independent

    path = tmp_path / "seen.json"
    path.write_text('{"training":{"exclude_ravdess":false}}')
    with pytest.raises(ValueError, match="never trained"):
        require_independent({"model": "seen"}, path)
    assert require_independent({"pretraining": {"unique_hours": 120.0}}, path) == "conversation_pretraining"


def test_frame_probe_ignores_padding_before_averaging(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import Readout

    torch.manual_seed(42)
    reader = Readout(4).eval()
    x = torch.randn(1, 3, 4)
    expected = reader.out(reader.up(x[:, :2]).relu().mean(1))
    x[:, -1] = 200
    torch.testing.assert_close(reader(x, torch.tensor([[0.5, 0.5, 0.0]])), expected)
