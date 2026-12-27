import hashlib

import pytest
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("adapt", [0, 16])
def test_readout_graph_reuses_existing_weights_for_every_window(tmp_path, adapt):
    from adaptive_s2s.window_readout import WindowReadout
    from scripts.v6_pool_graph import export

    torch.manual_seed(126)
    model = StreamingAffect(
        EncoderConfig(width=32, heads=4, layers=1, pool_width=adapt)
    )
    runtime = AffectRuntime(
        model,
        {
            "temperature": 0.8,
            "listener_weight": 0.77,
            "bias": [k / 10 for k in range(8)],
        },
    )
    tag = hashlib.sha256(b"parent-readout").hexdigest()
    path = tmp_path / "recent.onnx"
    export(runtime, path, tag)
    view = WindowReadout(runtime, path, tag)
    assert path.stat().st_size < 100_000
    with torch.no_grad():
        for size in range(1, 17):
            x = torch.randn(1, size, 32)
            expected = runtime.predict(x)
            actual = view.predict(x)
            assert actual["probs"] == pytest.approx(expected["probs"], abs=2e-6)
            assert actual["valence"] == pytest.approx(expected["valence"], abs=2e-6)
        with pytest.raises(ValueError):
            view.predict(torch.randn(1, 17, 32))
        with pytest.raises(ValueError):
            WindowReadout(runtime, path, "a" * 64)
