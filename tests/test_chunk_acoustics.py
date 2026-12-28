from dataclasses import replace

import pytest
import torch

from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import Geometry, OfflineContext, convert, merge


@pytest.fixture()
def wave_model():
    torch.manual_seed(51283)
    shape = Geometry(width=24, heads=3, prefix=2, history=3, groups=4, kernel=5, rank=4)
    return WaveContext(CausalSpeechStem(), merge(convert(OfflineContext(shape)))).eval()


def test_complete_stream_is_a_prefix_of_bulk_before_and_after_cache_rollover(wave_model):
    x = torch.randn(2, 1280 * 9) * 0.01
    with torch.inference_mode():
        all_states = wave_model(x, torch.tensor([9, 7]))
        assert all_states.shape == (2, 36, 24)
        assert torch.count_nonzero(all_states[1, 28:]) == 0
        current = None
        for i, chunk in enumerate(x[:, : 7 * 1280].split(1280, 1)):
            values, current = wave_model.step(chunk, current)
            assert values.shape == (2, 4, 24)
            torch.testing.assert_close(
                values, all_states[:, i * 4 : (i + 1) * 4], rtol=4e-5, atol=4e-5
            )
            torch.testing.assert_close(current.waveform, chunk[:, -80:])
        assert current.waveform.untyped_storage().nbytes() == 2 * 80 * 4
        with pytest.raises(ValueError):
            wave_model.step(chunk, replace(current, waveform=current.waveform[:, :20]))
        again, _ = wave_model.step(x[:, :1280])
        torch.testing.assert_close(again, all_states[:, :4], rtol=4e-5, atol=4e-5)


@pytest.mark.parametrize("dims", [(1280,), (2, 320), (1, 0), (2, 1281), (2, 1280, 1)])
def test_bulk_never_silently_pads_an_incomplete_tick(dims, wave_model):
    with pytest.raises(ValueError):
        wave_model(torch.zeros(*dims))


def test_step_rejects_two_ticks_and_malformed_counts(wave_model):
    x = torch.randn(1, 2560)
    with pytest.raises(ValueError):
        wave_model.step(x)
    with pytest.raises(ValueError):
        wave_model(x, torch.tensor([1.5]))
    with pytest.raises(ValueError):
        wave_model(x, torch.tensor([3]))
    with pytest.raises(ValueError):
        wave_model(x, torch.tensor([-1]))


def test_uses_frozen_stem_and_excludes_the_discarded_projection(wave_model):
    assert not any(v.requires_grad for v in wave_model.parameters())
    assert not any(k.startswith("stem.projection.") for k in wave_model.state_dict())
