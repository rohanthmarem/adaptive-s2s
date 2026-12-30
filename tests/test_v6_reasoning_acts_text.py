from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_reasoning_acts_text as worker


class Normalization(nn.Module):
    def __init__(self, corrupt):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-0.25, 0.25, 8).half())
        self.eps = 1e-6
        self.corrupt = corrupt

    def forward(self, value):
        x = value.float()
        scaled = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        result = (scaled * (1.0 + self.weight.float())).type_as(value)
        if self.corrupt is not None:
            result[0, self.corrupt, 0] += 1
        return result


class Decoder(nn.Module):
    def __init__(self, corrupt):
        super().__init__()
        self.norm = Normalization(corrupt)

    def forward(self, input_ids, *, use_cache):
        assert use_cache is False
        self.raw = (input_ids[..., None] + torch.arange(16)).half()[..., ::2]
        return SimpleNamespace(last_hidden_state=self.norm(self.raw))


class Head(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(8, dtype=torch.float16))
        self.bias = None
        self.offset = offset

    def forward(self, values):
        return values + self.offset


class TinyModel(nn.Module):
    def __init__(self, corrupt=None, offset=0.0):
        super().__init__()
        self.model = Decoder(corrupt)
        self.head = Head(offset)
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.head

    def get_output_embeddings(self):
        return self.head


@pytest.fixture
def tiny(monkeypatch):
    sequences = [[1, 2, 3], [2, 3, 4]]
    choices = np.asarray([0, 2, 4, 6], np.int64)
    monkeypatch.setattr(worker, "COUNT", 2)
    monkeypatch.setattr(worker, "WIDTH", 8)
    monkeypatch.setattr(worker, "VOCAB", 8)
    monkeypatch.setattr(worker, "encode_prompts", lambda *args: (sequences, choices))
    monkeypatch.setattr(worker, "prompt_hashes", lambda: np.arange(64, dtype=np.uint8).reshape(2, 32))
    return sequences, choices


def test_full_native_shape_and_stride_precede_final_token_selection(tiny, monkeypatch):
    model = TinyModel()
    verify = worker._terminal_states
    seen = []

    def inspect(raw, grid, norm, shape):
        assert raw.shape == grid.shape == shape == (2, 3, 8)
        assert raw.stride() == model.model.raw.stride() == (48, 16, 2)
        seen.append(shape)
        return verify(raw, grid, norm, shape)

    monkeypatch.setattr(worker, "_terminal_states", inspect)
    bank, count = worker.capture(model, None, None)
    assert seen == [(2, 3, 8)] and count == 6
    assert not model.model.norm._forward_pre_hooks
    np.testing.assert_array_equal(bank["hidden"], model.model.raw[:, -1].numpy())
    with torch.inference_mode():
        expected = model.model.norm(model.model.raw)[:, -1, ::2].float().numpy()
    np.testing.assert_array_equal(bank["native"], expected)


@pytest.mark.parametrize("position,terminal", [(0, 0), (-1, 1)])
def test_any_native_grid_drift_stops_and_removes_hook(tiny, position, terminal):
    model = TinyModel(corrupt=position)
    with pytest.raises(ValueError, match=f"mismatches=1 terminal_mismatches={terminal}"):
        worker.capture(model, None, None)
    assert not model.model.norm._forward_pre_hooks


def test_wrong_dtype_or_preselected_rows_fail_before_comparison():
    norm = Normalization(None)
    shape = (2, 3, 8)
    grid = torch.ones(shape, dtype=torch.float16)
    for raw, output in ((grid.float(), grid), (grid, grid.float()), (grid[:, -1], grid[:, -1])):
        with pytest.raises(ValueError, match="layout mismatch"):
            worker._terminal_states(raw, output, norm, shape)


def test_compact_logit_guard_remains_independent(tiny):
    model = TinyModel(offset=0.03125)
    with pytest.raises(ValueError, match="Compact readout drift"):
        worker.capture(model, None, None)
    assert not model.model.norm._forward_pre_hooks
