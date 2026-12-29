import hashlib
import json

import numpy as np
import pytest
import torch

from inkling_duplex.affect_tokens import AffectTokens
from scripts import v6_native_seed as replay
from scripts import v6_reply_reduction as original


def test_exact_model_and_generator_state(tmp_path):
    before = torch.random.get_rng_state().clone()
    out = tmp_path / "evidence"
    stamp = replay.capture(out)
    assert torch.equal(torch.random.get_rng_state(), before)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(291205)
        table = AffectTokens(1024, 0.03125)
    assert stamp["initial"] == original.model_hash(table)
    assert stamp["seed"] == 291205
    assert stamp["torch"] == torch.__version__
    assert json.loads((out / "seed.json").read_bytes()) == stamp
    path = out / "codes.npy"
    assert stamp["checksum"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(np.load(path, allow_pickle=False), table.codes.detach().numpy())
    with pytest.raises(FileExistsError):
        replay.capture(out)
