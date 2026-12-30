import numpy as np
import pytest
import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_perceived_voice_pool as pool


@pytest.mark.parametrize("split", ["cremad", "ravdess", "italian", "train", "", "all"])
def test_lock_before_development(monkeypatch, tmp_path, split):
    monkeypatch.setattr(pool, "FIT", tmp_path / "missing")
    with pytest.raises(ValueError):
        pool.require(split, True)


def test_freeze_at_each_boundary(tmp_path, monkeypatch):
    for name in ["INPUTS", "PRED", "FIT"]:
        monkeypatch.setattr(pool, name, tmp_path / name)
    pool.require(pool.DEV, True)
    pool.INPUTS.touch()
    pool.require(pool.DEV, False)
    with pytest.raises(ValueError):
        pool.require(pool.DEV, True)
    pool.FIT.touch()
    monkeypatch.setattr(pool, "committed", lambda _: {"models": pool.PLAN["views"]})
    pool.require("cremad", True)
    pool.PRED.touch()
    pool.require("cremad", False)
    with pytest.raises(ValueError):
        pool.require("cremad", True)


def network():
    torch.manual_seed(111)
    cfg = wave.Geometry(
        stem=512,
        width=12,
        heads=3,
        groups=3,
        kernel=8,
        distance=16,
        buckets=12,
        rank=3,
        taps=(1, 2, 3, 4),
    )
    teacher = wave.GatedContext(cfg).eval().requires_grad_(False)
    models = {}
    for i, arm in enumerate(pool.ARMS):
        model = wave.convert(teacher)
        with torch.no_grad():
            for block in model.blocks[2:]:
                for k, p in block.named_parameters():
                    if k.endswith("up.weight"):
                        p.fill_(0.001 * (i + 1))
        models[arm] = wave.merge(model)
    lo, tails = pool.divide(models, 2)
    return models, lo, tails


def audio():
    ticks = np.array([4, 1, 2, 7, 6, 1, 3, 2, 1], dtype=np.int64)
    frames = (
        np.random.default_rng(823)
        .normal(size=(ticks.sum() * 4, 512))
        .astype(np.float16)
    )
    return frames, ticks


@torch.inference_mode()
def test_valid_frames_input_order_and_shared_lower_stack():
    models, low, tails = network()
    frames, ticks = audio()
    calls = []
    low.register_forward_hook(lambda _, x, y: calls.append(len(x[0])))
    result = pool.encode(low, tails, frames, ticks)
    assert len(calls) == 2 and sum(calls) == len(ticks)
    assert set(result) == {
        "wf8",
        "wf16",
        "contrast20",
        "contrast24",
        "assigned24",
        "individual24",
        "scrambled24",
    }
    for key, net in models.items():
        for i, part in enumerate(pool.audio.sequences(frames, ticks)):
            values = net(torch.from_numpy(part).float()[None])
            for tap, state in zip(
                ("wf8", "wf16", key + "20", key + "24"), values, strict=True
            ):
                if tap not in result:
                    continue
                frames_for_pool = state[0]
                if tap in pool.HIGH:
                    frames_for_pool = frames_for_pool / torch.linalg.vector_norm(
                        frames_for_pool, dim=-1, keepdim=True
                    )
                want = pool.audio.src.features.pool(
                    frames_for_pool.numpy(), ticks[i : i + 1] * 4
                )
                np.testing.assert_allclose(
                    result[tap][i], want[0], atol=2e-5, rtol=1e-5
                )
    assert not np.array_equal(result["contrast24"], result["assigned24"])


@pytest.mark.parametrize(
    "issue",
    ["extra", "missing", "changed", "suffix", "base", "empty", "corrupt", "length"],
)
def test_fail_closed(issue):
    models, low, tails = network()
    frames, ticks = audio()
    if issue == "extra":
        models["pilot"] = models["contrast"]
    if issue == "missing":
        models.pop("assigned")
    if issue == "changed":
        with torch.no_grad():
            for p in models["individual"].blocks[0].parameters():
                p.add_(0.002)
    if issue == "suffix":
        tails.pop("contrast")
    if issue == "base":
        low.causal = False
    if issue == "empty":
        ticks = ticks[:0]
        frames = frames[:0]
    if issue == "corrupt":
        frames[2, 1] = np.nan
    if issue == "length":
        ticks[0] += 1
    with pytest.raises(ValueError):
        if issue in ("extra", "missing", "changed"):
            pool.divide(models, 2)
        else:
            pool.encode(low, tails, frames, ticks)


@pytest.mark.parametrize("issue", ["width", "rows", "nan", "extra", "missing", "dtype"])
def test_exact_storage_schema(issue):
    values = {key: np.zeros((3, 2048), np.float32) for key in pool.ACOUSTIC}
    pool.validate(values, 3)
    if issue == "width":
        values["contrast24"] = values["contrast24"][:, :1200]
    if issue == "rows":
        values["contrast20"] = values["contrast20"][:-1]
    if issue == "nan":
        values["assigned24"][0, 1] = np.nan
    if issue == "extra":
        values["junk"] = values["contrast24"]
    if issue == "missing":
        values.pop("wf16")
    if issue == "dtype":
        values["wf8"] = values["wf8"].astype(np.float64)
    with pytest.raises(ValueError):
        pool.validate(values, 3)


def test_registered_order_and_prior_controls():
    assert pool.protocol()["views"]["contrast"] == [
        "small",
        "wide_delta",
        "wf12",
        "wf16",
        "contrast24",
    ]
    assert pool.PLAN["views"]["late"] == pool.prior.PLAN["views"]["late"]
    assert pool.PLAN["views"]["previous"][-1] == "pair24"
    assert set(pool.WIDTHS) == set().union(*pool.PLAN["views"].values())


def test_irregular_last_block_resume_and_partial_file_rejection(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(pool, "ROOT", tmp_path)
    for key in ("PRED", "FIT", "INPUTS"):
        monkeypatch.setattr(pool, key, tmp_path / key)
    monkeypatch.setattr(pool, "provenance", lambda split: {"split": split})
    rows = [f"row{i}" for i in range(67)]
    ticks = np.ones(67, dtype=np.int64)
    reads = []

    def signals(i, j):
        reads.append((i, j))
        return np.arange(i, j, dtype=np.float32)

    monkeypatch.setattr(
        pool.prior, "recordings", lambda split: nullcontext([(rows, ticks, signals)])
    )
    monkeypatch.setattr(pool, "network", lambda: (None, None, None))
    monkeypatch.setattr(pool.audio, "convolve", lambda x, *_: x)
    monkeypatch.setattr(
        pool,
        "encode",
        lambda low, tails, x, t: {
            k: np.tile(x[:, None], (1, 2048)) for k in pool.ACOUSTIC
        },
    )
    before = pool.collect(pool.DEV, True)
    assert reads == [(0, 64), (64, 67)]
    assert len(before[1]["parts"]) == 2
    assert before[0] is None
    loaded, _ = pool.collect(pool.DEV, False)
    np.testing.assert_array_equal(loaded["wf16"][:, 0], np.arange(67))
    monkeypatch.setattr(
        pool, "network", lambda: pytest.fail("Unexpected recomputation")
    )
    assert pool.collect(pool.DEV, True)[1] == before[1]
    assert pool.collect(pool.DEV, False)[1] == before[1]
    assert len(reads) == 2
    rows.reverse()
    with pytest.raises(ValueError):
        pool.collect(pool.DEV, True)
    rows.reverse()
    path = tmp_path / pool.DEV / "00064" / "block.npz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        pool.collect(pool.DEV, True)
    assert len(reads) == 2


def test_crash_before_publishing_an_entire_block(tmp_path, monkeypatch):
    target = tmp_path / "00000"
    payload = {k: np.zeros((1, 2048), np.float32) for k in pool.ACOUSTIC}
    marker = {"ticks": [2]}
    save = pool.save

    def interrupt(path, meta, values):
        save(path, meta, values)
        raise RuntimeError("power loss")

    monkeypatch.setattr(pool, "save", interrupt)
    with pytest.raises(RuntimeError, match="power loss"):
        pool.publish(target, marker, payload)
    assert not target.exists()
    monkeypatch.setattr(pool, "save", save)
    pool.publish(target, marker, payload)
    frozen = pool.audio.block(target / "block.npz", marker, False)
    for k, value in payload.items():
        np.testing.assert_array_equal(value, frozen[k])
    with pytest.raises((FileExistsError, ValueError)):
        pool.publish(target, marker, payload)


@pytest.mark.parametrize(
    "issue",
    ["rows", "order", "low", "unfrozen", "changed", "omitted", "corrupt_value", "type"],
)
def test_reject_partial_or_misaligned_ancestor_bank(issue):
    rows = 3
    prior = {
        key: np.full((rows, pool.WIDTHS[key]), i, np.float32)
        for i, key in enumerate(pool.REUSED)
    }
    added = {
        key: prior.get(key, np.zeros((rows, 2048), np.float32)).copy()
        for key in pool.ACOUSTIC
    }
    prior["wf8"][:, 0] = added["wf8"][:, 0] = np.arange(rows)
    anchor = {
        "rows": rows,
        "hashes": {k: pool.audio.src.array_hash(v) for k, v in prior.items()},
    }
    expected = pool.join(prior, anchor, added, rows)
    assert set(expected) == set(pool.WIDTHS)
    for key in pool.REUSED:
        np.testing.assert_array_equal(expected[key], prior[key])
    if issue == "order":
        added["wf8"] = added["wf8"][::-1].copy()
    if issue == "rows":
        anchor["rows"] += 1
    if issue == "low":
        added["wf16"][0, 5] += 2
    if issue == "unfrozen":
        del anchor["hashes"]["wf12"]
    if issue == "changed":
        prior["pair24"][0, 10] += 1
    if issue == "omitted":
        del prior["pair24"]
    if issue == "corrupt_value":
        added["scrambled24"][1, 22] = np.inf
    if issue == "type":
        prior["small"] = prior["small"].astype(np.float16)
    with pytest.raises(ValueError):
        pool.join(prior, anchor, added, rows)
