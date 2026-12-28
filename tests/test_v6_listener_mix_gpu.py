import copy
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_listener_mix as run
from scripts import v6_listener_mix_data as data
from scripts import v6_listener_mix_gpu as gpu
from scripts import v6_listener_mix_schedule as mix


def example():
    config = copy.deepcopy(data.CONFIG)
    config.update(
        epoch=36,
        maximum_steps=6,
        development_count=36,
        old={"draw": 24},
        new={"subesco": 6, "mcae": 6},
        min_complete_coverage_per_source=0.5,
    )
    config["base"].update(epochs=2, batch_size=12, seeds=[32677])
    source = np.array([6, 7, 8] * 12 + [0] * 36 + [9] * 6 + [10] * 6)
    keys = tuple([None] * 72 + [("a",)] * 6 + [("b",)] * 6)
    n = len(source)
    labels = np.arange(n) % 6
    rng = np.random.default_rng(412)
    ticks = rng.integers(5, 12, n)
    frames = rng.integers(-30, 30, (4 * int(ticks.sum()), 42), dtype=np.int8)
    fields = {
        "frames": frames,
        "ticks": ticks,
        "train": source != 0,
        "classes": np.array([6, 7, 8] * 24 + [7] * 12),
        "y": labels,
        "votes": np.eye(8)[(labels + 1) % 6],
    }
    payload, book = data.pack(data.Combined(fields, source, keys, {}), config)
    book["schedules"] = data.readout(source, config)
    return config, payload, book


def test_order_masks_and_development_for_both_arms(monkeypatch):
    config, payload, book = example()
    torch.manual_seed(7)
    model = StreamingAffect(EncoderConfig(width=16, heads=2, layers=12, pool_width=8))
    initial = {"config": asdict(model.cfg), "weights": model.state_dict()}
    sample, source, controls = gpu.split(payload, config, book, "cpu")
    seed = 32677
    plan = run.prior.growth.SPEC | {"train": config["base"]}
    traces = run.expected_masks(source, sample.ticks, seed, config)
    outcomes = []

    def calibration(raw, targets, codes, tuning):
        assert len(targets) == 36
        return {
            "loss": float(raw.square().mean())
            if torch.is_tensor(raw)
            else float(np.square(raw).mean())
        }

    monkeypatch.setattr(gpu.listener, "calibrate", calibration)
    for mode in ("aligned", "rotated"):
        view, execution, donor = gpu.prepare(sample, source, controls[0], mode, seed, config, book)
        assert view.frames is sample.frames
        np.testing.assert_array_equal(view.targets, sample.targets[donor])
        np.testing.assert_array_equal(view.labels.numpy(), sample.targets[donor].astype("f4"))
        np.testing.assert_array_equal(view.targets[:72], sample.targets[:72])
        assert np.all(donor[72:] != np.arange(72, 84)) == (mode == "rotated")
        for order in execution.draws:
            for domain in (6, 7, 8, 9, 10):
                assert np.isclose(view.weight[order[source[order] == domain]].sum().item(), 7.2)
        chosen, log, result = gpu.fit(initial, view, plan, seed, config, execution)
        assert log["steps"] == 6 and log["selected"] == np.argmin(
            [item["depths"][-1]["loss"] for item in log["grid"]]
        )
        assert log["masks"] == traces
        assert log["permutations"] == book["schedules"][str(seed)]["permutations"]
        replay = gpu.development(gpu.ExitReader(gpu.listener.network(chosen).eval()), sample, 12)
        np.testing.assert_allclose(replay, result[log["selected"]], rtol=1e-5, atol=1e-5)
        outcomes.append(result)
    np.testing.assert_array_equal(outcomes[0][0], outcomes[1][0])
    assert not np.allclose(outcomes[0][-1], outcomes[1][-1])


@pytest.mark.parametrize(
    "error",
    [
        "map",
        "identity",
        "cross",
        "domain",
        "train",
        "extra",
        "replay",
        "weights",
        "draw",
        "counts",
        "seed",
    ],
)
def test_reject_broken_training_mapping(error):
    cfg, arrays, book = example()
    seed = cfg["base"]["seeds"][0]
    r = arrays["rotation"][0]
    if error == "map":
        r[-2:] = r[-2:][::-1]
    if error == "identity":
        r[:] = np.arange(len(r))
    if error == "cross":
        r[-1], r[-7] = r[-7], r[-1]
    if error in ("identity", "cross"):
        book["donors"][str(seed)] = mix.pin(r)
    if error == "domain":
        arrays["source"][0] = 10
    if error == "train":
        arrays["source"][36] = 6
    if error == "extra":
        arrays["voice"] = arrays["source"]
    if error == "replay":
        book["schedules"][str(seed)]["permutations"].reverse()
    if error == "seed":
        seed += 1
    with pytest.raises(ValueError):
        subject, source, controls = gpu.split(arrays, cfg, book, "cpu")
        view, execution, _ = gpu.prepare(subject, source, controls[0], "aligned", seed, cfg, book)
        if error == "weights":
            execution = replace(execution, weight=np.ones(len(source)) * 0.5)
        if error == "draw":
            execution.draws[1, 0] = 38
        if error == "counts":
            cfg["maximum_steps"] = 0
        gpu.validate_schedule(cfg, execution, view.train, seed)


def test_verify_schedule_is_bound_to_mode():
    _, arrays, book = example()
    identity = mix.pin(np.arange(len(arrays["source"])))
    seed = 32677
    n = run.CONFIG["base"]["epochs"]
    masks = ["q"] * n
    entry = {
        "masks": masks,
        "steps": run.CONFIG["maximum_steps"],
        "seconds": 3.4,
        "donor_sha256": identity,
        "permutations": book["schedules"][str(seed)]["permutations"],
    }
    run.verify_record(entry, "aligned", seed, book, masks)
    with pytest.raises(ValueError):
        run.verify_record(entry, "rotated", seed, book, masks)
    for key in ("permutations", "steps", "masks", "donor_sha256", "seconds"):
        with pytest.raises(ValueError):
            run.verify_record(entry | {key: 0}, "aligned", seed, book, masks)


def test_worker_restores_and_records_real_synthetic_development(monkeypatch, tmp_path):
    import json

    cfg, arrays, book = example()
    job = "a" * 32
    plan = run.prior.growth.SPEC | {"train": cfg["base"]}
    exits = run.prior.SPEC | {"seed_order": [32677], "widths": {"wide": 16}}
    for name, value in (
        ("exits_plan", exits),
        ("listener_mix_plan", {"schedule": cfg}),
        ("listener_growth_plan", plan),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    book["plan"] = run.digest(tmp_path / "listener_mix_plan.json")
    (tmp_path / "listener_mix_inputs.json").write_text(json.dumps(book))
    np.savez(tmp_path / "examples.npz", **arrays)
    model = StreamingAffect(EncoderConfig(width=16, heads=2, layers=12, pool_width=8))
    torch.save({"config": asdict(model.cfg), "weights": model.state_dict()}, tmp_path / "wide.pt")
    request = {
        "files": {p.name: run.digest(p) for p in tmp_path.iterdir()},
        "job": job,
        "parent": "wide",
    }
    (tmp_path / "request.json").write_text(json.dumps(request))
    original = gpu.split
    monkeypatch.setattr(
        gpu, "split", lambda rows, config, audit, device: original(rows, config, audit, "cpu")
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(
        gpu.listener, "calibrate", lambda raw, *args: {"loss": float(np.square(raw).mean())}
    )
    gpu.run(tmp_path, job)
    root = tmp_path / "results"
    records = json.loads((root / "receipt.json").read_text())["runs"]
    assert set(records) == {"wide.aligned.32677", "wide.rotated.32677"}
    for label, info in records.items():
        assert info["predictions"] == run.digest(root / f"{label}.npy")
        assert info["weights"] == run.digest(root / f"{label}.pt")
        assert info["steps"] == 6
