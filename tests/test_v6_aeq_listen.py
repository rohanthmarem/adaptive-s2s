import io
import json
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from scripts import v6_aeq_f64 as f64
from scripts import v6_aeq_listen as run
from scripts import v6_aeq_metrics as metrics


def wave(rate, samples):
    data = np.asarray(samples, dtype="<f8").tobytes()
    header = f64.HEADER.pack(
        b"RIFF", len(data) + f64.HEADER.size - 8, b"WAVE", b"fmt ", 18, 3, 1, rate,
        rate * 8, 8, 64, 0, b"fact", 4, len(samples), b"data", len(data),
    )
    return header + data


def test_pins_and_order():
    pins = run._pins()
    assert {"scripts/v6_aeq_listen.py", "tests/test_v6_aeq_listen.py"} <= pins.keys()
    assert set(run.ARMS) == {"gated", "wide", "small", "late", "pair"}
    assert run.COLUMNS == metrics.AFFECT_LABELS
    assert run.DELIVERY == metrics.DELIVERY and "disgust" not in run.DELIVERY
    assert run.SAME == metrics.SAME_COUNTS
    assert run.GROUPS == metrics.SCRIPTS == 109
    assert run.NATIVE == (49, 59, 107)


@pytest.mark.parametrize("arm", run.ARMS)
def test_listener_fingerprint_and_column_guard(monkeypatch, arm):
    import torch
    from adaptive_s2s import causal_prosody

    def network():
        return torch.nn.Linear(1, 2).requires_grad_(False).eval()

    names = ("small",) * 5 if arm == "small" else (
        "small", "wide_delta", "early", "middle", "final"
    )
    head = SimpleNamespace(
        names=names, layers=run.LAYERS.get(arm, ()), power=0.25,
        bases={"small": (np.arange(4, dtype=np.float64),)},
        heads=[(network(), 1.0) for _ in range(3)],
    )
    model = head if arm == "small" else SimpleNamespace(reader=head, wave=network())
    model.anchor = network()
    reader = SimpleNamespace(arm=arm, model=model)
    monkeypatch.setattr(run.listen, "load", lambda _: reader)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    original = run._listener(arm)[1]
    assert original == run._listener(arm)[1]
    head.heads[0][0].weight.add_(1)
    assert original != run._listener(arm)[1]
    monkeypatch.setattr(causal_prosody, "AFFECT_LABELS", run.COLUMNS[::-1])
    with pytest.raises(ValueError):
        run._listener(arm)


@pytest.mark.parametrize("rate", [16000, 44100])
def test_binary64_clock_and_precision(rate):
    source = np.linspace(-1.25, 1.5, 3249, dtype=np.float64)
    raw = wave(rate, source)
    pcm, row = run._convert(raw)
    expected = source if rate == 16000 else resample_poly(
        source, 160, 441, window=("kaiser", 5.0), padtype="constant", cval=0
    )
    assert row["source_sha256"] == run._sha(source)
    assert row["rate"] == rate and row["frames"] == len(source)
    assert row["samples"] == len(expected)
    assert row["cast_max_abs"] == np.abs(expected - pcm).max()
    assert row["pcm_sha256"] == run._sha(pcm)
    assert pcm.tobytes() == expected.astype("<f4").tobytes()
    assert pcm.dtype == np.float32 and pcm.ndim == 1 and pcm.flags.writeable
    with pytest.raises(ValueError):
        run._convert(raw[:-1])


def signal(index):
    return np.linspace(0, (index + 1) / 24, 1319 + index, dtype=np.float64)


def expected(arm, pcm):
    value = run.ARMS.index(arm) + float(pcm.mean())
    return (np.arange(8, dtype=np.float32) + np.float32(value))[None]


@pytest.fixture
def panel(tmp_path, monkeypatch):
    case = SimpleNamespace(
        speakers=[[0, 0, 1], [1, 2, 1], [3, 2, 2]],
        rates=[[16000] * 3, [44100, 16000, 16000], [44100] * 3],
        groups=[], waves={}, reads=[], loads=[], batches=[], proofs=[], pid=202, model="aa",
    )
    for i, n in enumerate((3, 11, 52)):
        links, identities = {}, {}
        for j, role in enumerate((*run.DELIVERY, "disgust")):
            links[role] = f"{role}_1-99_{n:04d}.wav"
            rate = case.rates[i][j] if j < 3 else 44100
            speaker = case.speakers[i][j] if j < 3 else 3
            samples = signal(i * 3 + j if j < 3 else 13 + i)
            case.waves[links[role]] = wave(rate, samples)
            identities[role] = f64.pcm.Identity(
                str(speaker), (), 1, rate, 1, 64, len(samples), role, role, n
            )
        case.groups.append(SimpleNamespace(
            number=n, links=links, identities=identities, full_id=True, joint=True,
            raw={"id": f"arctic_a{n:04d}"},
        ))

    @contextmanager
    def archive():
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            for name, value in reversed(list(case.waves.items())):
                z.writestr(name, value)
        with zipfile.ZipFile(stream) as z:
            yield z

    def listener(arm):
        case.loads.append(arm)
        return arm, case.model * 32

    def read(arm, pcm):
        case.reads.append((arm, run._sha(pcm)))
        return expected(arm, pcm)

    def reference(arm, pcm):
        case.batches.append((arm, run._sha(pcm)))
        return expected(arm, pcm) + np.float32(0.0003)

    proof = {"groups": {"joint": 3}, "deliveries": {"joint": 12}}

    def collect():
        case.proofs.append(1)
        return proof, case.groups

    monkeypatch.setattr(f64, "RESULT", tmp_path / "proof.json")
    f64.RESULT.write_bytes(run._pretty(proof))
    monkeypatch.setattr(f64, "collect", collect)
    monkeypatch.setattr(run, "ROOT", tmp_path / "ignored")
    monkeypatch.setattr(run, "RESULT", tmp_path / "aggregate.json")
    monkeypatch.setattr(run, "GROUPS", 3)
    monkeypatch.setattr(run, "SAME", (1, 1, 1))
    monkeypatch.setattr(run, "NATIVE", (1, 2, 2))
    monkeypatch.setattr(run, "_archive", archive)
    monkeypatch.setattr(run, "_runtime", lambda: {"fixture": True})
    monkeypatch.setattr(run, "_pins", lambda: {run.PLAN.relative_to(run.BASE).as_posix(): "a" * 64})
    monkeypatch.setattr(run, "_listener", listener)
    monkeypatch.setattr(run, "getpid", lambda: case.pid)
    monkeypatch.setattr(run.listen, "read", read)
    monkeypatch.setattr(run.listen, "batch_reference", reference)
    return case


def test_five_arm_interrupt_resume_replay_and_frozen_import(panel):
    assert run.prepare()["clips"] == 9
    assert not panel.loads and len(panel.proofs) == 1
    with pytest.raises(ValueError):
        run.load()
    assert run.capture("small", until=1)["completed"] == 0
    assert not panel.loads
    for arm in run.ARMS:
        assert run.capture(arm, limit=2)["completed"] == 2
        with pytest.raises(ValueError):
            run.replay(arm)
        with pytest.raises(ValueError):
            run.freeze()
        assert run.capture(arm)["new"] == 7
        assert run.capture(arm)["new"] == 0
        with pytest.raises(ValueError, match="new process"):
            run.replay(arm)
        panel.pid += 1
        assert run.replay(arm, limit=1)["new"] == 1
        assert run.replay(arm)["new"] == 3
        assert run.replay(arm)["new"] == 0
        panel.pid += 1
    assert panel.loads == [arm for arm in run.ARMS for _ in range(4)]
    assert len(panel.reads) == 13 * 5
    assert len(panel.batches) == 4 * 5
    index = run._prepared()
    assert index["subset"] == [0, 3, 5, 8]
    for arm in run.ARMS:
        digests = [row["pcm_sha256"] for row in index["rows"]]
        checks = [digests[i] for i in index["subset"]]
        assert [v for a, v in panel.reads if a == arm] == digests + checks
        assert [v for a, v in panel.batches if a == arm] == checks
    with pytest.raises(ValueError):
        run.load()
    receipt = run.freeze()
    assert len(panel.proofs) == 2
    with pytest.raises(ValueError):
        run.load("b" * 64)
    logits, speakers, rates = run.load(receipt["sha256"])
    assert speakers.dtype == rates.dtype == np.int64
    assert speakers.tolist() == panel.speakers and rates.tolist() == panel.rates
    assert tuple(logits) == run.ARMS
    for arm, values in logits.items():
        assert values.dtype == np.float32 and values.shape == (3, 3, 8)
        for i in range(9):
            rate = panel.rates[i // 3][i % 3]
            samples = signal(i) if rate == 16000 else resample_poly(signal(i), 160, 441)
            target = expected(arm, samples.astype(np.float32))[0]
            np.testing.assert_array_equal(values[i // 3, i % 3], target)
    report = json.loads(run.RESULT.read_bytes())
    assert report["raw_columns"] == list(run.COLUMNS) and not report["evaluation"]
    assert report["original_links"] == 12 and report["inputs"] == 9
    assert report["numbers_sha256"] == run._sha(b"[3,11,52]")
    assert all(item["exact_replays"] == 4 for item in report["arms"].values())
    assert all(0 < item["batch_max_abs"] < 0.001 for item in report["arms"].values())
    assert all(name not in run.RESULT.read_text() for name in panel.waves)
    with pytest.raises(ValueError):
        run.capture("small")
    file = run.ROOT / "small/capture/0003.json"
    file.write_bytes((file.parent / "0002.json").read_bytes())
    with pytest.raises(ValueError):
        run.load()


@pytest.mark.parametrize("error", ["order", "excluded", "rate", "role", "proof", "repeat"])
def test_provenance_gates_include_excluded_recordings(panel, error):
    group = panel.groups[0]
    if error == "order":
        panel.groups.reverse()
    elif error == "excluded":
        group.identities["disgust"] = group.identities["anger"]
    elif error == "rate":
        panel.waves[group.links["anger"]] = wave(44100, signal(2))
    elif error == "role":
        group.links["amused"] = group.links["neutral"]
    elif error == "proof":
        f64.RESULT.write_bytes(b"{}\n")
    else:
        name = group.links["neutral"]
        panel.waves[name] = panel.waves[group.links["amused"]]
    with pytest.raises(ValueError):
        run.prepare()
    assert not panel.loads and not (run.ROOT / "index.json").exists()


@pytest.mark.parametrize("error", ["replay", "batch", "weights", "shape", "nan", "signed_zero"])
def test_replay_is_exact_or_fails_closed(panel, monkeypatch, error):
    run.prepare()
    if error == "signed_zero":
        monkeypatch.setattr(run.listen, "read", lambda *_: np.zeros((1, 8), np.float32))
    run.capture("gated")
    panel.pid += 1
    if error == "weights":
        panel.model = "cc"
    elif error == "batch":
        monkeypatch.setattr(run.listen, "batch_reference", lambda *a: expected(*a) + 0.06)
    elif error == "shape":
        monkeypatch.setattr(run.listen, "read", lambda *a: expected(*a)[:, :7])
    elif error == "nan":
        monkeypatch.setattr(run.listen, "read", lambda *_: np.full((1, 8), np.nan, np.float32))
    elif error == "signed_zero":
        monkeypatch.setattr(run.listen, "read", lambda *_: -np.zeros((1, 8), np.float32))
    else:
        monkeypatch.setattr(run.listen, "read", lambda *a: expected(*a) + np.float32(1e-5))
    with pytest.raises(ValueError):
        run.replay("gated")
    assert not (run.ROOT / "gated/replay.json").exists()
    assert not run.RESULT.exists()


def test_atomic_destination_and_resume_after_interruption(panel, monkeypatch):
    run.prepare()
    original = run.listen.read

    def interrupt(*args):
        if len(panel.reads) == 2:
            raise InterruptedError
        return original(*args)

    with monkeypatch.context() as local:
        local.setattr(run.listen, "read", interrupt)
        with pytest.raises(InterruptedError):
            run.capture("late")
    directory = run.ROOT / "late/capture"
    assert sorted(p.name for p in directory.iterdir()) == ["0000.json", "0001.json"]
    first = directory / "0000.json"
    proof = first.read_bytes()
    with pytest.raises(FileExistsError):
        run._save(first, {"overwrite": True})
    assert proof == first.read_bytes()
    panel.pid += 1
    assert run.capture("late")["new"] == 7 and len(panel.reads) == 9
    assert proof == first.read_bytes()
    first.unlink()
    with pytest.raises(ValueError):
        run.replay("late")


@pytest.mark.parametrize("drift", ["weights", "wave", "source", "checksum"])
def test_resumption_preserves_original_observations(panel, monkeypatch, drift):
    run.prepare()
    run.capture("pair", limit=1)
    if drift == "weights":
        panel.model = "bb"
    elif drift == "wave":
        panel.waves[panel.groups[0].links["amused"]] = wave(16000, signal(3))
    elif drift == "source":
        monkeypatch.setattr(run, "_pins", lambda: {})
    else:
        path = run.ROOT / "pair/capture/0000.json"
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        run.capture("pair")
    assert len(panel.reads) == 1
