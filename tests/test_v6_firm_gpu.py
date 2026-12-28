import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from scripts import run_v6_firm as run
from scripts import v6_firm_gpu as gpu
from scripts import v6_firm_source as source


def items():
    data = []
    speakers = ["Ryan", "Aiden", "Serena"]
    for j in range(32):
        if j < 24:
            speaker = speakers[j % 3]
            script = j // 3
        elif j < 26:
            speaker = "Vivian"
            script = j - 16
        else:
            speaker = speakers[(j - 26) % 3]
            script = 10 + (j - 26) // 3
        for instruction in ["steady", "uncertain"] if j < 26 else ["uncertain"]:
            data.append(
                {
                    "ordinal": len(data),
                    "speaker": speaker,
                    "text": f"script {script}",
                    "seed": 372152 + j,
                    "instruct": instruction,
                }
            )
    return data


def test_inputs():
    gpu.validate(items(), source.PLAN)
    assert gpu.wave_name(5) == "005.npy"


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("text", "other"),
        ("speaker", "Ryan2"),
        ("seed", 172),
        ("ordinal", 3),
        ("instruct", "steady"),
        ("prior", "hidden"),
        ("local", "private"),
        ("speaker", ["Ryan"]),
        ("seed", True),
        ("ordinal", True),
    ],
)
def test_wrong_pair_or_unauthorized_field(field, replacement):
    data = items()
    data[1][field] = replacement
    with pytest.raises(ValueError):
        gpu.validate(data, source.PLAN)


def test_no_removed_overrides_and_no_duplicates():
    for change in [
        "removed",
        "repeated",
        "voice",
        "duplicate_script",
        "wrong_seed",
        "permuted",
        "other_wording",
    ]:
        data = items()
        if change == "removed":
            data.pop()
        if change == "repeated":
            data[-1] = data[-2]
        if change == "voice":
            data[-1]["speaker"] = "Vivian"
        if change == "duplicate_script":
            for row in data[6:12]:
                row["text"] = "script 0"
        if change == "wrong_seed":
            data[-1]["seed"] = data[1]["seed"]
        if change == "permuted":
            data[0], data[1] = data[1], data[0]
        if change == "other_wording":
            data[2]["text"] = data[3]["text"] = "different script"
        with pytest.raises(ValueError):
            gpu.validate(data, source.PLAN)


def test_checkpoint_hashes(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "a").write_bytes(b"abc")
    (root / "b").write_bytes(b"xyz")
    registered = {
        "a": {"git_blob": "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f", "bytes": 3},
        "b": {"sha256": sha256(b"xyz").hexdigest(), "bytes": 3},
    }
    gpu.verify_model(root, registered)
    for name in ("a", "b"):
        p = root / name
        raw = p.read_bytes()
        for corrupt in (b"xx", b"xxx"):
            p.write_bytes(corrupt)
            with pytest.raises(ValueError):
                gpu.verify_model(root, registered)
        p.write_bytes(raw)


def synthetic(task, opts):
    return np.full(7200, (task["ordinal"] + 1) / 64, dtype=np.float32), 24000


def test_one_pass_and_replay_evidence(tmp_path):
    rows = items()
    result = gpu.render(rows, source.PLAN, tmp_path, synthetic)
    replay = run.inspect(tmp_path, rows, result)
    assert replay["rows"] == 58 and replay["samples"] == 58 * 7200
    assert replay["rate"] == 24000
    damaged = deepcopy(result)
    damaged[3]["seed"] += 1
    with pytest.raises(ValueError):
        run.inspect(tmp_path, rows, damaged)
    with pytest.raises(ValueError):
        run.inspect(tmp_path, rows, result[:-1])
    with pytest.raises(FileExistsError):
        gpu.render(rows, source.PLAN, tmp_path, synthetic)
    path = tmp_path / gpu.wave_name(0)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        run.inspect(tmp_path, rows, result)


@pytest.mark.parametrize(
    "condition", ["nan", "rank", "silent", "rate", "duplicate", "short", "dtype", "infinite"]
)
def test_malformed_generation_stops_without_reroll(tmp_path, condition):
    calls = []

    def fake(row, opts):
        calls.append(row["ordinal"])
        signal, rate = synthetic(row, opts)
        if row["ordinal"] == 1:
            if condition == "nan":
                signal[6] = np.nan
            if condition == "rank":
                signal = signal[None, :]
            if condition == "silent":
                signal[:] = 0
            if condition == "rate":
                rate = 22050
            if condition == "duplicate":
                signal = synthetic({"ordinal": 0}, opts)[0]
            if condition == "short":
                signal = signal[:2]
            if condition == "dtype":
                signal = signal.astype("int16")
            if condition == "infinite":
                signal[-1] = np.inf
        return signal, rate

    with pytest.raises(ValueError):
        gpu.render(items(), source.PLAN, tmp_path, fake)
    assert calls == [0, 1]
    assert (tmp_path / gpu.wave_name(0)).is_file()
    assert not (tmp_path / "complete.json").exists()


def test_strict_remote_signature(tmp_path):
    fixtures = {"v6_firm_gpu.py": b"test", "plan.json": b"{}", "utterances.json": b"[]"}
    job = "d" * 32
    for name, raw in fixtures.items():
        (tmp_path / name).write_bytes(raw)
    spec = {
        "job": job,
        "study": "firm",
        "files": {k: sha256(v).hexdigest() for k, v in fixtures.items()},
    }
    file = tmp_path / "request.json"
    file.write_text(json.dumps(spec))
    expected = gpu.digest(file)
    assert gpu.request(tmp_path, job, expected) == spec
    (tmp_path / "utterances.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        gpu.request(tmp_path, job, expected)
    (tmp_path / "utterances.json").write_bytes(b"[]")
    spec["files"]["prior.json"] = sha256(b"[]").hexdigest()
    (tmp_path / "prior.json").write_bytes(b"[]")
    file.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        gpu.request(tmp_path, job, expected)
    with pytest.raises(ValueError):
        gpu.request(tmp_path, job, gpu.digest(file))
