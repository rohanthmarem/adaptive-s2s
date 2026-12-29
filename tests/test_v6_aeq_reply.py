import json
import sys
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

import scripts
from scripts import v6_aeq_f64 as f64
from scripts import v6_aeq_language as language
from scripts import v6_aeq_reply as job
from scripts import v6_tone_teacher as teacher
from scripts.v6_tone_generate import ToneGenerator


def test_registered_contract():
    spec = json.loads(job.PLAN.read_bytes())
    assert job.CODES == (0, 1, 2, 3, None)
    assert job.LABELS == ("neutral", "happy", "sad", "angry", "zero")
    assert job.STOPS == (248046, 248044)
    assert job.GROUPS == language.GROUPS == 109
    assert job.CAP == language.TARGET_CAP == 192
    assert job.REPLAY == (0, 54, 108)
    assert spec["MLX_ENABLE_TF32"] == "0"
    assert spec["teacher_columns"] == list(language.DELIVERY)
    assert spec["language_sha256"] == job.LANGUAGE
    assert "scripts/v6_aeq_reply.py" in spec["sha256"]
    assert "scripts/v6_tone_teacher.py" in spec["sha256"]
    assert len(spec["tone_mlx_sha256"]) == 64
    assert job._pins() == job._sha(job.PLAN.read_bytes())


@pytest.mark.parametrize("value", [None, "1", "0"])
def test_precision_is_set_before_import(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MLX_ENABLE_TF32", raising=False)
    else:
        monkeypatch.setenv("MLX_ENABLE_TF32", value)
    if value == "0":
        monkeypatch.setitem(sys.modules, "mlx.core", object())
    with pytest.raises(ValueError, match="before import"):
        job._runtime()


class Vocabulary:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode()


def render(vocab, *, system_prompt, history, user_text, num_audio_tokens):
    assert system_prompt == language.prior.CFG["system"] and not history and num_audio_tokens == 0
    ids = vocab.encode(user_text, add_special_tokens=False)
    return [248045, 1, 248046, 248045, 2, *ids, 248046, 248045, 3]


def groups():
    for n in (3, 10, 54, 78, 101):
        text = f"The lighthouse is visible from shore {n}."
        context = {
            "Context": f"An evening at the pier {n}.",
            "Neutral_response": f"You can see the beam {n}.",
            "Amused_response": f"What a sight {n}.",
            "Angry_response": f"It sounds frustrating {n}.",
        }
        yield SimpleNamespace(
            raw={"id": f"arctic_a{n:04}", "text": text, "contexts": context},
            transcript=text, number=n, full_id=True, joint=True,
        )


def scores(number):
    return -(np.arange(15, dtype=np.float64).reshape(5, 3) + number) / 17


def tokens(code, number):
    a, b = job.STOPS
    return {
        0: [a], 1: [number, b], 2: [7] * 192, 3: [8] * 191 + [a], None: [248045, number, a]
    }[code]


class Toy(ToneGenerator):
    def __init__(self, state):
        self.state = state
        self.vocab = job.VOCAB
        self._head = object()

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        state = self.state
        assert state.leased and stops == job.STOPS and cap == job.CAP
        row = state.rows[prompt]
        state.calls.append((row.number, code))
        sequence = tokens(code, row.number)
        if state.fault == "greedy_drift" and code == 1:
            sequence[0] += 1
        events = []
        for i, token in enumerate(sequence):
            stop = token in stops
            events.append(SimpleNamespace(
                token_id=token, index=i, is_stop=stop,
                finish_reason="stop" if stop else "length" if i + 1 == cap else None,
            ))
        if state.fault == "index":
            events[0].index = 1
        elif state.fault == "token":
            events[0].token_id = job.VOCAB
        elif state.fault == "early":
            events = []
        elif state.fault == "missing":
            events[0].finish_reason = None
        elif state.fault == "after_stop":
            events.append(events[0])
        elif state.fault == "over_cap" and code == 2:
            events.append(events[-1])
        elif state.fault == "interrupt":
            raise InterruptedError
        yield iter(events)


@pytest.fixture
def panel(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    monkeypatch.setattr(job, "ROOT", tmp_path / "private")
    monkeypatch.setattr(job, "RESULT", tmp_path / "receipt.json")
    monkeypatch.setattr(job, "GROUPS", 5)
    monkeypatch.setattr(job, "REPLAY", (0, 2, 4))
    monkeypatch.setattr(language, "GROUPS", 5)
    state = SimpleNamespace(
        calls=[], teacher=[], loads=0, leased=False, fault=None, pid=300,
        groups=tuple(groups()), plan=b"P" * 32, runtime=b"R" * 32, source_checks=0,
    )
    vocab = Vocabulary()
    renderer = partial(render, vocab)
    packed = language.pack(
        state.groups, renderer, partial(vocab.encode, add_special_tokens=False), job.STOPS
    )
    state.rows = {row.prompt_ids: row for row in packed}
    monkeypatch.setattr(job, "LANGUAGE", language.fingerprint(packed))
    monkeypatch.setattr(job, "_pins", lambda: state.plan)
    monkeypatch.setattr(job, "_runtime", lambda: state.runtime)
    monkeypatch.setattr(job, "getpid", lambda: state.pid)
    contract = json.loads(job.PLAN.with_name("aeq_language.json").read_bytes())
    monkeypatch.setattr(language, "_manifest", lambda: contract["files"])
    metadata = SimpleNamespace(vocabulary_pins=lambda: contract["tokenizer"])
    monkeypatch.setattr(scripts, "v6_reply_data", SimpleNamespace(qd=metadata), raising=False)
    proof = {"deliveries": {"joint": 20}}
    monkeypatch.setattr(f64, "RESULT", tmp_path / "f64.json")
    f64.RESULT.write_bytes(job._pretty(proof))

    def collect():
        state.source_checks += 1
        return proof, state.groups

    @contextmanager
    def lease(kind):
        assert not state.leased and kind == "mlx"
        state.leased = True
        try:
            yield
        finally:
            state.leased = False

    def model():
        assert state.leased
        state.loads += 1
        readout = "0" * 64 if state.fault == "context" else job.CONTEXT
        return Toy(state), renderer, vocab, list(job.STOPS), language.prior.CFG["system"], readout

    def observe(decoder, prompt, answers, codes, stops):
        row = state.rows[prompt]
        assert decoder.state is state and state.leased
        assert answers == row.targets and len(answers) == 3
        assert all(a[-1] == stops[0] and len(a) >= 2 for a in answers)
        assert codes == job.CODES and stops == job.STOPS
        state.teacher.append(row.number)
        values = scores(row.number)
        if state.fault == "score_drift":
            values[0, 2] = np.nextafter(values[0, 2], 0)
        elif state.fault == "nan":
            values[2, 1] = np.nan
        elif state.fault == "positive":
            values[4, 1] = 0.1
        elif state.fault == "dtype":
            values = values.astype(np.float32)
        elif state.fault == "columns":
            values = values[:, :2]
        elif state.fault == "masked":
            values = np.ma.array(values, mask=False)
        return values

    monkeypatch.setattr(f64, "collect", collect)
    monkeypatch.setattr(scripts, "v6_reply_stream", SimpleNamespace(lease=lease), raising=False)
    monkeypatch.setattr(scripts, "v6_tone_reply", SimpleNamespace(language=model), raising=False)
    monkeypatch.setattr(teacher, "score", observe)
    return state


def test_frozen_language_only_resume_and_replay(panel, capsys):
    with pytest.raises(ValueError):
        job.load()
    assert job.capture(until=1)["completed"] == 0
    assert panel.loads == 0
    assert job.capture(limit=2)["completed"] == 2
    with pytest.raises(ValueError):
        job.replay()
    with pytest.raises(ValueError):
        job.freeze()
    assert job.capture()["new"] == 3
    assert job.capture()["new"] == 0
    assert panel.loads == 2 and not panel.leased
    with pytest.raises(ValueError, match="new process"):
        job.replay()
    panel.pid += 1
    assert job.replay(limit=1)["new"] == 1
    assert job.replay()["new"] == 2
    assert job.replay()["new"] == 0
    assert panel.loads == panel.source_checks == 4
    assert panel.teacher == [3, 10, 54, 78, 101, 3, 54, 101]
    assert panel.calls == [(n, code) for n in panel.teacher for code in job.CODES]
    assert not panel.leased
    with pytest.raises(ValueError):
        job.load()
    receipt = job.freeze()
    with pytest.raises(ValueError):
        job.load("a" * 64)
    values, generated, numbers, labels, stops = job.load(receipt["sha256"])
    assert numbers.tolist() == [3, 10, 54, 78, 101] and numbers.dtype == np.int64
    assert values.shape == (5, 5, 3) and values.dtype == np.float64
    assert generated.shape == (5, 5, 192) and generated.dtype == np.int64
    assert labels == job.LABELS and stops == job.STOPS
    for i, number in enumerate(numbers.tolist()):
        np.testing.assert_array_equal(values[i], scores(number))
        for j, code in enumerate(job.CODES):
            expected = tokens(code, number)
            np.testing.assert_array_equal(generated[i, j, :len(expected)], expected)
            assert (generated[i, j, len(expected):] == -1).all()
    report = json.loads(job.RESULT.read_bytes())
    assert report["numbers_sha256"] == job._sha(b"[3,10,54,78,101]").hex()
    assert report["teacher_scores"] == 75 and report["generations"] == 25
    assert report["at_cap"] == 10 and report["cap_without_stop"] == 5
    assert report["stopped"] == 20 and report["first_token_stop"] == 5
    assert report["stop_at_cap"] == 5
    assert report["replayed"] == 3
    assert all(type(v) is int or isinstance(v, str) for v in report.values())
    assert "lighthouse" not in job.RESULT.read_text() + capsys.readouterr().out
    with pytest.raises(ValueError):
        job.capture()
    case = job.ROOT / "capture/001.bin"
    original = case.read_bytes()
    assert len(original) == job.HEADER.size + job.PAYLOAD + 32
    case.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="authentication"):
        job.load()


@pytest.mark.parametrize("drift", ["context", "query", "target", "order", "receipt"])
def test_input_guards_before_measurement(panel, drift):
    if drift == "context":
        panel.fault = "context"
    elif drift == "query":
        panel.groups[-1].raw["contexts"]["Context"] += " Changed."
    elif drift == "target":
        panel.groups[-1].raw["contexts"]["Angry_response"] += " Changed."
    elif drift == "order":
        panel.groups = panel.groups[::-1]
    else:
        f64.RESULT.write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        job.capture()
    assert not panel.leased and not panel.teacher and not (job.ROOT / "capture").exists()


@pytest.mark.parametrize(
    "fault", ["nan", "positive", "dtype", "columns", "masked", "interrupt", "index",
              "token", "early", "missing", "after_stop", "over_cap"]
)
def test_no_reroll_on_incomplete_prompt(panel, fault):
    assert job.capture(limit=1)["completed"] == 1
    first = job.ROOT / "capture/000.bin"
    saved = first.read_bytes()
    panel.fault = fault
    with pytest.raises((ValueError, InterruptedError)):
        job.capture()
    assert not panel.leased
    assert first.read_bytes() == saved
    assert (first.parent / "001.req").exists() and not (first.parent / "001.bin").exists()
    panel.fault = None
    with pytest.raises(ValueError, match="interrupted reservation"):
        job.capture()
    assert panel.teacher == [3, 10]


@pytest.mark.parametrize("fault", ["score_drift", "greedy_drift"])
def test_replay_requires_every_byte_and_preserves_mismatch(panel, fault):
    job.capture()
    panel.pid += 1
    panel.fault = fault
    with pytest.raises(ValueError, match="replay mismatch"):
        job.replay()
    assert (job.ROOT / "replay/000.bin").is_file()
    panel.fault = None
    with pytest.raises(ValueError, match="replay mismatch"):
        job.replay()
    with pytest.raises(ValueError):
        job.freeze()
    assert len(panel.teacher) == 6


@pytest.mark.parametrize("fault", ["runtime", "plan", "short", "swap", "key"])
def test_authenticated_chain_on_resume(panel, fault):
    job.capture(limit=2)
    folder = job.ROOT / "capture"
    if fault == "runtime":
        panel.runtime = b"S" * 32
    elif fault == "plan":
        panel.plan = b"Q" * 32
    elif fault == "short":
        (folder / "001.bin").write_bytes(b"\0" * 8)
    elif fault == "swap":
        (folder / "001.bin").write_bytes((folder / "000.bin").read_bytes())
    else:
        (job.ROOT / "session.bin").write_bytes(panel.plan + b"Y" * 32)
    with pytest.raises(ValueError):
        job.capture()
    assert len(panel.teacher) == 2


@pytest.mark.parametrize("limit,until", [(0, None), (-1, None), (True, None), (1, float("nan"))])
def test_bad_bounds_never_start(panel, limit, until):
    with pytest.raises(ValueError):
        job.capture(limit=limit, until=until)
    assert not panel.loads


def test_time_bound_stops_between_whole_prompts(panel, monkeypatch):
    clock = SimpleNamespace(time=lambda: 100 if not panel.teacher else 200)
    monkeypatch.setattr(job, "time", clock)
    step = job.capture(until=150)
    assert not step["complete"] and step["new"] == 1
    assert panel.calls == [(3, code) for code in job.CODES]
    assert not (job.ROOT / "capture/001.req").exists()
    assert job.capture(until=300)["new"] == 4
    assert panel.teacher == [3, 10, 54, 78, 101]


@pytest.mark.parametrize("kind", ["missing", "early", "gap", "negative", "reserved"])
def test_parse_strict_extent_and_preserve_non_stops(kind):
    ids = np.full((5, 192), -1, dtype="<i8")
    ids[:, :3] = [248045, 7, 248046]
    if kind == "missing":
        ids[2, 2] = 19
    elif kind == "early":
        ids[1, 0] = 248044
    elif kind == "gap":
        ids[3, 1] = -1
    elif kind == "negative":
        ids[4, -1] = -2
    data = scores(3).astype("<f8").tobytes() + ids.tobytes()
    if kind == "reserved":
        np.testing.assert_array_equal(job._parse(data)[1], ids)
    else:
        with pytest.raises(ValueError):
            job._parse(data)


def test_seal_and_receipt_freeze_once(panel):
    job.capture()
    panel.pid += 1
    job.replay()
    seal = job.ROOT / "replay.seal"
    saved = seal.read_bytes()
    seal.write_bytes(saved[:-1])
    with pytest.raises(ValueError):
        job.freeze()
    assert not job.RESULT.exists()
    seal.write_bytes(saved)
    job.freeze()
    with pytest.raises(ValueError):
        job.freeze()
    job.RESULT.write_bytes(job.RESULT.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="aggregate drift"):
        job.load()
