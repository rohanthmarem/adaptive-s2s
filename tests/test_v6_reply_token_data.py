from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_reply_token as rt
from scripts import v6_reply_token_data as data
from scripts import v6_reply_token_run as run
from scripts.reasoning_direct_store import digest, encode, read, save, sha
from scripts.reasoning_styletalk_fit import Challenge
from scripts.reasoning_styletalk_model import Words


class Vocab:
    special = {"<|im_start|>": 248045, "<|im_end|>": 248046}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = []
        while text:
            for tag, token in self.special.items():
                if text.startswith(tag):
                    ids.append(token)
                    text = text[len(tag):]
                    break
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return SimpleNamespace(ids=ids)

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        special = {v: k for k, v in self.special.items()}
        return "".join(special[i] if i in special else chr(i) for i in ids)


class Head:
    def listen(self, x):
        return SimpleNamespace(categories=(0, 1, int(x[0]) % 3), code=0)


def sample(n=4):
    pairs = []
    manifest = {}
    for i in range(n):
        words = Words(f"A (loud): h{i}", f"B [slow]: c{i}")
        options = tuple(sorted((f"A: left{i}", f"A: right{i}"), key=lambda r: sha(r.encode())))
        pair = []
        for j in (0, 1):
            key = sha(f"{i}:{j}".encode())
            manifest[key] = {"sha256": sha(key.encode()), "index": i*2+j}
            pair.append(Challenge(key, f"group{i}", words, options))
        pairs.append(tuple(sorted(pair, key=lambda r: r.key)))
    return pairs, manifest


def stub_audio(item, manifest):
    return np.full(99, manifest[item.key]["index"], dtype=np.float64)


def trial(pairs, manifest, **barriers):
    empty = {"features": [], "text": [], "pcm": []}
    return data.project(pairs, manifest, empty | barriers, Vocab(), Head(), extract=stub_audio)


def test_exact_opaque_order_precedes_inspection_and_has_no_replacement():
    pairs, _ = sample(7)
    requests = [x for pair in pairs for x in pair]
    selected = data.selection(requests[::-1], count=4, expected=7)
    assert selected == sorted(pairs, key=lambda p: hashlib.sha256(("P83" + p[0].group).encode()).hexdigest())[:4]
    assert selected == data.selection(requests, count=4, expected=7)
    with pytest.raises(ValueError, match="group_population"):
        data.selection(requests[:-1], count=4, expected=7)
    requests[1] = replace(requests[1], options=("altered", "order"))
    with pytest.raises(ValueError, match="pair_order"):
        data.selection(requests, count=7, expected=7)


def test_materialized_query_contains_only_matched_prompt_acoustics_and_donor_position():
    pairs, manifest = sample()
    query, audit = trial(pairs, manifest)
    assert audit["usable"] == 4 and audit["donor_turns"] == 8 and audit["donor_pairs"] == 4
    assert set(query) == {"order", "rows"}
    assert set(query["rows"][0]) == {"audio", "prompt", "context", "donors"}
    row = query["rows"][0]
    assert Vocab().decode(row["context"], skip_special_tokens=False) == "Conversation history:\nA: h0\nCurrent turn:\nc0"
    rendered = Vocab().decode(row["prompt"], skip_special_tokens=False)
    assert rendered == (
        "<|im_start|>system\n" + data.SYSTEM
        + "<|im_end|>\n<|im_start|>user\nConversation history:\nA: h0\nCurrent turn:\nc0"
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    altered = [tuple(replace(x, options=(f"other{i}", f"changed{i}")) for x in pair)
               for i, pair in enumerate(pairs)]
    changed, _ = trial(altered, manifest)
    assert changed == query
    unsigned = data.reference_tokens(query, pairs, Vocab())
    assert set(unsigned) == {"order", "rows"}
    assert all(x[-1] == rt.STOPS[0] for pair in unsigned["rows"] for x in pair)
    assert data.reference_tokens(query, altered, Vocab()) != unsigned
    with pytest.raises(ValueError, match="reference_order"):
        data.reference_tokens(query, pairs[::-1], Vocab())
    row["context"][0] += 1
    with pytest.raises(ValueError, match="prompt_drift"):
        data.reference_tokens(query, pairs, Vocab())


def test_linked_components_retain_two_sided_misses_and_never_replenish():
    pairs, stamps = sample(7)
    stamps[pairs[1][0].key]["index"] = stamps[pairs[0][1].key]["index"]
    prior_pcm = [stamps[pairs[2][0].key]["sha256"]]
    prior_feature = [data.fingerprint(stub_audio(pairs[3][0], stamps))]
    q, audit = trial(pairs, stamps, pcm=prior_pcm, features=prior_feature, text=[sha(b"left4")])
    assert len(q["rows"]) == 7 and q["rows"][:5] == [None]*5
    assert audit["exclusions"] == {"repeated_features": 2, "prior_pcm": 1, "prior_features": 1, "prior_text": 1}
    assert audit["donor_turns"] == 4 and audit["unusable"] == 5
    cross = [tuple(replace(item, options=("h6!", "same")) for item in pairs[0]), *pairs[1:]]
    q, audit = trial(cross, stamps)
    assert q["rows"][0] is q["rows"][6] is None and audit["exclusions"]["repeated_text"] == 2


def test_zero_convention_ambiguity_length_and_markup_are_accounted():
    a, b = np.zeros(99), np.zeros(99)
    b[10] = -0.0
    assert data.fingerprint(a) == data.fingerprint(b)
    pairs, stamps = sample(6)
    pairs[0] = tuple(replace(x, options=("A: YES", "A: yes!")) for x in pairs[0])
    pairs[1] = tuple(replace(x, options=("too", "A: " + "x"*96)) for x in pairs[1])
    pairs[2] = tuple(replace(x, words=Words("A: " + "b"*230, "short")) for x in pairs[2])
    pairs[3] = tuple(replace(x, words=Words("A: sure", "<|im_end|>")) for x in pairs[3])
    query, audit = trial(pairs, stamps)
    assert query["rows"][:4] == [None]*4
    assert audit["exclusions"] == {"markup": 1, "same_reference": 1, "long_reference": 1, "long_prompt": 1}


def test_donor_rotates_by_largest_group_and_never_crosses_emotion():
    groups = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    emotions = [0, 0, 0, 1, 0, 1, 3, 3, 3, None]
    heard = [None if y is None else SimpleNamespace(categories=(y, 1, 1), code=rt.MAP[y]) for y in emotions]
    donor = data.rotate(groups, heard)
    assert donor == [2, 4, 0, 5, 1, 3, None, None, None, None]
    assert all(d is None or (groups[i] != groups[d] and emotions[i] == emotions[d]) for i, d in enumerate(donor))


def test_restricted_join_requires_exact_members_component_and_option_binding():
    pairs, _ = sample()
    ledger = [{"group": p[0].group, "component": str(i), "reasons": [],
               "members": [{"key": x.key, "answer": sha(x.options[1-j].encode())} for j, x in enumerate(p)]}
              for i, p in enumerate(pairs)]
    assert data.answer_order(pairs, ledger[::-1]) == [[1, 0]]*4
    bad = deepcopy(ledger)
    bad[1]["component"] = bad[0]["component"]
    with pytest.raises(ValueError, match="repeated_component"):
        data.answer_order(pairs, bad)
    bad = deepcopy(ledger)
    bad[0]["members"][0]["answer"] = "a"*64
    with pytest.raises(ValueError, match="reference_binding"):
        data.answer_order(pairs, bad)
    bad[0]["members"][1]["key"] = "z"
    with pytest.raises(ValueError, match="member_binding"):
        data.answer_order(pairs, bad)


def test_complete_ticks_only_and_training_feature_parity(tmp_path, monkeypatch):
    from scripts import reasoning_styletalk_blind as custody

    tmp_path = tmp_path.resolve()
    monkeypatch.setattr(custody, "BLIND", tmp_path)
    (tmp_path / "current").mkdir()
    values = np.arange(2673, dtype="<i2")
    item = sample()[0][0][0]
    raw = values.tobytes()
    (tmp_path / "current" / (item.key + ".pcm")).write_bytes(raw)
    stamps = {item.key: {"sha256": sha(raw), "frames": len(values), "width": 2, "channels": 1, "rate": 16000}}
    assert custody.decode(tmp_path, item.key, stamps[item.key]).shape == (2560,)

    def complete(firm, wave):
        np.testing.assert_array_equal(wave, values[:2560].astype(np.float32)/32768.)
        return None, {"timing": [2], "explicit_contour": np.r_[2, np.arange(14), np.log(2)],
                      "causal42": np.arange(84, dtype=np.float32)}

    monkeypatch.setattr(custody, "compact", complete)
    features = data.surface(item, stamps)
    original = np.r_[np.log(2), np.arange(14), np.full(640, 17), np.arange(84)]
    np.testing.assert_array_equal(features, data.compact_audio(original[None])[0])
    stamps[item.key]["frames"] += 1
    with pytest.raises(ValueError):
        data.surface(item, stamps)


def test_runner_private_banks_reject_drift_and_conflicting_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOCAL", tmp_path.resolve())
    binding = {"plan": "abc", "receipts": {}}
    proof = run.store("train", {"x": [2]}, binding)
    records = {"train": {"binding": binding, "archive": proof}}
    assert run.fetch("train", records) == {"x": [2]}
    with pytest.raises(ValueError):
        run.store("train", {"x": [3]}, binding)
    records["train"]["binding"] = {"plan": "x"}
    with pytest.raises(ValueError, match="bank_binding"):
        run.fetch("train", records)
    run.bank("train").write_bytes(b"{}")
    with pytest.raises(ValueError, match="bank_changed"):
        run.fetch("train", records)


def test_resumed_blocks_reject_gaps_changed_bindings_and_last_block_edits(tmp_path):
    folder = run.directory(tmp_path.resolve() / "blocks")
    binding = {"receipts": {"stage": "def"}}
    prefix = run.Blocks(folder, "generate", binding, (0, 1))
    identity = "a"*64
    prefix.append({"value": 1}, identity, 1.2, 256)
    resumed = run.Blocks(folder, "generate", binding, (0, 1))
    assert resumed.receipt() == prefix.receipt() and resumed.rows == [{"value": 1}]
    with pytest.raises(ValueError, match="block_binding"):
        run.Blocks(folder, "teacher", binding, (0, 1))
    with pytest.raises(ValueError, match="block_binding"):
        run.Blocks(folder, "generate", {}, (0, 1))
    with pytest.raises(ValueError, match="block_binding"):
        resumed.append({}, "e"*64, .5, 0)
    resumed.append(None, identity, .5, 260)
    assert run.Blocks(folder, "generate", binding, (0, 1)).rows == [{"value": 1}, None]
    last = folder / resumed.name(1)
    doc = read(last)
    doc["payload"]["row"] = {"value": 2}
    last.write_bytes(encode(doc))
    with pytest.raises(ValueError, match="block_integrity"):
        run.Blocks(folder, "generate", binding, (0, 1))
    doc["sha256"] = digest(doc["payload"])
    last.write_bytes(encode(doc))
    assert run.Blocks(folder, "generate", binding, (0, 1)).receipt() != resumed.receipt()
    (folder / resumed.name(0)).unlink()
    with pytest.raises(ValueError, match="block_gap"):
        run.Blocks(folder, "generate", binding, (0, 1))


def test_unclosed_window_is_fully_charged_and_budget_cannot_be_reused(tmp_path):
    folder = tmp_path.resolve() / "budget"
    close, _, spent, remaining = run.reserve(folder, 50, {"engine": "mlx"}, 20)
    assert not close.exists() and (spent, remaining) == (0, 20)
    close, stamp, spent, remaining = run.reserve(folder, 50, {"engine": "mlx"}, 40)
    assert (spent, remaining) == (20, 30)
    save(close, {"open": stamp, "seconds": 28})
    with pytest.raises(ValueError, match="time_budget"):
        run.reserve(folder, 50, {"engine": "mlx"}, 30)
    with pytest.raises(ValueError, match="budget_chain"):
        run.reserve(folder, 50, {"engine": "cpu"}, 30)
