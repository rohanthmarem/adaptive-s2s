import itertools
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from inkling_duplex import reasoning_softprefix as speech
from scripts import reasoning_softprefix as runner
from scripts import reasoning_softprefix_data as data
from scripts import reasoning_softprefix_gpu as worker
from scripts import reasoning_softprefix_lock as lock
from scripts import reasoning_softprefix_owner as owner
from scripts import reasoning_softprefix_score as local


def metadata(label, code, take="XX", agreement=0.75):
    return {
        "corpus": "cremad", "sentence_code": "ABC", "speaker": "cremad_1001",
        "path": f"data/delivery/audio/1001_ABC_{code}_{take}.wav", "text": "Please continue.",
        "fold": 0, "label": label, "modal_human_label": label, "human_agree_acted": agreement,
    }


def test_owner_projects_only_permitted_public_fields_and_exact_intensity():
    neutral = metadata("neutral", "NEU") | {"other": "unwanted field"}
    prior = metadata("happy", "HAP", "MD", 0.5)
    best = metadata("happy", "HAP", "HI")
    tie = metadata("happy", "HAP", "LO")
    hidden = {"corpus": "nonpublic"}
    options = [hidden, neutral, prior, best, tie, metadata("angry", "ANG", agreement=0.49),
               metadata("sad", "SAD") | {"modal_human_label": "happy"}]
    policy = {"train": {"folds": [0], "scenes": ["ABC"]}}
    groups = owner.select(options, policy)
    scene = {"ABC": {"context": "Continue?", "replies": {
        "neutral": ("Sure.", "neutral"), "happy": ("Wonderful.", "positive")
    }}}
    output = owner.rebuild(groups, scene, "Listen.")
    assert set(output["metadata"]) == {neutral["path"], best["path"]}
    assert [r["delivery"] for r in output["rows"]] == ["neutral", "happy"]
    assert all(set(r) == set(owner.FIELDS) for r in output["metadata"].values())
    for bad in (neutral | {"path": best["path"]}, neutral | {"path": "../secret.wav"},
                neutral | {"speaker": "cremad_1002"}):
        with pytest.raises(ValueError):
            owner.select([bad], policy)
    with pytest.raises(ValueError):
        owner.select([neutral, neutral], policy)


def packet():
    values = torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5)
    slots = speech.pack(values[..., None].expand(-1, -1, 960),
                        torch.tensor([1, 5, 4, 3]), values + 1, -values)
    audio = torch.tensor([
        [speech.START, speech.AUDIO, speech.AUDIO, speech.END, 27, speech.PAD],
        [speech.START, speech.AUDIO, speech.AUDIO, speech.AUDIO, speech.END, 27],
        [speech.START, speech.AUDIO, speech.AUDIO, speech.END, 31, speech.PAD],
        [speech.START, speech.AUDIO, speech.AUDIO, speech.END, 31, speech.PAD],
    ])
    values, mask = slots
    scores = values[..., :8] + mask[..., None]
    body = torch.cat((values[..., :384] * 3, values[..., -4:]), dim=-1)
    return {"g960": values, "g8": scores, "valid": mask, "continued": body, "audio": audio,
            "text": torch.tensor([[27], [27], [31], [31]])}


def as_test():
    data = packet()
    answers = torch.tensor([[i, speech.STOP] for i in range(20, 25)])
    data["candidates"] = answers[None].expand(4, -1, -1).clone()
    for key in ("text", "audio"):
        base = data[key][:, None].expand(-1, 2, -1)
        prefix = torch.tensor([100, 101])[None, :, None].expand(4, -1, -1)
        data["rule_" + key] = torch.cat((prefix, base), dim=-1)
    return data


def test_numerical_schema_rejects_dropped_tail_leakage_and_answer_order_change(tmp_path):
    cfg = {"cohort": {"test": {"clips": 4, "ticks": 13, "slots": 5}}}
    worker.check_data(as_test(), "test", cfg)
    for field, index, value in (
        ("valid", (1, 1), False), ("audio", (2, 2), 7), ("continued", (0, 0, -1), 1000),
        ("g8", (0, 1, 2), 1.0), ("candidates", (1, 0, 0), 99), ("candidates", (0, 2, 1), 5)
    ):
        corrupt = as_test()
        corrupt[field][index] = value
        with pytest.raises(ValueError):
            worker.check_data(corrupt, "test", cfg)
    path = tmp_path / "test_features.npz"
    np.savez(path, valid=np.ones((1, 1), bool), g8=np.zeros((1, 1, 8), np.float32),
             g960=np.zeros((1, 1, 964), np.float32), answers=np.ones(1))
    with pytest.raises(ValueError):
        worker.numeric(path)
    with pytest.raises(ValueError):
        worker.check_prompt(torch.tensor([[speech.START, speech.AUDIO, speech.AUDIO]]), torch.tensor([1]))


def test_all_matched_fits_share_an_identical_clock_and_order():
    p = packet()
    seen = {}
    for arm in worker.FITS:
        out = worker.spaces(p, arm)
        assert torch.equal(out.valid, p["valid"])
        assert torch.equal(out.values[..., -4:], p["g960"][..., -4:])
        seen[arm] = out.values[..., :-4]
    assert torch.equal(seen["g960"], seen["shuffled"])
    assert not seen["timing"].any()
    assert torch.equal(seen["g8"][..., :8], p["g8"]) and not seen["g8"][..., 8:].any()
    assert torch.equal(seen["continued384"][..., :384], p["continued"][..., :-4])
    assert not seen["continued384"][..., 384:].any()
    model = speech.SoftPrefix.from_training(worker.spaces(p, "g960"))
    muted = worker.spaces(p, "no_content", model)
    assert (muted.values[muted.valid][:, :-4] == model.center[:-4]).all()
    assert torch.equal(muted.values[..., -4:], p["g960"][..., -4:])
    order, swap = worker.order_and_swap(405, {"order_seed": 25105})
    assert len(order.unique()) == 405 and swap.sum() == 202
    assert not torch.equal(order[:202].sort().values, torch.where(swap)[0])


def test_exchanges_preserve_the_input_only_flipping_correct_ownership():
    p = packet()
    p["pairs"] = torch.tensor([[0, 1], [2, 3]])
    p["target"] = torch.tensor([[11], [12], [13], [14]])
    ids = torch.arange(2)
    slots = worker.spaces(p, "g960")
    left = worker.examples(p, slots, ids, torch.tensor([False, False]))
    right = worker.examples(p, slots, ids, torch.tensor([True, False]))
    assert left[1][:, 0].tolist() == [11, 12, 12, 11, 13, 14, 14, 13]
    assert right[1][:, 0].tolist() == [12, 11, 11, 12, 13, 14, 14, 13]
    assert torch.equal(left[0], right[0]) and torch.equal(left[2].values, right[2].values)
    logp = torch.tensor([-1.0, -2.0, -3.0, -1.0])
    expected = (np.logaddexp(0, -4) + np.logaddexp(0, 8)) / 8 + 0.5
    assert worker.objective(logp).item() == pytest.approx(expected)


def test_normalized_swap_keeps_clocks_and_hides_direction_map():
    p = {k: v.numpy() for k, v in as_test().items()}
    pairs = [(0, 1), (2, 3)]
    fixed = data.swap_pack(p["g960"], p["valid"], p, pairs)
    assert set(fixed) == worker.PACKS["fixed_swap.npz"]
    for row, (receiver, donor) in enumerate(data.swapped_order(pairs)):
        assert np.array_equal(fixed["g960"][row, :, -4:], p["g960"][receiver, :, -4:])
        assert np.array_equal(fixed["valid"][row], p["valid"][receiver])
        assert np.allclose(fixed["g960"][row, fixed["valid"][row], :-4].mean(0),
                           p["g960"][donor, p["valid"][donor], :-4].mean(0))
    x = np.array([[0.0], [12.0]], dtype=np.float32)
    assert np.array_equal(data.resample(x, 3).ravel(), [0, 6, 12])
    data.validate_swap({"pairs": pairs}, p, p, fixed)
    fixed["audio"] = fixed["audio"][::-1]
    with pytest.raises(ValueError):
        data.validate_swap({"pairs": pairs}, p, p, fixed)


def test_text_bypass_cannot_distinguish_duplicate_delivery():
    p = as_test()
    unique, reverse = worker.text_only(p)
    assert len(unique["text"]) == 2
    for key, value in unique.items():
        assert torch.equal(value[reverse], p[key])
    p["rule_text"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        worker.text_only(p)


def test_exact_one_sided_actor_permutation_with_tied_actor_and_repeated_pairs():
    delta = [1, 1, -1, 0, 1, -1]
    actors = ["a", "a", "b", "c", "d", "d"]
    records = [{"key": i, "actor": s, "script": "x"} for i, s in enumerate(actors)]
    a = [r | {"free": d > 0} for r, d in zip(records, delta, strict=True)]
    b = [r | {"free": d < 0} for r, d in zip(records, delta, strict=True)]
    actual = local.exact_actor_test(a, b)
    values = Counter(actors)
    for s in values:
        values[s] = sum(d for d, actor in zip(delta, actors, strict=True) if s == actor)
    signs = itertools.product((1, -1), repeat=len(values))
    tail = sum(sum(x * y for x, y in zip(sign, values.values(), strict=True)) >= sum(delta)
               for sign in signs)
    assert actual["draws"] == 16 and actual["tail"] == tail
    assert actual["delta"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        local.exact_actor_test(a[::-1], b)


def test_stop_at_pad_and_unterminated_cap_are_distinct():
    matrix = np.array([[66, speech.PAD, speech.PAD], [55, 88, 89]], dtype=np.int64)
    local.check_sequence(matrix, np.array([2, 3]), (2,), 3)
    for n in ([1, 3], [3, 3], [2, 2]):
        with pytest.raises(ValueError):
            local.check_sequence(matrix, np.array(n), (2,), 3)


def test_even_subtolerance_option_flip_or_single_token_difference_blocks_replay():
    original = {"scores": np.array([[-1, -1.000003]], np.float32),
                "tokens": np.array([[5, 9]], np.int64)}
    for validator in (worker.parity, local.compare_outputs):
        assert validator(original, original) == 0
        with pytest.raises(ValueError):
            validator(original, original | {"scores": original["scores"][:, ::-1]})
        with pytest.raises(ValueError):
            validator(original, original | {"tokens": np.array([[5, 8]], np.int64)})


def test_all_matched_controls_and_rule_gates_required():
    passed = {"free": {"delta": 0.06, "p_greater": 0.05}, "both": {"delta": 0},
              "omit": {name: {"delta": 0} for name in "abc"}}
    comparisons = {arm: passed.copy() for arm in (*local.CONTROLS, "text", "fixed_swap", "no_content")}
    commands = {"g960": {"both_rate": 0.95}, "text": {"both_rate": 0.96}}
    limits = {"minimum_free_gain_over_each_matched_fit": 0.05, "maximum_exact_p_each": 0.05,
              "command_both_words_success_rate_minimum": 0.9, "command_both_words_max_drop_vs_text": 0.02}
    assert local.gates(comparisons, commands, 1, limits)["all_pass"]
    assert not local.gates(comparisons, commands, 0, limits)["all_pass"]
    comparisons["g8"]["free"] = {"delta": 0.05, "p_greater": 0.051}
    assert not local.gates(comparisons, commands, 1, limits)["all_pass"]


def test_owner_clock_and_snapshot_order_fail_closed():
    a, b = "2026-12-30T09:00:00Z", "2026-12-30T11:00:00Z"
    start = datetime(2026, 12, 30, 9, tzinfo=UTC).timestamp()
    assert runner.window(a, b, [], start) == start + 7200
    for when, blocked in ((start - 1, []), (start + 7200, []), (start, [f"{a}/{b}"])):
        with pytest.raises(ValueError):
            runner.window(a, b, blocked, when)
    assert lock.previous("result") == "verified" and lock.previous("verified") == "predictions"
    assert set(worker.PACKS) == runner.NAMES and worker.SOURCES == set(runner.LOCAL)
    assert not any(Path(n).is_absolute() or ".." in Path(n).parts for n in worker.SOURCES)


def test_independent_operator_check_requires_committed_exact_hash(monkeypatch):
    monkeypatch.setattr(lock, "committed", lambda path: "b" * 64)
    monkeypatch.setattr(lock, "read", lambda stage: pytest.fail("No access before verification"))
    with pytest.raises(ValueError):
        runner.operator_check("a" * 64)


@pytest.mark.parametrize("unavailable", [True, False])
def test_cleanup_scope_and_transient_listing_failure(monkeypatch, unavailable):
    session = "softprefix-12345678"
    checks = iter([None if unavailable else session, "other", "other"])
    stopped = []

    def status():
        line = next(checks)
        if line is None:
            raise runner.subprocess.TimeoutExpired("sessions", 20)
        return line

    monkeypatch.setattr(runner, "sessions", status)
    monkeypatch.setattr(runner.subprocess, "run", lambda args, **kwargs: stopped.append(args))
    assert runner.cleanup(session)
    assert stopped == [["colab-pool", "stop", "-a", "mac", "-s", session]]
    assert runner.cleanup(session)
    assert len(stopped) == 1


def test_changed_digest_blocks_public_receipt_chain_before_join(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lock, "sources", lambda: "a" * 64)
    monkeypatch.setattr(lock, "committed", lambda path: lock.digest(path))
    for key in lock.CHAIN[1:-1]:
        predecessor = lock.previous(key)
        lock.write(lock.record(key), {"plan": lock.PLAN_SHA, "sources": "a" * 64,
                                     "stage": key, "result": {"stage": key},
                                     "prior": "a" * 64 if predecessor == "sources"
                                     else lock.digest(lock.record(predecessor))})
    assert lock.read("verified") == {"stage": "verified"}
    earlier = lock.record("audit")
    earlier.write_bytes(earlier.read_bytes() + b" ")
    with pytest.raises(ValueError):
        lock.read("verified")
    with pytest.raises(FileExistsError):
        lock.write(earlier, {})


def test_complete_join_on_artificial_panel_reconstructs_every_directed_swap_and_both_rules(monkeypatch):
    options = ["Wait here", "Good news", "That hurts", "Too much", "Enough"]
    commands = ["amber", "cobalt"]
    panel = {"clips": [], "choices": {}, "pairs": [], "expressive_pairs": []}
    targets = []
    for group, size in enumerate([3] * 12 + [2] * 8 + [1] * 19):
        scene = "s" + str(group // 18)
        panel["choices"][scene] = options
        neutral = len(targets)
        for j in range(size + 1):
            panel["clips"].append({"speaker": str(group % 18), "script_id": scene,
                                   "target_reply": options[j], "delivery": str(j)})
            if j:
                panel["pairs"].append((neutral, len(targets)))
            targets.append(j)
        panel["expressive_pairs"].extend(itertools.combinations(range(neutral + 1, len(targets)), 2))
    assert len(set(r["speaker"] for r in panel["clips"])) == 18
    assert [len(x) for x in (targets, panel["pairs"], panel["expressive_pairs"])] == [110, 71, 44]
    x = np.zeros((110, 1, 964), np.float32)
    x[:, 0, 0] = np.arange(110)
    x[..., -4:-2] = 0.08
    observed = {"g960": x, "valid": np.ones((110, 1), bool)}
    language = {"audio": np.zeros((110, 6), np.int32), "text": np.zeros((110, 1), np.int32),
                "candidates": np.zeros((110, 5, 2), np.int32)}
    fixed = data.swap_pack(x, observed["valid"], language, panel["pairs"])
    inputs = {"test_features.npz": observed, "test_language.npz": language, "fixed_swap.npz": fixed}
    limits = {"minimum_free_gain_over_each_matched_fit": 0.05, "maximum_exact_p_each": 0.05,
              "command_both_words_success_rate_minimum": 0.9, "command_both_words_max_drop_vs_text": 0.02}
    policy = {"predictions": worker.CONDITIONS, "commands": commands, "gate_all": limits}
    pin = {"outputs": {}}
    records = {"verified": {"owner_verified": "sha"}, "predictions": pin, "inputs": {"files": {}}}

    class Words:
        def decode(self, ids, **kwargs):
            assert len(ids) == 1
            return (options + commands)[ids[0]]

    def prediction(folder, digest, arm, phase):
        assert digest == pin and phase == "prediction"
        choices = np.asarray(targets) if arm == "g960" else np.zeros(len(targets), int)
        if arm == "fixed_swap":
            choices = np.asarray([targets[j] for i, j in data.swapped_order(panel["pairs"])])
        out = {"scores": np.eye(5)[choices] - 2, "lengths": np.full(len(choices), 2),
               "tokens": np.column_stack((choices, np.full(len(choices), speech.STOP)))}
        if arm in (*worker.FITS, "text"):
            out["rule_lengths"] = np.full((110, 2), 2)
            out["rule_tokens"] = np.tile([[5, speech.STOP], [6, speech.STOP]], (110, 1, 1))
        return out

    monkeypatch.setattr(lock, "read", records.__getitem__)
    monkeypatch.setattr(lock, "committed", lambda path: "sha")
    monkeypatch.setattr(lock, "plan", lambda: {"evaluation": policy, "scope": {"promotion": False}})
    monkeypatch.setattr(data, "inventory", lambda: {"test": panel})
    monkeypatch.setattr(data, "load_tokens", Words)
    monkeypatch.setattr(data, "load_input", lambda key, files: inputs[key])
    monkeypatch.setattr(local, "unpack", prediction)
    result = local.grade(None, pin)
    assert result["results"]["g960"]["primary"]["free"] == 71
    assert result["results"]["g960"]["expressive"]["free"] == 44
    assert result["results"]["g960"]["timing"]["equal_ticks"]["free"] == 71
    assert result["contrasts"]["timing"]["free"]["p_greater"] == 1 / 2**18
    assert result["results"]["fixed_swap"]["normalized_changes"] == 142
    assert result["results"]["fixed_swap"]["primary"]["free_opposite"] == 71
    assert result["synthetic_rule_control"]["g960"]["both"] == 110
    assert result["gate"]["all_pass"] and not result["gate"]["promotion"]
    assert b"Wait here" not in lock.encoded(result)


def test_synthetic_staging_verifies_only_allowed_files_and_never_starts_a_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lock, "plan", lambda: {"model": {"transformers": "5.27.1"}})
    paths = runner.LOCAL | {name: Path("numbers") / name for name in worker.PACKS}
    for path in paths.values():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"{}")
    Path("numbers/extra").write_text("not for transfer")
    hashes = {k: lock.digest(p) for k, p in paths.items()}
    signature = {"study": "softprefix", "trainer": hashes[runner.TRAINER.name],
                 "job": "1" * 32, "files": hashes}
    stage = Path("upload")
    stage.mkdir()
    command = runner.stage(stage, Path("transfer"), paths, signature)
    assert command[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert command[command.index("--session") + 1] == "softprefix-11111111"
    assert command[command.index("--timeout") + 1] == "6960"
    assert "--keep" not in command and "--env" not in command
    assert {str(f.relative_to(stage)) for f in stage.rglob("*") if f.is_file()} == (
        set(paths) | {"source.json", "colab_entry.py"}
    )
    assert worker.verify_files(stage, signature) == {}
    with pytest.raises(ValueError):
        worker.verify_files(stage, signature | {"files": hashes | {"extra": "0" * 64}})
    (stage / "test_proxy.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        worker.verify_files(stage, signature)
