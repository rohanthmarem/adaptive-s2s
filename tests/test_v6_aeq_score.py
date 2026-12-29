import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_aeq_language as language
from scripts import v6_aeq_listen as listen
from scripts import v6_aeq_metrics as metrics
from scripts import v6_aeq_reply as reply
from scripts import v6_aeq_score as job
from scripts.v6_translate_metrics import chrf


STOP, END = 248046, 248044
N = 109


class Vocabulary:
    all_special_ids = [STOP, END]
    added_tokens_decoder = {248045: SimpleNamespace(special=True)}
    words = {
        11: "aa", 12: "bb", 13: "cc", 14: "zz", 15: "  A A  ", 16: "\ufffd",
        17: "  ", 18: "\x00", 19: "<|hidden|>", 20: "aaaab", 248045: "aa", 248300: "a",
    }

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is clean_up_tokenization_spaces is False
        assert not {STOP, END, -1}.intersection(ids)
        if 21 in ids:
            raise ValueError("Synthetic undecodable text")
        return "".join(self.words[k] for k in ids)

    def convert_ids_to_tokens(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return [None if k == 248300 else str(k) for k in ids]


def identities():
    speakers = (np.arange(N, dtype=np.int64)[:, None] + np.arange(3)) % 4
    speakers[:10] = speakers[:10, :1]
    start = 10
    for i, j, count in ((0, 1, 49), (0, 2, 27), (1, 2, 31)):
        end = start + count - 10
        speakers[start:end, j] = speakers[start:end, i]
        start = end
    rates = np.where(np.arange(N)[:, None] < [49, 59, 107], 16000, 44100).astype(np.int64)
    numbers = 3 * np.arange(1, N + 1, dtype=np.int64)
    groups, origins = [], []
    for i, n in enumerate(numbers.tolist()):
        links, records = {}, {}
        for j, role in enumerate(("neutral", "amused", "anger", "disgust")):
            voice = f"private-voice-{speakers[i, j % 3]}"
            rate = int(rates[i, j % 3])
            links[role] = f"private-{n}-{role}"
            origins.append([n, role, links[role], voice, rate, 42])
            records[role] = SimpleNamespace(
                member_id=n, member_role=role, archive_role=role, speaker=voice, issues=(),
                matches=1, rate=rate, frames=42,
            )
        groups.append(SimpleNamespace(
            number=n, raw={"id": f"arctic_a{n:04}"}, joint=True, full_id=True,
            links=links, identities=records,
        ))
    return numbers, speakers, rates, groups, origins


def captures(generated):
    used = (generated >= 0).sum(-1)
    stop = (generated == STOP) | (generated == END)
    return {
        "tokens_including_stop": int(used.sum()),
        "at_cap": int((used == 192).sum()),
        "stop_at_cap": int(stop[..., -1].sum()),
        "first_token_stop": int(stop[..., 0].sum()),
        "stopped": int(stop.sum()),
        "cap_without_stop": int((~stop.any(-1)).sum()),
    }


def synthetic():
    spec = json.loads(job.PLAN.read_bytes())
    numbers, speakers, rates, groups, origins = identities()
    rows = tuple(
        language.Packed(n, (248045, n), ((11, STOP), (12, STOP), (13, STOP)))
        for n in numbers.tolist()
    )
    spec["assembly"]["language_sha256"] = language.fingerprint(rows)
    logits = {arm: np.zeros((N, 3, 8), dtype=np.float32) for arm in job.ARMS}
    for arm, raw in (
        ("gated", [4, 3, 0]), ("small", [1, 2, 6]), ("wide", [4, 3, 5]),
        ("late", [0, 3, 4]), ("pair", [5, 5, 5]),
    ):
        logits[arm][:, np.arange(3), raw] = 1
    numbers_hash = job._digest(numbers.tolist())
    heard = {
        "study": "aeq_listen",
        "plan_sha256": spec["sha256"]["experiments/encoder_v6/aeq_listen_plan.json"],
        "groups": N, "inputs": 327, "original_links": 436, "primary": "gated",
        "delivery": ["neutral", "amused", "anger"], "raw_columns": list(listen.COLUMNS),
        "speakers_sha256": listen._sha(speakers), "rates_sha256": listen._sha(rates),
        "numbers_sha256": numbers_hash, "origins_sha256": job._digest(origins),
        "source_sha256": "a" * 64, "pcm_sha256": "b" * 64, "index_sha256": "c" * 64,
        "arms": {
            arm: {
                "logits_sha256": listen._sha(x), "model_sha256": "d" * 64, "captures": 327,
                "exact_replays": 4, "batch_max_abs": 0.005,
            } for arm, x in logits.items()
        },
    }
    scores = np.full((N, 5, 3), -6.0)
    scores[:, [0, 1, 3], np.arange(3)] = -1.0
    scores[:, 4] = scores[:, 0]
    generated = np.full((N, 5, 192), -1, np.int64)
    generated[..., 0] = [11, 12, 14, 13, 15]
    generated[..., 1] = [STOP, END, STOP, END, STOP]
    spoken = {
        "study": "aeq_reply",
        "plan_sha256": spec["sha256"]["experiments/encoder_v6/aeq_reply_plan.json"],
        "prompts": N, "replayed": 3, "language_sha256": language.fingerprint(rows),
        "numbers_sha256": numbers_hash, "teacher_scores": scores.size, "generations": 545,
        "cap": 192, "scores_sha256": listen._sha(scores),
        "generated_sha256": listen._sha(generated),
        "capture_sha256": "e" * 64, "replay_sha256": "f" * 64, "runtime_sha256": "1" * 64,
        **captures(generated),
    }
    return SimpleNamespace(
        spec=spec, numbers=numbers, speakers=speakers, rates=rates, groups=groups, rows=rows,
        logits=logits, scores=scores, generated=generated, heard=heard, spoken=spoken,
        labels=("neutral", "happy", "sad", "angry", "zero"), stops=(STOP, END), source_calls=0,
    )


@pytest.fixture
def panel(monkeypatch, tmp_path):
    x = synthetic()
    area = tmp_path.resolve()
    monkeypatch.setattr(job, "ACOUSTIC", area / "aeq_acoustic_test.json")
    monkeypatch.setattr(job, "RESULT", area / "aeq_test.json")
    monkeypatch.setattr(job, "_pinned", lambda: (x.spec, {"test": "x"}))
    monkeypatch.setattr(job, "version", lambda package: "synthetic")
    monkeypatch.setattr(metrics, "DRAWS", 23)
    monkeypatch.setattr(reply, "LANGUAGE", x.spoken["language_sha256"])

    def committed(path):
        return listen._pretty({listen.RESULT: x.heard, reply.RESULT: x.spoken}[path])

    def audio(*, expected_sha256):
        assert expected_sha256 == listen._sha(committed(listen.RESULT))
        return x.logits, x.speakers, x.rates

    def text(*, expected_sha256):
        assert expected_sha256 == listen._sha(committed(reply.RESULT))
        return x.scores, x.generated, x.numbers, x.labels, x.stops

    def source():
        x.source_calls += 1
        return x.groups

    monkeypatch.setattr(job, "_committed", committed)
    monkeypatch.setattr(listen, "load", audio)
    monkeypatch.setattr(reply, "load", text)
    monkeypatch.setattr(reply, "_source", source)
    monkeypatch.setattr(job, "_packed", lambda groups: (x.rows, Vocabulary()))
    return x


def test_registered_before_measurement():
    spec, files = job._pinned()
    assert set(files) == set(job.IMPLEMENTATION)
    assert spec["assembly"]["delivery"] == ["neutral", "amused", "anger"]
    assert spec["assembly"]["language_sha256"] == reply.LANGUAGE
    assert spec["routing"]["controls"] == {
        "true_cue": [0, 1, 3], "neutral_only": [0, 0, 0], "no_tone": [4, 4, 4]
    }
    assert metrics.DRAWS == 10000 and metrics.SEED == 291960
    assert job.ACOUSTIC.name == "aeq_acoustic_test.json"
    assert job.RESULT.name == "aeq_test.json"


def test_stages_share_exact_acoustic_evidence_and_verify_offline(panel, capsys):
    job.main(["--acoustic-only"])
    summary = json.loads(capsys.readouterr().out)
    frozen = job.ACOUSTIC.read_bytes()
    assert summary["sha256"] == listen._sha(frozen)
    assert not job.RESULT.exists()
    job.main(["--acoustic-only", "--verify"])
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert panel.source_calls == 0
    acoustic = json.loads(frozen)
    assert "reply" not in acoustic and not acoustic["acoustic"]["design"]["replies"]
    assert set(acoustic["acoustic"]["individual"]["arms"]) == set(job.ARMS)
    job.main([])
    assert panel.source_calls == 1
    assert json.loads(capsys.readouterr().out)["study"] == "aeq_test"
    raw = job.RESULT.read_bytes()
    assert b"private-" not in raw and b"arctic_a" not in raw
    report = json.loads(raw)
    assert report["acoustic"] == acoustic["acoustic"]
    assert report["provenance"] == acoustic["provenance"]
    assert report["acoustic_test_sha256"] == listen._sha(frozen)
    assert not report["scope"]["suitability_claim"] and not report["scope"]["official_AEQ_score"]
    assert report["generation"]["captured"]["total"] == 545
    assert report["generation"]["by_code"]["zero"]["total"] == 109
    joined = report["reply"]
    assert len(joined["leave_one_speaker_out"]) == 4
    assert "same_speaker_same_rate" not in joined["leave_one_speaker_out"][0]["populations"]
    same = joined["populations"]["same"]
    assert same["pairs"] == 107 and joined["populations"]["cross"]["pairs"] == 220
    assert joined["populations"]["all"]["pairs"] == 327
    assert sum(v["pairs"] for v in same["by_pair"].values()) == 107
    assert same["arms"]["gated"]["joint_both"]["successes"] == 107
    assert same["paired"]["no_tone"]["overlap_both"]["gated_only"] == 107
    assert same["paired"]["true_cue"]["likelihood_both"]["both_correct"] == 107
    for control in ("neutral_only", "no_tone"):
        for metric in ("overlap_both", "likelihood_both", "joint_both"):
            assert same["arms"][control][metric]["rate"] == 0
    for arm in (*job.ARMS, *job.CONTROLS):
        assert report["generation"]["routed"][arm]["total"] == 327
    with pytest.raises(ValueError):
        job.run()
    assert job.run(verify=True)["sha256"] == listen._sha(raw)
    assert job.ACOUSTIC.read_bytes() == frozen and job.RESULT.read_bytes() == raw
    job.RESULT.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="frozen score mismatch"):
        job.run(verify=True)


def test_drift_rejected_before_reply_access(panel):
    job.run(acoustic_only=True)
    job.ACOUSTIC.write_bytes(job.ACOUSTIC.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="acoustic-only drift"):
        job.run()
    assert panel.source_calls == 0 and not job.RESULT.exists()


def test_full_can_publish_before_optional_acoustic_report(panel):
    job.run()
    assert not job.ACOUSTIC.exists()
    combined = json.loads(job.RESULT.read_bytes())
    standalone = job.run(acoustic_only=True)
    assert standalone["sha256"] == combined["acoustic_test_sha256"]
    assert panel.source_calls == 1


def test_same_hard_route_for_both_measures_including_unsupported_and_sad(panel):
    x = panel.logits["gated"]
    x[0, 0] = 0
    x[0, 0, [0, 3]] = 1
    x[0, 1, 3] = 0.01
    x[0, 2, 5] = 3
    routes = job._routes(panel.logits)
    assert routes["gated"][0].tolist() == [3, 1, 2]
    assert routes["small"][0].tolist() == [0, 0, 0]
    assert routes["true_cue"][0].tolist() == [0, 1, 3]
    assert routes["no_tone"][0].tolist() == [4, 4, 4]
    a = np.arange(N * 15, dtype=np.float64).reshape(N, 5, 3)
    b = (a + 1) / 20
    likelihood, overlap = job._join(routes, -a, b)
    for arm in routes:
        for i in range(N):
            for j in range(3):
                k = routes[arm][i, j]
                assert (likelihood[arm][i, j] == -a[i, k]).all()
                assert (overlap[arm][i, j] == b[i, k]).all()
    routes["small"][0, 1] = 4
    with pytest.raises(ValueError):
        job._join(routes, -a, b)


@pytest.mark.parametrize("domain,invalid", [
    ("teacher", 0.01), ("teacher", -np.inf), ("chrF", np.nan), ("chrF", 100.1), ("chrF", -1),
])
def test_reject_bad_values_even_in_unused_code_rows(panel, domain, invalid):
    x = np.zeros_like(panel.scores)
    target = panel.scores if domain == "teacher" else x
    target[-1, 2, 0] = invalid
    with pytest.raises(ValueError):
        job._join(job._routes(panel.logits), panel.scores, x)


def test_reply_statistics_match_existing_joint_evaluation_and_pair_directions(panel):
    source = job._listener(panel.spec)
    routes = job._routes(source.logits)
    greedy, _ = job._overlap(panel.rows, Vocabulary(), panel.generated, panel.spoken)
    teacher, overlap = job._join(routes, panel.scores, greedy)
    teacher["gated"][0, 0, 1] = -0.5
    overlap["gated"][1, 0, 0] = metrics.MARGIN
    actual = job._summaries(source, teacher, overlap)
    expected = metrics.evaluate(
        source.logits, {a: teacher[a] for a in job.ARMS}, {a: overlap[a] for a in job.ARMS},
        source.speakers, source.rates,
    )
    for key, table in actual["populations"].items():
        registered = expected["populations"][key]
        assert table["pairs"] == registered["pairs"]
        assert table["usable_draws"] == registered["usable_draws"]
        for arm in job.ARMS:
            for metric in ("likelihood_both", "overlap_both", "overlap_sum", "likelihood_each"):
                assert table["arms"][arm][metric] == registered["arms"][arm][metric]
                if arm != "gated":
                    assert table["paired"][arm][metric] == registered["paired"][arm][metric]
    same = actual["populations"]["same"]["arms"]["gated"]
    assert same["likelihood_both"]["successes"] == 106
    assert same["likelihood_sum"]["successes"] == 107
    assert same["likelihood_each"]["successes"] == 213
    assert same["overlap_both"]["successes"] == 105
    assert same["joint_both"]["successes"] == 104
    assert actual["mean_own_reference"]["no_tone"]["chrF"] == 100 / 3


def test_no_discard_of_empty_capped_malformed_or_special_generations(panel):
    ids = panel.generated
    ids[0] = -1
    ids[0, 0, 0] = END
    ids[0, 1, :2] = [248045, END]
    ids[0, 2] = 11
    ids[0, 3] = 13
    ids[0, 3, -1] = STOP
    ids[0, 4, :2] = [17, STOP]
    ids[1, :, 0] = [16, 18, 19, 248300, 21]
    ids[2, 0, 0] = 20
    overlap, flags = job._overlap(panel.rows, Vocabulary(), ids, captures(ids))
    assert not overlap[0, 0].any() and not overlap[0, 4].any() and not overlap[1, 4].any()
    assert overlap[0, 1, 0] == 100 and overlap[0, 2, 0] > 0 and overlap[0, 3, 2] > 0
    assert overlap[2, 0, 0] == 100 * chrf("aaaab", "aa")
    assert overlap[2, 0, 0] != 100 * chrf("aa", "aaaab")
    result = job._diagnostics(job._routes(panel.logits), flags)
    total = result["captured"]
    assert total["empty"] == 3 and total["first_token_stop"] == 1
    assert total["at_cap"] == 2 and total["stop_at_cap"] == 1 and total["capped"] == 1
    assert total["empty_or_capped"] == 4 and total["stopped"] == 544
    assert total["malformed"] == 6 and total["reserved"] == 2
    fields = ("replacement", "control", "marker", "decode_error", "unmapped", "internal_special")
    for name in fields:
        assert total[name] == 1
    assert result["routed"]["small"]["first_token_stop"] == 3
    assert result["routed"]["gated"]["by_delivery"]["amused"]["internal_special"] == 1
    assert result["routed"]["pair"]["capped"] == 3


@pytest.mark.parametrize("fault", ["wrong_stop", "gap", "negative", "outside", "count", "short"])
def test_structural_corruption_rejects_entire_panel(panel, fault):
    ids = panel.generated
    if fault == "wrong_stop":
        ids[0, 0, 0] = END
    elif fault == "gap":
        ids[1, 1, 3] = 55
    elif fault == "negative":
        ids[0, 1, 3] = -2
    elif fault == "outside":
        ids[1, 1, 0] = 248320
    elif fault == "count":
        panel.spoken["first_token_stop"] += 1
    else:
        ids[3, 2, 1] = 12
    with pytest.raises(ValueError):
        job._extent(ids, panel.spoken)


@pytest.mark.parametrize(
    "fault", ["arm", "classes", "delivery", "speaker", "rate", "logit", "batch", "replay"]
)
def test_acoustic_binding_failure(panel, fault):
    if fault == "arm":
        panel.logits.pop("late")
    elif fault == "classes":
        panel.heard["raw_columns"].reverse()
    elif fault == "delivery":
        panel.heard["delivery"].reverse()
    elif fault == "speaker":
        panel.speakers[0] = 1
    elif fault == "rate":
        panel.rates[[0, -1]] = panel.rates[[-1, 0]]
    elif fault == "logit":
        panel.logits["wide"][0, 0, 1] += 0.25
    elif fault == "batch":
        panel.heard["arms"]["pair"]["batch_max_abs"] = 0.051
    else:
        panel.heard["arms"]["small"]["exact_replays"] = 3
    with pytest.raises(ValueError):
        job._listener(panel.spec)


@pytest.mark.parametrize(
    "fault", ["numbers", "labels", "stops", "speaker", "rate", "id", "link", "order", "role",
              "refs", "scores", "token", "masked", "axis", "language"]
)
def test_no_join_on_provenance_or_axis_drift(panel, fault):
    audio = job._listener(panel.spec)
    group = panel.groups[0]
    if fault == "numbers":
        panel.numbers = panel.numbers[::-1]
    elif fault == "labels":
        panel.labels = panel.labels[::-1]
    elif fault == "stops":
        panel.stops = (END, STOP)
    elif fault == "speaker":
        group.identities["amused"].speaker = "unrelated"
    elif fault == "rate":
        group.identities["anger"].rate = 44100
    elif fault == "id":
        group.raw["id"] = "arctic_a0004"
    elif fault == "link":
        group.links["disgust"] = "changed"
    elif fault == "order":
        panel.groups.reverse()
    elif fault == "role":
        group.identities["neutral"].member_role = "amused"
    elif fault == "refs":
        panel.rows = panel.rows[::-1]
    elif fault == "scores":
        panel.scores[0, 4, 0] = -7
    elif fault == "token":
        panel.generated[0, 2, 0] += 1
    elif fault == "masked":
        panel.scores = np.ma.array(panel.scores, mask=False)
    elif fault == "axis":
        panel.scores = panel.scores.swapaxes(1, 2)
    else:
        row = panel.rows[0]
        reverse = language.Packed(row.number, row.prompt_ids, row.targets[::-1])
        panel.rows = (reverse, *panel.rows[1:])
    with pytest.raises(ValueError):
        job._language(panel.spec, audio)


def test_cli_never_discloses_input_text_on_failure(monkeypatch, capsys):
    def fail(**options):
        print("private")
        raise ValueError("AEQ score rejected: private")

    monkeypatch.setattr(job, "run", fail)
    with pytest.raises(SystemExit) as error:
        job.main(["--verify"])
    assert "private" not in str(error.value)
    output = capsys.readouterr()
    assert not output.out and not output.err
