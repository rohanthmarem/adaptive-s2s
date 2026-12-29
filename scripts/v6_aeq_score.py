from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import unicodedata
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version

import numpy as np

from inkling_duplex.tone_router import route_tone
from scripts import v6_aeq_listen as listen
from scripts import v6_aeq_metrics as metrics


BASE = listen.BASE
PLAN = listen.PLAN.with_name("aeq_score_plan.json")
REGISTERED = "c4ce7479e79fb724a9ee13e5ed581dfb698a4a630b6f9b7e30b5fedd60422910"
ACOUSTIC = PLAN.with_name("aeq_acoustic_test.json")
RESULT = PLAN.with_name("aeq_test.json")
IMPLEMENTATION = ("scripts/v6_aeq_score.py", "tests/test_v6_aeq_score.py")
N = metrics.SCRIPTS
ARMS = listen.ARMS
DELIVERY = metrics.DELIVERY
LABELS = (*metrics.TONE_LABELS, "zero")
STOPS = (248046, 248044)
CAP = 192
CONTROLS = {"true_cue": [0, 1, 3], "neutral_only": [0, 0, 0], "no_tone": [4, 4, 4]}
RAW_CODES = (3, 0, 0, 1, 0, 2, 0, 0)
MARKERS = ("<|", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__")
TEXT_FLAGS = (
    "empty", "malformed", "internal_special", "reserved", "unmapped", "decode_error",
    "replacement", "control", "marker",
)


class ScoreError(ValueError):
    pass


def _check(ok, why):
    if not ok:
        raise ScoreError(f"AEQ score rejected: {why}")


def _committed(path):
    raw = listen._bytes(path)
    name = path.relative_to(BASE).as_posix()
    _check(raw == subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=BASE), name)
    return raw


def _digest(items):
    return listen._sha(listen._json(items))


def _pinned():
    raw = _committed(PLAN)
    _check(listen._sha(raw) == REGISTERED, "registration")
    spec = json.loads(raw)
    for path, expected in spec["sha256"].items():
        _check(listen._sha(listen._bytes(BASE / path)) == expected, "source drift")
    keys = spec["assembly"]
    routing = spec["routing"]
    refs = spec["references"]
    _check(
        keys["scripts"] == listen.GROUPS == N
        and keys["focus"] == metrics.FOCUS
        and keys["listener_arms"] == list(ARMS)
        and keys["delivery"] == keys["teacher_columns"] == list(DELIVERY) == list(listen.DELIVERY)
        and keys["listener_columns"] == list(listen.COLUMNS) == list(metrics.AFFECT_LABELS)
        and keys["reply_codes"] == list(LABELS)
        and routing["controls"] == CONTROLS and routing["raw_to_reply"] == list(RAW_CODES)
        and metrics.ROUTED == CONTROLS["true_cue"]
        and metrics.MARGIN == spec["statistics"]["margin"]
        and refs["markers"] == list(MARKERS) and refs["stops"] == list(STOPS)
        and refs["max_tokens"] == CAP,
        "axes or settings",
    )
    files = {name: listen._sha(_committed(BASE / name)) for name in IMPLEMENTATION}
    return spec, files


@dataclass(frozen=True, repr=False)
class Observations:
    logits: dict
    speakers: np.ndarray
    rates: np.ndarray
    receipt: dict
    digest: str


def _listener(spec):
    raw = _committed(listen.RESULT)
    receipt = json.loads(raw)
    digest = listen._sha(raw)
    logits, speakers, rates = listen.load(expected_sha256=digest)
    metrics._validate(logits, None, None, speakers)
    metrics._array(rates, np.int64, (N, 3))
    _check(
        receipt["study"] == "aeq_listen"
        and receipt["plan_sha256"] == spec["sha256"][listen.PLAN.relative_to(BASE).as_posix()]
        and receipt["groups"] == N and receipt["inputs"] == N * 3
        and receipt["original_links"] == N * 4 and receipt["primary"] == metrics.FOCUS
        and receipt["delivery"] == list(DELIVERY) and receipt["raw_columns"] == list(listen.COLUMNS)
        and set(logits) == set(receipt["arms"]) == set(ARMS)
        and set(speakers.flat) == set(range(4)) and set(rates.flat) == set(listen.RATES)
        and tuple((rates == 16000).sum(0)) == listen.NATIVE
        and listen._sha(speakers.tobytes()) == receipt["speakers_sha256"]
        and listen._sha(rates.tobytes()) == receipt["rates_sha256"],
        "listener panel",
    )
    for arm in ARMS:
        proof = receipt["arms"][arm]
        _check(
            proof["captures"] == 3 * N and proof["exact_replays"] == 4
            and 0 <= proof["batch_max_abs"] <= listen.BATCH_LIMIT
            and proof["logits_sha256"] == listen._sha(logits[arm].tobytes()),
            "listener seal",
        )
    return Observations(logits, speakers, rates, receipt, digest)


def _acoustic(spec, files, audio):
    seal = audio.receipt
    pins = json.loads(listen._bytes(listen.PLAN))["sha256"]
    return {
        "study": "aeq_acoustic_test",
        "schema": 1,
        "scope": spec["scope"],
        "provenance": {
            "dataset": spec["source"],
            "revision": spec["revision"],
            "population": spec["population"],
            "plan_sha256": REGISTERED,
            "implementation": files,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "f64_sha256": pins["experiments/encoder_v6/aeq_f64.json"],
            "language_preflight_sha256": pins["experiments/encoder_v6/aeq_language.json"],
            "metrics_plan_sha256": spec["sha256"]["experiments/encoder_v6/aeq_metrics_plan.json"],
            "listen_plan_sha256": seal["plan_sha256"],
            "listen_sha256": audio.digest,
            "listener_models": {k: row["model_sha256"] for k, row in seal["arms"].items()},
            **{k: seal[k] for k in (
                "index_sha256", "numbers_sha256", "origins_sha256", "source_sha256",
                "pcm_sha256", "speakers_sha256", "rates_sha256",
            )},
        },
        "acoustic": metrics.evaluate(audio.logits, None, None, audio.speakers, audio.rates),
    }


def _alignment(groups, numbers, audio):
    from scripts import v6_aeq_source as source

    metrics._array(numbers, np.int64, (N,))
    _check(
        len(groups) == N and numbers[0] > 0 and (numbers[1:] > numbers[:-1]).all()
        and _digest(numbers.tolist()) == audio.receipt["numbers_sha256"],
        "script numbers",
    )
    roles = (*DELIVERY, "disgust")
    speakers, origins = {}, []
    for i, (number, group) in enumerate(zip(numbers.tolist(), groups, strict=True)):
        _check(
            number == group.number == source.number(group.raw["id"])
            and group.full_id and group.joint
            and set(group.identities) == set(group.links) == set(roles),
            "script identity",
        )
        for j, role in enumerate(roles):
            record = group.identities[role]
            _check(
                record.member_id == number and record.member_role == record.archive_role == role
                and record.speaker and not record.issues and record.matches == 1
                and record.rate in listen.RATES and record.frames > 0,
                "delivery identity",
            )
            origins.append([
                number, role, group.links[role], record.speaker, record.rate, record.frames,
            ])
            if role in DELIVERY:
                code = speakers.setdefault(record.speaker, len(speakers))
                _check(
                    audio.speakers[i, j] == code and audio.rates[i, j] == record.rate,
                    "voice or rate alignment",
                )
    _check(
        len(speakers) == 4 and len({item[2] for item in origins}) == N * 4
        and _digest(origins) == audio.receipt["origins_sha256"],
        "ordered recording links",
    )


def _packed(groups):
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
    )
    from scripts import v6_aeq_language as language
    from scripts import v6_aeq_reply as reply
    from scripts import v6_reply_data as data

    render, _, stops = data.tokenizer()
    vocab = render.args[0]
    rows = reply._pack(groups, render, vocab, stops, language.prior.CFG["system"], reply.CONTEXT)
    return rows, vocab


def _language(spec, audio):
    from scripts import v6_aeq_language as language
    from scripts import v6_aeq_reply as reply

    raw = _committed(reply.RESULT)
    digest = listen._sha(raw)
    proof = json.loads(raw)
    scores, generated, numbers, labels, stops = reply.load(expected_sha256=digest)
    metrics._array(scores, np.float64, (N, 5, 3))
    metrics._array(generated, np.int64, (N, 5, CAP))
    metrics._array(numbers, np.int64, (N,))
    _check(
        proof["study"] == "aeq_reply" and proof["prompts"] == N and proof["replayed"] == 3
        and proof["plan_sha256"] == spec["sha256"][reply.PLAN.relative_to(BASE).as_posix()]
        and proof["language_sha256"] == spec["assembly"]["language_sha256"] == reply.LANGUAGE
        and proof["numbers_sha256"] == audio.receipt["numbers_sha256"] == _digest(numbers.tolist())
        and proof["teacher_scores"] == scores.size and proof["generations"] == N * 5
        and proof["cap"] == CAP and proof["scores_sha256"] == listen._sha(scores.tobytes())
        and proof["generated_sha256"] == listen._sha(generated.tobytes())
        and (scores <= 0).all() and stops == STOPS and labels == LABELS
        and language.DELIVERY == DELIVERY,
        "language seal or axes",
    )
    groups = reply._source()
    _alignment(groups, numbers, audio)
    rows, vocab = _packed(groups)
    _check(
        [row.number for row in rows] == numbers.tolist()
        and language.fingerprint(rows) == proof["language_sha256"],
        "repacked rows",
    )
    return proof, digest, rows, vocab, scores, generated


def _candidate(vocab, tokens, special, decode):
    from scripts import v6_tone_metrics as tone

    failed = False
    raw = ""

    def remember(ids):
        nonlocal raw
        raw = decode(ids)
        return raw

    errors = (ValueError, OverflowError, LookupError, TypeError, RuntimeError)
    try:
        text = tone._text(tokens, remember)
    except errors:
        raw = text = ""
        failed = True
    try:
        entries = vocab.convert_ids_to_tokens(tokens, skip_special_tokens=False) if tokens else []
        unmapped = len(entries) != len(tokens) or any(t is None for t in entries)
    except errors:
        unmapped = True
    issues = {
        "internal_special": not special.isdisjoint(tokens),
        "unmapped": unmapped,
        "decode_error": failed,
        "replacement": "\ufffd" in raw,
        "control": any(
            c not in "\t\r\n" and unicodedata.category(c) in ("Cc", "Cs") for c in raw
        ),
        "marker": any(marker in raw for marker in MARKERS),
    }
    return text, {
        "malformed": any(issues.values()),
        "empty": not text,
        "reserved": any(token >= STOPS[1] for token in tokens),
        **issues,
    }


def _extent(generated, proof):
    from scripts import v6_tone_metrics as tone

    metrics._array(generated, np.int64, (N, 5, CAP))
    lengths, stopped = tone._lengths(generated, STOPS)
    used = lengths + stopped
    flags = {
        "at_cap": used == CAP,
        "stop_at_cap": stopped & (used == CAP),
        "stopped": stopped,
        "first_token_stop": stopped & (lengths == 0),
        "capped": ~stopped,
    }
    _check(
        int(used.sum()) == proof["tokens_including_stop"]
        and all(int(mask.sum()) == proof[name] for name, mask in flags.items() if name != "capped")
        and int(flags["capped"].sum()) == proof["cap_without_stop"],
        "terminal or cap counts",
    )
    return lengths, flags


def _overlap(rows, vocab, generated, proof):
    from scripts import v6_tone_metrics as tone
    from scripts import v6_translate_metrics as translation

    lengths, flags = _extent(generated, proof)
    flags.update({key: np.zeros_like(lengths, dtype=bool) for key in TEXT_FLAGS})
    special = set(vocab.all_special_ids)
    special.update(i for i, token in vocab.added_tokens_decoder.items() if token.special)
    _check(set(STOPS) <= special, "tokenizer stops")
    decode = partial(vocab.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    overlap = np.zeros((N, 5, 3), dtype=np.float64)
    for i, (row, sequences) in enumerate(zip(rows, generated, strict=True)):
        _check(
            len(row.targets) == 3 and len(set(row.targets)) == 3
            and all(
                2 <= len(t) <= CAP and t[-1] == STOPS[0]
                and all(0 <= token < STOPS[1] for token in t[:-1]) for t in row.targets
            ),
            "reference extents",
        )
        references = [tone._text(list(t[:-1]), decode) for t in row.targets]
        _check(all(references), "blank reference")
        try:
            for j, seq in enumerate(sequences):
                tokens = seq[:lengths[i, j]].tolist()
                text, values = _candidate(vocab, tokens, special, decode)
                for name, flag in values.items():
                    flags[name][i, j] = flag
                if text:
                    overlap[i, j] = [100 * translation.chrf(text, ref) for ref in references]
        finally:
            translation.grams.cache_clear()
    flags["empty_or_capped"] = flags["empty"] | flags["capped"]
    return overlap, flags


def _routes(logits):
    _check(set(logits) == set(ARMS), "listener arms")
    routes = {}
    for name in ARMS:
        x = logits[name]
        metrics._array(x, np.float32, (N, 3, 8))
        codes = route_tone(x.reshape(-1, 8)).codes.reshape(N, 3)
        metrics._array(codes, np.int64, (N, 3))
        _check(
            np.array_equal(codes, np.asarray(RAW_CODES)[x.argmax(-1)]),
            "hard routing drift",
        )
        routes[name] = codes
    for name, codes in CONTROLS.items():
        routes[name] = np.broadcast_to(np.array(codes, dtype=np.int64), (N, 3))
    return routes


def _join(routes, scores, overlap):
    metrics._array(scores, np.float64, (N, 5, 3))
    metrics._array(overlap, np.float64, (N, 5, 3))
    _check(
        (scores <= 0).all() and (overlap >= 0).all() and (overlap <= 100).all()
        and set(routes) == set(ARMS) | set(CONTROLS),
        "joined panel",
    )
    likelihood, similarity = {}, {}
    for arm, codes in routes.items():
        metrics._array(codes, np.int64, (N, 3))
        if arm in ARMS:
            _check((codes >= 0).all() and (codes < 4).all(), "listener codes")
        else:
            _check((codes == CONTROLS[arm]).all(), "control codes")
        index = (np.arange(N)[:, None], codes)
        likelihood[arm] = scores[index]
        similarity[arm] = overlap[index]
    return likelihood, similarity


def _diagnostics(routes, flags):
    def counts(index):
        selected = flags["stopped"][index]
        return {
            "total": selected.size,
            **{key: int(mask[index].sum()) for key, mask in flags.items()},
        }

    routed = {}
    for arm, codes in routes.items():
        routed[arm] = counts((np.arange(N)[:, None], codes)) | {
            "by_delivery": {
                role: counts((np.arange(N), codes[:, j])) for j, role in enumerate(DELIVERY)
            }
        }
    return {
        "captured": counts(slice(None)),
        "by_code": {label: counts((slice(None), i)) for i, label in enumerate(LABELS)},
        "routed": routed,
    }


def _summaries(audio, likelihood, similarity):
    def subset(panel):
        return {arm: panel[arm] for arm in ARMS}

    same = metrics._validate(
        audio.logits, subset(likelihood), subset(similarity), audio.speakers
    )
    individual, paired, means = {}, {}, {}
    for arm, scores in likelihood.items():
        overlap = similarity[arm]
        clips, pairs = {}, {}
        metrics._rank("likelihood", scores, clips, pairs)
        metrics._rank("overlap", overlap, clips, pairs)
        pairs["joint_both"] = pairs["likelihood_both"] & pairs["overlap_both"]
        individual[arm], paired[arm] = clips, pairs
        means[arm] = {
            "log_probability": float(scores.diagonal(axis1=1, axis2=2).mean()),
            "chrF": float(overlap.diagonal(axis1=1, axis2=2).mean()),
        }
    populations = {"same": same, "cross": ~same, "all": np.ones_like(same)}
    matched = same & (audio.rates[:, metrics.FIRST] == audio.rates[:, metrics.SECOND])
    draws = metrics._draws()
    tables = {
        label: metrics._population(paired, mask, "pairs", metrics.PAIRS, draws)
        for label, mask in (populations | {"same_speaker_same_rate": matched}).items()
    }
    return {
        "individual": metrics._population(individual, np.ones_like(same), "clips", DELIVERY, draws),
        "populations": tables,
        "leave_one_speaker_out": metrics._omissions(
            audio.speakers, individual, paired, populations
        ),
        "mean_own_reference": means,
    }


def _full(spec, audio, acoustic):
    encoded = listen._pretty(acoustic)
    if ACOUSTIC.exists() or ACOUSTIC.is_symlink():
        _check(_result_bytes(ACOUSTIC) == encoded, "acoustic-only drift")
    proof, digest, rows, vocab, scores, generated = _language(spec, audio)
    overlap, flags = _overlap(rows, vocab, generated, proof)
    _check(set(flags) == set(spec["references"]["counts"]), "diagnostic flags")
    routes = _routes(audio.logits)
    likelihood, similarity = _join(routes, scores, overlap)
    capture = json.loads(listen._bytes(PLAN.with_name("aeq_reply_plan.json")))
    return {
        **acoustic,
        "study": "aeq_test",
        "acoustic_test_sha256": listen._sha(encoded),
        "reply_provenance": {
            "reply_sha256": digest,
            "reply_plan_sha256": proof["plan_sha256"],
            "context_sha256": capture["context_sha256"],
            "model": capture["model"]["name"],
            "revision": capture["model"]["revision"],
            "tensor_sha256": capture["model"]["tensor_sha256"],
            "MLX_ENABLE_TF32": capture["MLX_ENABLE_TF32"],
            "capture_sha256": proof["capture_sha256"],
            "replay_sha256": proof["replay_sha256"],
            "runtime_sha256": proof["runtime_sha256"],
            "language_sha256": proof["language_sha256"],
            "scores_sha256": proof["scores_sha256"],
            "generated_sha256": proof["generated_sha256"],
            "overlap_sha256": listen._sha(overlap.astype("<f8", copy=False).tobytes()),
            "codes_sha256": {
                arm: listen._sha(v.astype("<i8", copy=False).tobytes()) for arm, v in routes.items()
            },
            "tokenizers": version("tokenizers"),
            "transformers": version("transformers"),
        },
        "routing": spec["routing"],
        "statistics": spec["statistics"],
        "reply": _summaries(audio, likelihood, similarity),
        "generation": _diagnostics(routes, flags),
    }


def score(*, acoustic_only=False):
    spec, files = _pinned()
    audio = _listener(spec)
    acoustic = _acoustic(spec, files, audio)
    return acoustic if acoustic_only else _full(spec, audio, acoustic)


def _result_bytes(path):
    _check(
        path.is_file() and path.resolve() == path and 0 < path.stat().st_size <= 4 * 2**20,
        "missing, linked or oversized score",
    )
    return path.read_bytes()


def run(*, acoustic_only=False, verify=False):
    path = ACOUSTIC if acoustic_only else RESULT
    _check(not path.is_symlink() and path.exists() == verify, "expected new or verifiable result")
    report = score(acoustic_only=acoustic_only)
    data = listen._pretty(report)
    _check(len(data) <= 4 * 2**20, "oversized result")
    if not verify:
        listen._publish(path, data)
    _check(_result_bytes(path) == data, "frozen score mismatch")
    return {"study": report["study"], "verified": verify, "sha256": listen._sha(data)}


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--acoustic-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(acoustic_only=args.acoustic_only, verify=args.verify)
    except ScoreError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"AEQ score rejected ({type(exc).__name__})") from None
    print(listen._json(result).decode(), flush=True)


if __name__ == "__main__":
    main()
