import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from scripts import v6_aeq_source as source
from scripts import v6_sympatheia_lengths as prior


if TYPE_CHECKING:
    from scripts.v6_aeq_match import Group

PLAN = Path("experiments/encoder_v6/aeq_language_plan.json")
RESULT = PLAN.with_name("aeq_language.json")
TRAIN = Path("out/encoder_v6/tone/train_tone.npz")
TRAIN_SHA = "7f426c664c1d4aec65b687e08d3e597cb27128dd8bd7581beb3f5dc9880d8a0c"
DELIVERY = ("neutral", "amused", "anger")
FIELDS = tuple(source.CONDITIONS[name] + "_response" for name in DELIVERY)
GROUPS = 109
PROMPT_CAP, TARGET_CAP = 224, 192
END, START, STOP = 248044, 248045, 248046
CHAT = (START, STOP, START, STOP, START)
ROLE = r"(?:system|user|assistant|developer|tool|human|bot|speaker(?:\s*[ab12])?)"
LABEL = r"(?:neutral|amused|anger|angry|disgust|disgusted|happy|sad)"
MARKER = re.compile(
    rf"\b{LABEL}_(?:response|explanation)\b"
    rf"""|(?<!\w){ROLE}['"]?\s*[:=]"""
    rf"|^\s*{LABEL}\s*[:=]"
    r"""|\b(?:role|delivery|tone|emotion|label|condition)['"]?\s*[:=]\s*['"]?"""
    rf"(?:{ROLE}|{LABEL})\b"
    rf"|[<\[]\s*/?\s*(?:{ROLE}|{LABEL}|inst|sys|audio|think|tool_call|tool_response)\s*[>\]]"
    r"|\{#|#\}|%\}|\}\}",
    re.I | re.M,
)
Ids = tuple[int, ...]


@dataclass(frozen=True, slots=True, repr=False)
class Packed:
    number: int
    prompt_ids: Ids
    targets: tuple[Ids, Ids, Ids]


@dataclass(frozen=True, slots=True, repr=False)
class Training:
    prompts: frozenset[Ids]
    targets: frozenset[Ids]


class PreflightError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("AEQ language preflight blocked")


def _text(value):
    if (
        type(value) is not str
        or not prior.source.safe_text(value)
        or MARKER.search(unicodedata.normalize("NFKC", value))
    ):
        raise ValueError("Invalid supplied text")
    return value


def _fields(group):
    row = group.raw
    if (
        not group.joint
        or not group.full_id
        or type(group.number) is not int
        or group.number != source.number(row["id"])
        or source.normalized(group.transcript) != source.normalized(row["text"])
    ):
        raise ValueError("Unaligned group")
    context = row["contexts"]
    return context["Context"], row["text"], tuple(context[key] for key in FIELDS)


def _ids(items, *, prompt=False):
    result = tuple(items)
    limit = 248320 if prompt else END
    if not result or any(type(i) is not int or not 0 <= i < limit for i in result):
        raise ValueError("Invalid token IDs")
    if prompt:
        markers = tuple(i for i in result if i in (START, STOP))
        if (
            prior.source.RESERVED.intersection(result)
            or result[0] != START
            or markers != CHAT
        ):
            raise ValueError("Expected a single user turn without padding or audio")
    return result


def _render(render, query):
    return _ids(
        render(system_prompt=prior.CFG["system"], history=[], user_text=query, num_audio_tokens=0),
        prompt=True,
    )


def _overlap(training, render, encode, context, script, replies, packed):
    query = context + "\n\n" + script
    return {
        "prompt_in_train_prompts": int(packed.prompt_ids in training.prompts),
        "script_in_train_prompts": int(_render(render, script) in training.prompts),
        "context_in_train_prompts": int(_render(render, context) in training.prompts),
        "target_in_train_prompts": sum(
            _render(render, text) in training.prompts for text in replies
        ),
        "user_in_train_targets": sum(
            _ids(encode(text)) in training.targets for text in (context, script, query)
        ),
        "target_in_train_targets": sum(ids[:-1] in training.targets for ids in packed.targets),
    }


def _lengths(values, cap):
    return {
        "cap": cap,
        "count": len(values),
        "max": max(values, default=0),
        "total": sum(values),
        "over_cap": sum(n > cap for n in values),
    }


def fingerprint(rows: Sequence[Packed]) -> str:
    if len(rows) != GROUPS:
        raise ValueError("Expected the complete ordered AEQ token panel")
    items = [(row.number, row.prompt_ids, row.targets) for row in rows]
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode("ascii")).hexdigest()


def _pack(groups, render, encode, stops, *, training=None):
    if (
        not isinstance(groups, (list, tuple))
        or len(groups) != GROUPS
        or not callable(render)
        or not callable(encode)
        or not isinstance(stops, (tuple, list))
        or any(type(i) is not int for i in stops)
        or tuple(stops) != (STOP, END)
    ):
        raise PreflightError({"passed": False, "failures": {"cohort_or_interface": 1}})

    failures, overlap = Counter(), Counter()
    prompts, queries, contexts, scripts = set(), set(), set(), set()
    rows, sizes, answers, observed = [], [], [], []
    previous = 0
    for group in groups:
        try:
            context, script, replies = _fields(group)
        except Exception:
            failures["source_alignment"] += 1
            continue
        try:
            _text(context)
            _text(script)
        except ValueError:
            failures["prompt_text_or_marker"] += 1
            continue
        try:
            for text in replies:
                _text(text)
        except ValueError:
            failures["response_text_or_marker"] += 1
            continue
        if group.number <= previous:
            failures["script_order"] += 1
        previous = group.number
        query = context + "\n\n" + script
        key, context_key, script_key = map(source.normalized, (query, context, script))
        normalized = tuple(map(source.normalized, replies))
        if key in queries or context_key in contexts or script_key in scripts:
            failures["duplicate_source"] += 1
        queries.add(key)
        contexts.add(context_key)
        scripts.add(script_key)
        if len(set(normalized)) != 3:
            failures["duplicate_reference"] += 1
        if any(f" {target} " in f" {key} " for target in normalized):
            failures["copied_reference"] += 1
        observed.append((key, normalized))

        try:
            prompt = _render(render, query)
            targets = tuple((*_ids(encode(text)), STOP) for text in replies)
        except Exception:
            failures["tokenization"] += 1
            continue
        rows.append(Packed(group.number, prompt, targets))
        sizes.append(len(prompt))
        answers.extend(map(len, targets))
        if len(prompt) > PROMPT_CAP or max(map(len, targets)) > TARGET_CAP:
            failures["length"] += 1
        if prompt in prompts:
            failures["duplicate_prompt_ids"] += 1
        prompts.add(prompt)
        if len(set(targets)) != 3:
            failures["duplicate_target_ids"] += 1
        if training is not None:
            try:
                hits = _overlap(training, render, encode, context, script, replies, rows[-1])
            except Exception:
                failures["comparison"] += 1
            else:
                overlap.update(hits)
                if any(hits.values()):
                    failures["training_overlap"] += 1

    occurrences = Counter(t for _, refs in observed for t in set(refs))
    cross_copies = sum(
        any(other != key and f" {target} " in f" {other} " for other in queries)
        for key, refs in observed for target in refs
    )
    report = {
        "passed": not failures and len(rows) == GROUPS,
        "groups": len(groups),
        "encoded_groups": len(rows),
        "prompt": _lengths(sizes, PROMPT_CAP),
        "targets": _lengths(answers, TARGET_CAP),
        "overlength_groups": failures["length"],
        "cross_script_repeated_references": sum(n > 1 for n in occurrences.values()),
        "references_in_other_prompts": cross_copies,
        "overlap": dict(overlap) if training is not None else None,
        "failures": dict(sorted(failures.items())),
    }
    if not report["passed"]:
        raise PreflightError(report)
    report["language_sha256"] = fingerprint(rows)
    return tuple(rows), report


def pack(
    groups: Sequence["Group"],
    render: Callable[..., Sequence[int]],
    encode: Callable[[str], Sequence[int]],
    stops: Sequence[int],
) -> tuple[Packed, ...]:
    return _pack(groups, render, encode, stops)[0]


def _unpadded(row):
    values = row.tolist()
    end = values.index(-1) if -1 in values else len(values)
    if not end or any(i != -1 for i in values[end:]):
        raise ValueError("Unexpected training padding")
    return values[:end]


def _training():
    import numpy as np

    if TRAIN.resolve(strict=True) != TRAIN.absolute():
        raise ValueError("Unexpected training path")
    with TRAIN.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("Training payload changed")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if sorted(archive.files) != ["prompts", "shuffled", "targets"]:
                raise ValueError("Changed training fields")
            prompts, targets = archive["prompts"], archive["targets"]
    if (
        prompts.shape != (271, PROMPT_CAP)
        or targets.shape != (271, 4, TARGET_CAP)
        or prompts.dtype != np.int64
        or targets.dtype != np.int64
    ):
        raise ValueError("Unexpected training dimensions")
    prior_prompts = frozenset(_ids(_unpadded(row), prompt=True) for row in prompts)
    prior_targets = set()
    for row in targets.reshape(-1, TARGET_CAP):
        ids = _unpadded(row)
        if ids[-1] != STOP:
            raise ValueError("Missing training stop")
        prior_targets.add(_ids(ids[:-1]))
    if len(prior_prompts) != 271:
        raise ValueError("Repeated training prompt")
    return Training(prior_prompts, frozenset(prior_targets))


def _manifest():
    files = (
        PLAN,
        Path("scripts/v6_aeq_language.py"),
        Path("tests/test_v6_aeq_language.py"),
        PLAN.with_name("aeq_f64.json"),
        prior.DESIGN,
    )
    hashes = {str(p): prior.sha(p) for p in files}
    plan = json.loads(PLAN.read_bytes(), object_pairs_hook=source.unique)
    if (
        plan["system"] != prior.CFG["system"]
        or plan["delivery"] != list(DELIVERY)
        or plan["response_fields"] != list(FIELDS)
        or plan["stops"] != [STOP, END]
        or plan["groups"] != GROUPS
        or plan["prompt_cap"] != PROMPT_CAP
        or prior.CFG["prompt"] != PROMPT_CAP
        or plan["target_cap"] != TARGET_CAP
        or plan["tokenizer_revision"] != prior.CFG["backbone"]["revision"]
        or plan["input"]["separator"] != "\n\n"
        or plan["training"]["sha256"] != TRAIN_SHA
        or plan["training"]["file"] != str(TRAIN)
        or any(prior.sha(name) != digest for name, digest in prior.CFG["pins"].items())
    ):
        raise ValueError("Changed AEQ text preregistration or dependencies")
    return hashes


def _payload(report):
    return (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def audit():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from scripts import v6_aeq_f64 as proof

    files = _manifest()
    receipt, groups = proof.collect()
    if _payload(receipt) != proof.RESULT.read_bytes():
        raise ValueError("AEQ identity receipt changed")
    training = _training()

    from scripts import v6_reply_data as data

    if (
        data.FROZEN != prior.CFG["backbone"]
        or data.PLAN["decoding"]["stopping"] != prior.CFG["stops"]
    ):
        raise ValueError("Changed tokenizer settings")
    render, encode, stops = data.tokenizer()
    vocab = render.args[0]

    def checked(text):
        return prior.verified_ids(
            text,
            encode,
            lambda ids: vocab.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
        )

    try:
        _, summary = _pack(groups, render, checked, stops, training=training)
    except PreflightError as error:
        summary = error.report
    return {
        "study": "aeq_language",
        "schema": 1,
        "files": files,
        "training_sha256": TRAIN_SHA,
        "tokenizer": data.qd.vocabulary_pins(),
        "model_access": False,
        "scoring": False,
        **summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if RESULT.is_symlink() or RESULT.is_file() != args.verify:
        raise SystemExit("Expected a fresh audit destination or existing verification receipt")
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            report = audit()
        payload = _payload(report)
        if args.verify:
            if RESULT.read_bytes() != payload:
                raise ValueError("Receipt changed")
        else:
            with RESULT.open("xb") as file:
                if file.write(payload) != len(payload):
                    raise OSError("Incomplete receipt")
    except Exception:
        raise SystemExit("AEQ language audit or receipt verification failed") from None
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if not report["passed"]:
        raise SystemExit("AEQ text panel blocked")


if __name__ == "__main__":
    main()
