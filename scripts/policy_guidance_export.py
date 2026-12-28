import argparse

from scripts import policy_delivery_common as prior
from scripts import policy_delivery_export as original
from scripts import policy_grid_common as grid
from scripts import policy_grid_export as previous
from scripts import policy_guidance_common as study
from scripts.policy_reply_mask import canonical, fingerprint, require, screened, sha
from scripts.policy_reply_score import words


def project(schedule, records, panel, train, prompts, old, receipt, specials, decode, validate):
    stamp = receipt["inputs"]
    stops = stamp["stops"]
    training, overlap = original.training(train)
    inputs, input_flags = original.training(prompts)
    require(
        len(panel) == len(schedule) == len(old.panel)
        and training == old.link["training"] and inputs == old.history["inputs"]
        and fingerprint(schedule) == stamp["schedule"]
        and len(records) == stamp["physical"] and fingerprint(records) == receipt["digest"],
        "Source ledger, schedule or training split changed",
    )
    novel, visible, echo = {}, {}, {}
    cells = {mode: [] for mode in study.NEW}
    for i, (meta, pair, assignment) in enumerate(zip(old.panel, panel, schedule, strict=True)):
        text = pair[0]["text"]
        require(
            len(pair) == 2 and all(
                x["split"] == "test" and x["text"] == text
                and fingerprint(x["utterance_id"]) == meta["unit"]
                and fingerprint(x["family_id"]) == meta["family"]
                and fingerprint(x["text"]) == meta["wording"]
                and grid.LABELS[meta["style"][side]] == x["delivery"]
                for side, x in enumerate(pair)
            )
            and input_flags(text) == old.history["input_overlap"][i]
            and set(assignment) == {"direct", "steered", "text"}
            and assignment["steered"][0] == assignment["text"],
            "Panel, input overlap or neutral alias mismatch",
        )
        _, own = original.training([text])
        for mode in study.NEW:
            row = []
            for request in assignment[mode]:
                value = records[request]
                if value != original.INTERRUPTED:
                    validate(value, stops)
                state = original.generation(value, text, visible, stops, specials, decode)
                row.append({"request": request, **state})
                key = state["key"]
                if key:
                    ident = grid.identity(meta["wording"], state)
                    display = visible[key]
                    echo[key] = own(display[1])
                    if ident not in old.known:
                        require(
                            novel.setdefault(ident, display) == display, "Token hash collision"
                        )
            cells[mode].append(row)
    return {
        "novel": novel,
        "linkage": {
            "cells": cells, "echo": echo,
            "overlap": {k: overlap(pair[1]) for k, pair in visible.items()},
        },
    }


def collect(upstream, tokenizer_type, old, receipt):
    data, src = upstream.data, upstream.infer.src
    require(tuple(upstream.probe.NAMES) == grid.LABELS, "Unexpected tone order")
    schedule, records = upstream.ledger("verify")
    panel = upstream.infer.roster()
    source = src.pairs(src.read_index(), src.DATA["totals"])
    language = data.read("language")
    excluded = set(language["inputs"]["train"]["over_limit"])
    included = [p for p in source["train"] if p[0]["utterance_id"] not in excluded]
    require(
        len(included) == language["inputs"]["train"]["pairs"]
        and language["tokenizer"] == data.reply.qd.vocabulary_pins()
        and language["stops"] == receipt["inputs"]["stops"],
        "Different training inventory or tokenizer",
    )
    tok = tokenizer_type.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    def decode(tokens):
        require(all(i < len(tok) for i in tokens), "Out-of-range token")
        return tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return project(
        schedule, records, panel, [x["teacher_response"] for p in included for x in p],
        [p[0]["text"] for p in included], old, receipt, set(tok.all_special_ids), decode,
        upstream.validate,
    )


def from_ledger(old, receipt):
    from transformers import AutoTokenizer

    from scripts import v6_delivery_guidance as upstream

    upstream.torch.set_num_threads(1)
    return collect(upstream, AutoTokenizer, old, receipt)


def decisions(old):
    table = old.history["choices"]
    choices = {name: [r[name] for r in table] for name in study.SELECTORS[:-2]}
    choices["requested"] = [k for pair in old.panel for k in pair["style"]]
    choices["swapped"] = [choices[study.MAIN][i ^ 1] for i in range(len(table))]
    require(
        all(
            len(row) == len(old.panel) * 2
            and all(type(k) is int and 0 <= k < len(grid.LABELS) for k in row)
            for row in choices.values()
        ),
        "Missing or invalid old code choices",
    )
    return choices


def selected(data, old):
    choices = decisions(old)
    result = {"plain": old.link["arms"]["text"], "uniform": old.link["arms"]["uniform"]}
    for mode, cells in {"existing": old.history["cells"], **data["cells"]}.items():
        for arm, codes in choices.items():
            result[f"{mode}.{arm}"] = [
                previous.status(cells[j // 2][k]) for j, k in enumerate(codes)
            ]
    result["text"] = [
        previous.status(row[0]) for row in data["cells"]["steered"] for _ in range(2)
    ]
    require(set(result) == set(study.ARMS), "Incomplete guidance comparison")
    return result


def reconcile(data, old, test):
    overlap = old.link["overlap"] | old.history["overlap"] | data["overlap"]
    rows = selected(data, old)
    require(set(rows) - {"uniform"} == set(test["arms"]), "Changed automated arm list")
    original.reconcile(
        {"linkage": {"arms": {k: rows[k] for k in test["arms"]}, "overlap": overlap}}, test
    )


def validate_projection(items, old, receipt, test):
    data, novel = items["linkage"], items["novel"]
    cells = data["cells"]
    stamp = receipt["inputs"]
    require(
        set(items) == set(study.FILES)
        and set(data) == {"cells", "echo", "overlap"} and set(cells) == set(study.NEW)
        and all(len(rows) == len(old.panel) for rows in cells.values())
        and all(previous.flags(x) for name in ("overlap", "echo") for x in data[name].values()),
        "Incomplete guidance cells or overlaps",
    )
    study.mask(novel, "content")
    prior_flags = old.link["overlap"] | old.history["overlap"]
    prior_words = {v[0]: v[3] for v in old.grades.values()}
    decoded = old.known.copy()
    needed, seen, jobs, schedule = set(), set(), {}, []
    for i, meta in enumerate(old.panel):
        assignment = {mode: [cell["request"] for cell in cells[mode][i]] for mode in study.NEW}
        ids = assignment["steered"] + assignment["direct"]
        require(
            all(len(row) == len(grid.LABELS) for row in assignment.values())
            and len(set(ids)) == len(ids) and all(map(prior.digest, ids)),
            "Duplicate or incomplete new requests",
        )
        schedule.append(assignment | {"text": assignment["steered"][0]})
        for mode in study.NEW:
            for cell in cells[mode][i]:
                state = previous.status(cell)
                key = state["key"]
                require(
                    set(state) == {"key", "tokens", "interrupted", "limited", "special", "marker"}
                    and all(
                        type(state[k]) is bool
                        for k in ("interrupted", "limited", "special", "marker")
                    )
                    and jobs.setdefault(cell["request"], state) == state
                    and (
                        (state["tokens"] is None and key is None
                         and not any(state[k] for k in ("limited", "special", "marker")))
                        if state["interrupted"] else prior.digest(state["tokens"])
                    )
                    and (key is not None or not state["marker"]),
                    "Invalid or inconsistent physical result",
                )
                ident = grid.sequence(meta["wording"], state)
                if ident:
                    require(decoded.setdefault(ident, state) == state, "Token decoding changed")
                if key is None:
                    continue
                require(
                    prior.digest(key) and key in data["overlap"] and key in data["echo"],
                    "Missing visible overlap",
                )
                seen.add(key)
                if ident not in old.known:
                    needed.add(ident)
                    require(ident in novel, "Missing masked reply")
                    display = novel[ident]
                    require(
                        fingerprint(display) == key and fingerprint(display[0]) == meta["wording"]
                        and screened(display[1]) == state["marker"]
                        and original.training([display[0]])[1](display[1]) == data["echo"][key]
                        and (
                            key not in prior_words
                            or prior_words[key] == fingerprint(words(display[1]))
                        ),
                        "Unbound or altered masked display",
                    )
                if key in prior_flags:
                    require(data["overlap"][key] == prior_flags[key], "Changed training overlap")
                if key in old.history["echo"]:
                    require(data["echo"][key] == old.history["echo"][key], "Changed echo flags")
    require(
        needed == set(novel) and seen == set(data["overlap"]) == set(data["echo"])
        and fingerprint(schedule) == stamp["schedule"] and len(jobs) == stamp["physical"]
        and sum(state["interrupted"] for state in jobs.values()) == receipt["failures"],
        "Different display, assignment or interruption inventory",
    )
    reconcile(data, old, test)


def publish(items, evidence, digests):
    files = {name: prior.encode(item) for name, item in items.items()}
    files["manifest"] = prior.encode({
        "evidence": evidence, **dict(zip(study.RECEIPTS, digests, strict=True)),
        "files": {name: sha(raw) for name, raw in files.items()},
    })
    study.ROOT.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        destination = study.ROOT / f"{name}.json"
        if destination.exists():
            require(destination.read_bytes() == raw, "Refusing to replace a changed projection")
        else:
            with destination.open("xb") as stream:
                stream.write(raw)
    return sha(files["manifest"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-sha256", required=True)
    parser.add_argument("--test-sha256", required=True)
    args = parser.parse_args()
    digests = args.predictions_sha256, args.test_sha256
    evidence = study.registration()
    receipt, test = study.ledger_binding(*digests)
    old = study.archive(receipt)
    items = from_ledger(old, receipt)
    validate_projection(items, old, receipt, test)
    require(
        evidence == study.registration() and (receipt, test) == study.ledger_binding(*digests),
        "Evidence changed during projection",
    )
    print(canonical({"manifest_sha256": publish(items, evidence, digests)}))


if __name__ == "__main__":
    main()
