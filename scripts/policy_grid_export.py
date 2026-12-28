import argparse

from scripts import policy_delivery_common as prior
from scripts import policy_delivery_export as original
from scripts import policy_grid_common as grid
from scripts.policy_reply_mask import canonical, fingerprint, require, screened, sha
from scripts.policy_reply_score import words


def previous(link):
    result = {}
    for rows in link["arms"].values():
        require(len(rows) == len(link["pairs"]) * 2, "Incomplete prior arm")
        for j, row in enumerate(rows):
            key = grid.sequence(link["pairs"][j // 2]["wording"], row)
            if key:
                require(result.setdefault(key, row) == row, "Inconsistent prior token identity")
    return result


def records(views, every, index, stops, validate):
    j = 2 * index
    require(
        every[j] == every[j + 1] and set(every[j]) == set(grid.LABELS)
        and len(set(every[j].values())) == len(grid.LABELS),
        "Inconsistent grid aliases",
    )
    for tone in grid.LABELS:
        payload = views[0][j][tone]
        for view in views:
            for row in (view[j], view[j + 1]):
                require(set(row) == set(grid.LABELS), "Missing tone")
                other = row[tone]
                if other != original.INTERRUPTED:
                    validate(other, stops)
                require(
                    (other == payload == original.INTERRUPTED)
                    or ("tokens" in other and other["tokens"] == payload.get("tokens")),
                    "Changed token sequence between aliases or reference variants",
                )
        yield every[j][tone], payload


def project(ledger, link, train, prompts, receipt, specials, decode, validate):
    views, stats, assignments, every, _, panel = ledger
    total = 2 * len(panel)
    require(
        len(views) == 2 and len(panel) == len(link["pairs"])
        and all(len(rows) == total for rows in [*views, assignments, every])
        and stats["physical"] == receipt["physical"]
        and stats["interrupted"] == receipt["failures"],
        "Incomplete verified grid",
    )
    known = previous(link)
    training, training_flags = original.training(train)
    inputs, input_flags = original.training(prompts)
    require(
        training == link["training"] and inputs["count"] * 2 == training["count"],
        "Training split changed",
    )
    cells, choices, input_overlap = [], [], []
    novel, visible, echo = {}, {}, {}
    for i, pair in enumerate(panel):
        meta = link["pairs"][i]
        text = pair[0]["text"]
        require(
            len(pair) == 2 and all(
                x["split"] == "test" and x["text"] == text
                and fingerprint(x["utterance_id"]) == meta["unit"]
                and fingerprint(x["family_id"]) == meta["family"]
                and fingerprint(x["text"]) == meta["wording"]
                and grid.LABELS[meta["style"][side]] == x["delivery"]
                for side, x in enumerate(pair)
            ),
            "Original matched script order changed",
        )
        input_overlap.append(input_flags(text))
        _, own = original.training([text])
        row = []
        for request, payload in records(views, every, i, receipt["stops"], validate):
            state = original.generation(
                payload, text, visible, receipt["stops"], specials, decode
            )
            row.append({"request": request, **state})
            if state["key"]:
                ident = grid.identity(meta["wording"], state)
                display = visible[state["key"]]
                echo[state["key"]] = own(display[1])
                if ident not in known:
                    require(novel.setdefault(ident, display) == display, "Changed novel tuple")
        cells.append(row)
        index = {state["request"]: j for j, state in enumerate(row)}
        for selected in assignments[2 * i : 2 * i + 2]:
            require(
                set(selected) == set(grid.PREDICTORS) and set(selected.values()) <= index.keys(),
                "Unknown or cross-script physical assignment",
            )
            choices.append({name: index[value] for name, value in selected.items()})
    return {
        "novel": novel,
        "linkage": {
            "cells": cells, "choices": choices, "inputs": inputs, "input_overlap": input_overlap,
            "echo": echo, "overlap": {k: training_flags(v[1]) for k, v in visible.items()},
        },
    }


def collect(upstream, tokenizer_type, link, receipt):
    data, src = upstream.data, upstream.infer.src
    require(tuple(upstream.probe.NAMES) == grid.LABELS, "Unexpected tone order")
    ledger = upstream.ledger("verify")
    source = src.pairs(src.read_index(), src.DATA["totals"])
    language = data.read("language")
    excluded = set(language["inputs"]["train"]["over_limit"])
    included = [p for p in source["train"] if p[0]["utterance_id"] not in excluded]
    require(
        len(included) == language["inputs"]["train"]["pairs"]
        and language["tokenizer"] == data.reply.qd.vocabulary_pins()
        and language["stops"] == receipt["stops"],
        "Different training inventory or tokenizer",
    )
    tok = tokenizer_type.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    def decode(tokens):
        require(all(i < len(tok) for i in tokens), "Out-of-range token")
        return tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return project(
        ledger, link, [x["teacher_response"] for p in included for x in p],
        [p[0]["text"] for p in included], receipt, set(tok.all_special_ids), decode,
        upstream.infer.validate,
    )


def from_ledger(link, receipt):
    from transformers import AutoTokenizer

    from scripts import v6_delivery_pool_grid as upstream

    upstream.torch.set_num_threads(1)
    return collect(upstream, AutoTokenizer, link, receipt)


def flags(values):
    return isinstance(values, list) and len(values) == 3 and all(type(x) is bool for x in values)


def status(cell):
    return {k: value for k, value in cell.items() if k != "request"}


def validate_projection(items, old, link, receipt):
    data, novel = items["linkage"], items["novel"]
    cells, choices = data["cells"], data["choices"]
    panel = link["pairs"]
    require(
        set(items) == set(grid.FILES)
        and set(data) == {"cells", "choices", "inputs", "input_overlap", "echo", "overlap"}
        and len(cells) == len(data["input_overlap"]) == len(panel)
        and len(choices) == 2 * len(panel)
        and set(data["inputs"]) == {"count", "distinct", "digest"}
        and 0 < data["inputs"]["distinct"] <= data["inputs"]["count"]
        and prior.digest(data["inputs"]["digest"])
        and data["inputs"]["count"] * 2 == link["training"]["count"]
        and all(flags(x) for x in data["input_overlap"])
        and all(flags(x) for name in ("overlap", "echo") for x in data[name].values()),
        "Bad grid dimensions or overlap inventory",
    )
    grid.mask(novel, "content")
    known = previous(link)
    decoded = known.copy()
    prior_words = {row[0]: row[3] for row in old["case_support"]["responses"]}
    requests, selected = [], []
    jobs, seen, needed = {}, set(), set()
    for i, (meta, row) in enumerate(zip(panel, cells, strict=True)):
        ids = [state["request"] for state in row]
        require(
            len(ids) == len(set(ids)) == len(grid.LABELS) and all(map(prior.digest, ids)),
            "Missing or repeated tone request",
        )
        requests.append(ids)
        for side in range(2):
            j = 2 * i + side
            choice = choices[j]
            require(
                set(choice) == set(grid.PREDICTORS)
                and all(type(k) is int and 0 <= k < len(ids) for k in choice.values())
                and choice[grid.HARD] == meta["hard"][side]
                and status(row[choice[grid.HARD]]) == link["arms"]["hard_wide"][j],
                "Incorrect arm or changed original hard reply",
            )
            selected.append({arm: ids[k] for arm, k in choice.items()})
        for cell in row:
            state = status(cell)
            key = state["key"]
            payload = state | {"key": key is not None}
            require(
                set(state) == {"key", "tokens", "interrupted", "limited", "special", "marker"}
                and all(
                    type(state[k]) is bool for k in ("interrupted", "limited", "special", "marker")
                )
                and jobs.setdefault(cell["request"], payload) == payload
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
                require(decoded.setdefault(ident, state) == state, "Inconsistent token decoding")
            if key is None:
                continue
            require(
                prior.digest(key) and key in data["overlap"] and key in data["echo"],
                "Invalid reply identity or missing overlap flags",
            )
            seen.add(key)
            if ident not in known:
                needed.add(ident)
                require(ident in novel, "Missing novel grade target")
                display = novel[ident]
                require(
                    fingerprint(display) == key and fingerprint(display[0]) == meta["wording"]
                    and screened(display[1]) == state["marker"]
                    and original.training([display[0]])[1](display[1]) == data["echo"][key]
                    and (
                        key not in prior_words or prior_words[key] == fingerprint(words(display[1]))
                    ),
                    "Unbound or modified display text",
                )
            if key in prior_words:
                require(data["overlap"][key] == link["overlap"][key], "Changed training overlap")
    require(
        needed == set(novel) and seen == set(data["overlap"]) == set(data["echo"])
        and fingerprint(requests) == receipt["grid"]
        and fingerprint(selected) == receipt["assignment"]
        and len(jobs) == receipt["physical"] == sum(receipt["counts"].values()) + receipt["new"]
        and set(receipt["counts"]) <= {"predictions", "requested"}
        and sum(state["interrupted"] for state in jobs.values()) == receipt["failures"]
        and 0 <= receipt["previous_failures"] <= receipt["failures"],
        "Grid, assignment, alias, or interruption discrepancy",
    )


def publish(items, evidence, released):
    files = {name: prior.encode(item) for name, item in items.items()}
    files["manifest"] = prior.encode({
        "evidence": evidence, "pool_grid": released,
        "files": {name: sha(raw) for name, raw in files.items()},
    })
    grid.ROOT.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        destination = grid.ROOT / f"{name}.json"
        if destination.exists():
            require(destination.read_bytes() == raw, "Refusing to replace a changed projection")
        else:
            with destination.open("xb") as stream:
                stream.write(raw)
    return sha(files["manifest"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-sha256", required=True)
    args = parser.parse_args()
    evidence = grid.registration()
    receipt = grid.ledger_binding(args.grid_sha256)
    old, link = grid.archive()
    items = from_ledger(link, receipt)
    validate_projection(items, old, link, receipt)
    require(
        evidence == grid.registration() and receipt == grid.ledger_binding(args.grid_sha256),
        "Evidence changed during projection",
    )
    print(canonical({"manifest_sha256": publish(items, evidence, args.grid_sha256)}))


if __name__ == "__main__":
    main()
