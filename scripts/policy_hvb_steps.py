from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict

from scripts import policy_hvb_data as data
from scripts import policy_hvb_fit as fit
from scripts import policy_hvb_score as score
from scripts import policy_hvb_views as views
from scripts import policy_spokenwoz as files


def selected(batch, offset, wanted):
    import pyarrow as pa

    if batch.num_columns != 1:
        raise ValueError("Unexpected projection")
    indices = [i for i in range(batch.num_rows) if offset + i in wanted]
    if indices:
        filtered = batch.column(0).take(pa.array(indices, type=pa.int64()))
        for i, value in zip(indices, filtered.to_pylist(), strict=True):
            yield offset + i, value


def column(work, field, locations, check):
    if field not in ("text", "audio", "dialog_acts"):
        raise ValueError("Forbidden source field")
    by_file = defaultdict(set)
    for shard, index in locations:
        by_file[shard].add(index)
    found = {}
    for path in data.shard_paths(work):
        wanted = by_file.get(path.name)
        if not wanted:
            continue
        with data.opened(path, check) as parquet:
            offset = 0
            for batch in parquet.iter_batches(
                batch_size=64 if field == "audio" else 256, columns=[field], use_threads=False,
            ):
                check()
                for index, value in selected(batch, offset, wanted):
                    address = (path.name, index)
                    if address in found:
                        raise ValueError("Duplicate source index")
                    if field == "audio":
                        try:
                            value = views.suffix(value.get("bytes") if isinstance(value, dict) else None, locations[address])
                        except views.InvalidAudio as exc:
                            value = str(exc)
                    elif field == "text":
                        value = fit.normalized(value or "")
                    found[address] = value
                offset += batch.num_rows
            if offset != parquet.metadata.num_rows:
                raise ValueError("Short source column")
    if found.keys() != set(locations):
        raise ValueError("Incomplete row selection")
    return found


def query(a, words):
    if (not a.history or a.previous.role != "agent" or a.current.role != "caller"
            or a.agent == a.caller or a.elapsed < 0 or a.count < 1
            or any(s.end > a.current.start or s.issue != a.issue for s in (*a.history, a.previous))):
        raise ValueError("Noncausal prompt")
    return fit.Query(
        token=a.token, issue=data.key(["issue", a.issue]), caller=data.key(["person", a.caller]),
        agent=data.key(["person", a.agent]), source=a.current.source,
        current=words[a.current.loc], previous=words[a.previous.loc],
        history=tuple((r.role, words[r.loc]) for r in a.history),
        duration=a.current.duration, gap=a.current.start - a.history[-1].end,
        elapsed=a.elapsed, count=a.count, previous_ms=a.previous.duration,
        previous_gap=a.current.start - a.previous.end, recent_ms=sum(r.duration for r in a.history),
    )


def duplicates(values):
    sets = {side: set(v) for side, v in values.items()}
    common = sets["fit"] & sets["held"]
    return {
        "cross": len(common), "cross_rows": {s: sum(v in common for v in values[s]) for s in data.SIDES},
        "within_repeated_rows": {s: len(values[s]) - len(sets[s]) for s in data.SIDES},
    }


def seal_inputs(work, queries, clips, verify):
    full, suffixes, words, sizes = {}, {}, {}, {}
    for side, items in queries.items():
        full[side] = [clips[q.token][1] for q in items]
        suffixes[side] = [data.digest(clips[q.token][0]) for q in items]
        words[side] = [fit.words(q.current) for q in items if fit.words(q.current)]
        sizes[side] = [len(clips[q.token][0]) // 2 for q in items]
    copies = {"full": duplicates(full), "suffix": duplicates(suffixes), "words": duplicates(words)}
    report = {
        "rows": {s: len(queries[s]) for s in data.SIDES},
        "empty_words": {s: len(queries[s]) - len(words[s]) for s in data.SIDES},
        "pcm_samples": {s: sum(sizes[s]) for s in data.SIDES},
        "duplicates": copies, "full_pcm_sha256": data.key(full),
        "blocked": [name + "_overlap" for name in ("full", "suffix") if copies[name]["cross"]],
    }
    if report["blocked"]:
        return report
    blocks = []
    for side in data.SIDES:
        items = queries[side]
        for i in range(0, len(items), views.CHUNK):
            pcms = [clips[q.token][0] for q in items[i:i + views.CHUNK]]
            blocks.append(views.write_block(work, side, i // views.CHUNK, pcms, verify))
    payload = {
        "blocks": blocks,
        "queries": {side: [asdict(q) for q in queries[side]] for side in data.SIDES},
    }
    raw = data.canonical(payload)
    if len(raw) > 32 << 20:
        raise ValueError("Overlong context packet")
    views.seal(work / "inputs.json", raw, verify)
    return {**report, "blocks": len(blocks), "inputs_sha256": data.digest(raw)}


def fresh(context):
    inventory = data.inspect(context.work, context.budget.check)
    if inventory.report["blocked"] or inventory.report != context.result("census"):
        raise ValueError("Fresh census mismatch")
    return inventory


def prepare(context, verify=False):
    panels = fresh(context).panels
    anchors = [q for side in data.SIDES for q in panels[side]]
    needed = {s.loc for a in anchors for s in (a.current, a.previous, *a.history)}
    text = column(context.work, "text", needed, context.budget.check)
    queries = {side: [query(a, text) for a in panels[side]] for side in data.SIDES}
    addresses = {a.current.loc: a.current.duration for a in anchors}
    if len(addresses) != len(anchors):
        raise ValueError("Repeated caller anchor")
    clips = column(context.work, "audio", addresses, context.budget.check)
    by_token = {a.token: clips[a.current.loc] for a in anchors}
    if len(by_token) != len(anchors):
        raise ValueError("Repeated sample identity")
    bad = {s: dict(Counter(by_token[a.token] for a in panels[s] if isinstance(by_token[a.token], str)))
           for s in data.SIDES}
    if any(bad.values()):
        return {
            "blocked": ["selected_audio"], "failures": bad, "rows": {s: len(panels[s]) for s in data.SIDES},
        }
    context.budget.check(True)
    return seal_inputs(context.work, queries, by_token, verify)


def inputs(context):
    packet = context.result("prepare")
    raw = files.checked(context.work / "inputs.json", packet["inputs_sha256"], 32 << 20)
    stored = files.json_object(raw)
    blocks = stored["blocks"]
    if raw != data.canonical(stored) or len(blocks) != packet["blocks"]:
        raise ValueError("Invalid private input manifest")
    rows = {}
    for side in data.SIDES:
        entries = stored["queries"][side]
        rows[side] = [fit.Query(**{**q, "history": tuple(map(tuple, q["history"]))}) for q in entries]
        panel = context.result("census")["panels"][side]
        if (len(rows[side]) != packet["rows"][side] or len(rows[side]) != panel["selected"]
                or data.key([q.token for q in rows[side]]) != panel["selected_sha256"]
                or sum(len(b["sizes"]) for b in blocks if b["side"] == side) != len(rows[side])):
            raise ValueError("Changed panel identity")
    return rows, blocks


def reference_rows(work, inventory, side, check):
    links = [inventory.outcomes[side][a.token] for a in inventory.panels[side]]
    locations = [s.loc for status, s in links if status == "agent"]
    if len(locations) != len(set(locations)):
        raise ValueError("Duplicate successor")
    answers = column(work, "dialog_acts", set(locations), check) if locations else {}
    return [(kind, answers[s.loc] if s is not None else None) for kind, s in links]


def references(context, side):
    if (side == "fit" and context.stage not in ("fit", "verify")
            or side == "held" and context.stage not in ("score", "replay")
            or side not in data.SIDES):
        raise ValueError("Reference phase violation")
    if side == "held":
        from scripts.policy_hvb import proof

        proof(context.result("forecast"), context.result("verify"))
    result = reference_rows(context.work, fresh(context), side, context.budget.check)
    return score.decode(result)


def model_file(work):
    return work / "readout.json"


def prediction_file(work):
    return work / "forecasts.json"


def train(context, items, bank):
    refs = references(context, "fit")
    summary = score.support(items, refs)
    if summary["failures"]:
        return {"blocked": summary["failures"], "support": summary}, None
    model = fit.train(items, bank, [r.y for r in refs], context.budget.check)
    blob = data.canonical(model)
    views.seal(model_file(context.work), blob, context.stage == "verify")
    return {
        "fit_sha256": data.digest(blob), "support": summary, "fitted": len(model["selected"]),
        "max_residual": max(x["residual"] for x in model["models"].values()),
        "iterations": {k: x["iterations"] for k, x in model["models"].items()},
    }, model


def blind(context, rows, blocks):
    verify = context.stage == "verify"
    banks = views.arrays(context, blocks, data.SIDES)
    identity = context.result("fit")["fit_sha256"]
    if verify:
        rebuilt, model = train(context, rows["fit"], banks["fit"])
        if rebuilt != context.result("fit"):
            raise ValueError("Training replay mismatch")
    else:
        model = files.json_object(files.checked(model_file(context.work), identity, 4 << 20))
    predictions = fit.forecast(rows["fit"], banks["fit"], rows["held"], banks["held"], model, context.budget.check)
    score.validate(rows["held"], predictions)
    raw = data.canonical(predictions)
    views.seal(prediction_file(context.work), raw, verify)
    summary = {
        "prediction_sha256": data.digest(raw), "fit_sha256": identity, "rows": len(rows["held"]),
        "assigned_pairs": len(predictions["pairs"]), "arms": list(fit.ARMS),
    }
    if verify and summary != context.result("forecast"):
        raise ValueError("Forecast replay mismatch")
    return {**summary, "verified": True} if verify else summary


def grade(context, items):
    original = context.result("forecast")
    raw = files.checked(prediction_file(context.work), original["prediction_sha256"], 4 << 20)
    predictions = files.json_object(raw)
    score.validate(items, predictions)
    refs = references(context, "held")
    return score.grade(items, refs, predictions, context.budget.check)


def run(context):
    stage = context.stage
    if stage == "prepare":
        return prepare(context)
    rows, blocks = inputs(context)
    if stage in views.WIDTH:
        encode = views.listener(stage, context.budget.check)
        return views.capture(context, blocks, encode)
    if stage in ("verify-small", "verify-large"):
        if stage == "verify-small" and prepare(context, True) != context.result("prepare"):
            raise ValueError("Sealed source reconstruction mismatch")
        if stage == "verify-large":
            for block in blocks:
                views.read_block(context.work, block)
                context.budget.check()
        encode = views.listener(stage.removeprefix("verify-"), context.budget.check)
        return views.verify(context, blocks, encode)
    if stage == "fit":
        banks = views.arrays(context, blocks, ("fit",))
        return train(context, rows["fit"], banks["fit"])[0]
    if stage in ("forecast", "verify"):
        return blind(context, rows, blocks)
    if stage in ("score", "replay"):
        return grade(context, rows["held"])
    raise ValueError("Unregistered phase")
