from __future__ import annotations

from collections import Counter

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_steps as steps
from scripts import policy_spokenwoz_transfer_data as study


CHUNK = study.CONFIG["capture_chunk"]
BATCH = audit.SPEC["fit"]["batch_size"]


def series(ctx, stage=None, key=None):
    name = stage or ctx.stage
    stamp = ctx.records[name]["binding"] if stage else ctx.binding
    result = steps.Series(study.WORK / "chunks" / name, stamp, ctx.budget.check)
    if stage and (result.digest != ctx.result(stage)[key] or len(result) != ctx.result(stage)["chunks"]):
        raise ValueError("Corrupt stage archive")
    return result


def pairs(cells):
    return sorted({pair for cell in cells for pair in cell.memory[1:]}, key=audit.key_of)


def unit(question, reply):
    return audit.Cell(((None, reply),), question)


def layout(cells):
    units = {unit(*pair) for pair in pairs(cells)}
    return steps.Layout(tuple(sorted(set(cells) | units, key=audit.Cell.key)))


def embed(ctx):
    cells = study.inputs(ctx)
    plan = layout(cells)
    output = series(ctx)
    window = steps.Window(ctx)
    encoder = None
    while len(output) < plan.count:
        if not window.proceed():
            return steps.paused(output, plan.count, len(cells))
        if encoder is None:
            encoder = steps.Backend(ctx.environment)
        output.append(*plan.compute(len(output), encoder, ctx.budget.check))
        window.saved()
    vectors = steps.Vectors(plan, output)
    return {
        "embeddings": output.digest, "chunks": len(output), "rows": len(cells), "layouts": len(plan.cells),
        "vectors": len(vectors.references), "status": dict(Counter(vectors.status)),
    }


def frozen(net, cells, vectors, key_rows=None):
    import torch

    from scripts import policy_spokenwoz_link_model as p91

    inputs = p91.batch(cells, vectors, key_rows)
    with torch.inference_mode():
        logits, spans = (x.numpy() for x in net.eval()(*inputs))
    results, digests = [], []
    for i, cell in enumerate(cells):
        lengths = inputs[3][i, :len(cell.memory)].tolist()
        results.append(p91.decode(logits[i], spans[i], lengths))
        digests.append(data.digest(logits[i].tobytes() + spans[i].tobytes()))
    return results, digests


def single_source(net, items, vectors):
    paths, traces = {}, {}
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        cells = [unit(q, reply) for q, reply in batch]
        choices, hashes = frozen(net, cells, vectors, [(q,) for q, _ in batch])
        paths.update(zip(batch, choices, strict=True))
        traces.update(zip(batch, hashes, strict=True))
    return paths, traces


def remap(cell, index, sources):
    if type(index) is not int or not 0 <= index < len(cell.memory):
        raise ValueError("Route outside completed keys")
    if not index:
        return ()
    offset = sum(len(data.words(text)) for _, text in cell.memory[:index])
    return tuple(i + offset for i in sources[index - 1])


def invalid(status):
    if status not in steps.ERRORS:
        raise ValueError("Unknown transfer failure")
    return {"status": status, "routes": None, "paths": None, "units": None, "trace": None, "cell": None}


def record(cell, routes, units, direct, trace):
    paths = {name: remap(cell, index, units) for name, index in routes.items()}
    if set(direct) != set(study.DIRECT):
        raise ValueError("Missing direct reader")
    paths.update(direct)
    row = {
        "status": "ok", "routes": dict(routes), "units": list(map(list, units)),
        "paths": {name: list(path) for name, path in paths.items()}, "trace": trace, "cell": cell.key(),
    }
    readout(cell, row)
    return row


def readout(cell, row):
    if row["status"] != "ok":
        if row != invalid(row["status"]):
            raise ValueError("Forecast for an unreadable cell")
        return dict.fromkeys(study.SELECTORS), dict.fromkeys(study.SELECTORS + study.DIRECT), None
    if (
        set(row) != {"status", "routes", "paths", "units", "trace", "cell"} or row["cell"] != cell.key()
        or type(row["trace"]) is not str or not p87.reader.SHA.fullmatch(row["trace"])
        or set(row["routes"]) != set(study.SELECTORS) or set(row["paths"]) != set(study.SELECTORS + study.DIRECT)
        or len(row["units"]) != len(cell.memory) - 1 or not all(type(v) is list for v in row["units"])
    ):
        raise ValueError("Changed source or policy table")
    sources = tuple(map(tuple, row["units"]))
    for pair, path in zip(cell.memory[1:], sources, strict=True):
        steps.localize(unit(*pair), path)
    paths = {}
    for name, path in row["paths"].items():
        if type(path) is not list:
            raise ValueError("Invalid path")
        if name.startswith("p87_"):
            p87.reader.check_path(path, len(data.words(cell.prompt.history)))
        else:
            steps.localize(cell, tuple(path))
        paths[name] = tuple(path)
    for name, index in row["routes"].items():
        if paths[name] != remap(cell, index, sources):
            raise ValueError("Caller extraction differs from selected source")
    return row["routes"], paths, sources


class Readers:
    def __init__(self, ctx, vectors):
        from scripts import policy_spokenwoz_transfer_model as model

        self.model = model
        self.check = ctx.budget.check
        self.vectors = vectors
        info = ctx.result("fit")
        counts = p87.json_object(study.read("idf.json", info["idf"]))
        self.space = model.Space(vectors, counts)
        self.nets = model.trained(info, series(ctx, "fit", "checkpoints"))
        self.cuts = info["thresholds"]
        self.trained = steps.restore_models(ctx.prior)
        self.prior = p87.reader.Pinned(ctx.reference)

    def predict(self, cells):
        units, proofs = single_source(self.trained["linked"], pairs(cells), self.vectors)
        result = []
        for start in range(0, len(cells), BATCH):
            self.check()
            group = cells[start:start + BATCH]
            scores = self.model.score(group, self.space, self.nets)
            direct, digests = {}, {}
            for arm in study.TRAINED:
                if arm == "native":
                    continue
                keys = [(None,) * len(c.memory) for c in group] if arm == "no_keys" else None
                direct[arm], digests[arm] = frozen(self.trained[arm], group, self.vectors, keys)
            for j, (cell, table) in enumerate(zip(group, scores, strict=True)):
                self.check()
                earlier = self.prior(cell.prompt)
                if earlier["status"] != "ok":
                    raise ValueError("P87 flat input validity changed")
                choices = {"p87_" + name: path for name, path in p87.reader.paths(cell.prompt, earlier).items()}
                choices.update({"p91_" + name: row[j] for name, row in direct.items()})
                traces = {
                    "transfers": table, "native": [proofs[pair] for pair in cell.memory[1:]],
                    "direct": {name: row[j] for name, row in digests.items()}, "flat": earlier,
                }
                routes = self.model.routes(cell, table, self.cuts)
                sources = [units[pair] for pair in cell.memory[1:]]
                result.append(record(cell, routes, sources, choices, audit.key_of(traces)))
        return result


def prediction_chunk(group, status, readers):
    codes, valid = [], []
    for cell in group:
        code = status[cell]
        for pair in cell.memory[1:]:
            if code == "ok":
                code = status[unit(*pair)]
        codes.append(code)
        if code == "ok":
            valid.append(cell)
    predicted = readers.predict(valid)
    if len(predicted) != len(valid):
        raise ValueError("Partial prediction chunk")
    rows = iter(predicted)
    packet = [next(rows) if code == "ok" else invalid(code) for code in codes]
    return {
        "ids": audit.key_of([c.key() for c in group]), "rows": len(group), "ok": len(valid),
    }, data.canonical({"records": packet})


def verify_marker(kind, i, source):
    return {"kind": kind, "position": i, "matched": source.entries[i].digest}


def forecast(ctx):
    cells = study.inputs(ctx)
    plan = layout(cells)
    embedding = series(ctx, "embed", "embeddings")
    vectors = steps.Vectors(plan, embedding)
    status = dict(zip(plan.cells, vectors.status, strict=True))
    verifying = ctx.stage == "verify"
    original = series(ctx, "predict", "decisions") if verifying else None
    output = series(ctx)
    window = steps.Window(ctx)
    split = plan.count if verifying else 0
    total = split + steps.chunks(len(cells), CHUNK)
    if len(output) > total or verifying and len(original) != total - split:
        raise ValueError("Changed forecast length")
    encoder = readers = None
    for i in range(total):
        encoding = i < split
        offset = i if encoding else i - split
        if verifying:
            compare = embedding if encoding else original
            proof = verify_marker("embed" if encoding else "predict", offset, compare)
        if i < len(output):
            if verifying and (output.entries[i].size or output.entries[i].meta != proof):
                raise ValueError("Verification prefix changed")
            continue
        if not window.proceed():
            return steps.paused(output, total, len(cells))
        if encoding:
            if encoder is None:
                encoder = steps.Backend(ctx.environment)
            meta, raw = plan.compute(offset, encoder, ctx.budget.check)
        else:
            encoder = None
            if readers is None:
                readers = Readers(ctx, vectors)
            group = cells[offset * CHUNK:(offset + 1) * CHUNK]
            meta, raw = prediction_chunk(group, status, readers)
        if verifying:
            if meta != compare.entries[offset].meta or raw != compare.payload(offset):
                raise ValueError("Held feature or forecast replay mismatch")
            output.append(proof, b"")
        else:
            output.append(meta, raw)
        window.saved()
    populations = {split: ctx.result("freeze")["panels"][split]["queries"]["sha256"] for split in study.EVAL}
    summary = {"rows": len(cells), "chunks": total, "panels": populations}
    if verifying:
        return summary | {
            "verified": True, "proof": output.digest, "decisions": original.digest, "embeddings": embedding.digest,
        }
    table = predictions(cells, output)
    return summary | {"decisions": output.digest, "status": dict(Counter(row["status"] for row in table.values()))}


def predictions(cells, archive):
    if len(archive) != steps.chunks(len(cells), CHUNK):
        raise ValueError("Wrong number of decision chunks")
    table = {}
    for i, entry in enumerate(archive.entries):
        group = cells[i * CHUNK:(i + 1) * CHUNK]
        records = p87.json_object(archive.payload(i))["records"]
        if entry.meta != {
            "ids": audit.key_of([c.key() for c in group]), "rows": len(group),
            "ok": sum(r["status"] == "ok" for r in records),
        }:
            raise ValueError("Forecast chunk membership mismatch")
        for cell, row in zip(group, records, strict=True):
            readout(cell, row)
            table[cell] = row
    return table


def joined(ctx):
    proof = series(ctx, "verify", "proof")
    decisions = series(ctx, "predict", "decisions")
    embeddings = series(ctx, "embed", "embeddings")
    expected = [
        verify_marker(name, i, archive) for name, archive in (("embed", embeddings), ("predict", decisions))
        for i in range(len(archive))
    ]
    if [e.meta for e in proof.entries] != expected or any(e.size for e in proof.entries):
        raise ValueError("Incomplete replay proof")
    panels = {k: ctx.result("freeze")["panels"][k]["queries"]["sha256"] for k in study.EVAL}
    if panels != ctx.result("verify")["panels"]:
        raise ValueError("Changed verified panels")
    return predictions(study.inputs(ctx), decisions)
