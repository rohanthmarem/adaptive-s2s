from __future__ import annotations

import os
import random
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_eval as previous
from scripts import policy_spokenwoz_link_audit as audit


WORK = audit.WORK
FIT = audit.SPEC["fit"]
ARMS = tuple(FIT["arms"])
POLICIES = (*ARMS, "wrong_links", "exact_link", "chance")
CHUNK = audit.CONFIG["chunk_rows"]
UPDATES = audit.CONFIG["fit_chunk_batches"]
WIDTH = data.SPEC["predict"]["limits"]["history_words"]
BLOCK = 384 * 2
CEILING = (WIDTH * BLOCK + 4096) * CHUNK
ERRORS = {"empty", "over_chars", "over_words", "layout", "wordpieces", "alignment"}


def localize(cell, path):
    if path == ():
        return 0, 0, 0
    if (
        not isinstance(path, tuple) or not 1 <= len(path) <= 12 or any(type(i) is not int for i in path)
        or path != tuple(range(path[0], path[0] + len(path)))
    ):
        raise ValueError("Expected a contiguous supervised span")
    start = 0
    for i, (_, reply) in enumerate(cell.memory):
        end = start + len(data.words(reply))
        if start <= path[0] <= path[-1] < end:
            return i + 1, path[0] - start, len(path)
        start = end
    raise ValueError("Target crosses a turn or leaves the caller prefix")


def target_table(records, packet, check):
    index = {cell: i for i, cell in enumerate(packet)}
    counts = Counter({"rows": 0, "null": 0, "unresolved": 0, "empty_controls": 0})
    labels, targets = [], {}

    def supervise(call, turns, win):
        check()
        result = previous.outcome(turns, win)
        counts[win.kind + "_" + result.state] += 1
        if result.state != "eligible" and not result.unchanged_empty:
            return
        for cell, path in zip(audit.cells(win), result.gold, strict=True):
            if path is None:
                counts["unresolved"] += 1
                continue
            idx = index[cell]
            truth = localize(cell, path)
            labels.append((idx, *truth))
            targets.setdefault(idx, set()).add(truth)
            counts["rows"] += 1
            counts["null"] += path == ()
            counts["empty_controls"] += result.unchanged_empty

    survey, prompts = data.survey(records, supervise)
    raw = b"".join(p.encoded() for p in prompts)
    counts["distinct_inputs"] = len(targets)
    counts["conflicting_masked_labels"] = sum(len(group) > 1 for group in targets.values())
    proof = {"survey": survey, "inputs_sha256": data.digest(raw), "bytes": len(raw)}
    return proof, sorted(labels), dict(counts)


def training_targets(ctx):
    summary = ctx.result("audit")
    cells = audit.population("train", summary)
    check = ctx.budget.check
    proof, labels, counts = target_table(audit.training_calls(check), cells, check)
    if proof != summary["train"] or not 0 < counts["null"] < len(labels):
        raise ValueError("Training membership or supervision changed")
    path = WORK / "targets.json"
    raw = data.canonical({"targets": labels})
    if path.exists():
        p87.checked(path, data.digest(raw), len(raw))
    else:
        p87.publish(path, raw)
    return {**counts, "sha256": data.digest(raw), "bytes": len(raw)}


def environment(expected):
    from scripts import v6_grounded_step_run as frozen

    if frozen.environment() != expected:
        raise ValueError("Changed P84 environment")


class Backend:
    def __init__(self, env):
        environment(env)
        from scripts import v6_grounded_step as step
        from scripts import v6_grounded_step_encoder as features

        if step.WIDTH != WIDTH or step.surface.WORD.pattern != data.WORD.pattern or step.FEATURES != 386:
            raise ValueError("P84 coordinate mismatch")
        self.step = step
        self.encode = features.Encoder()

    def layout(self, text, query=""):
        if not text.strip() or any(not part.strip() for part in text.split("\n")):
            return "empty", None
        if max(len(text), len(query)) > 4096:
            return "over_chars", None
        if len(data.words(text)) > WIDTH:
            return "over_words", None
        try:
            view = self.step.view(self.step.Input(text, query))
        except ValueError:
            return "layout", None
        if query and not self.step.local.words(query):
            return "empty", None
        if view.words != data.words(text) or view.request != data.words(query):
            raise ValueError("P84 token projection mismatch")
        try:
            self.encode.tokenize(view)
        except ValueError as exc:
            if str(exc) == "Incomplete, padded or overlength MiniLM input":
                return "wordpieces", None
            if str(exc) in (
                "WordPiece crosses a source token boundary", "WordPiece alignment omitted an input word",
            ):
                return "alignment", None
            raise
        return "ok", view

    def vector(self, text):
        status, view = self.layout(text)
        if status != "ok":
            return status, None
        return status, self.encode(view)[:, :384]

    def admit(self, cell):
        prompt = cell.prompt
        if not prompt.request:
            return "empty"
        for request in (prompt.request, ""):
            status, _ = self.layout(prompt.history, request)
            if status != "ok":
                return status
        return "ok"


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class Entry:
    path: object
    meta: dict
    offset: int
    size: int
    digest: str
    stamp: tuple


class Series:
    def __init__(self, directory, bound, check):
        self.directory = p87.local(directory)
        self.binding = self.digest = bound
        self.entries = []
        self.check = check
        if directory.exists():
            files = sorted(directory.glob("*.bin"))
            for index, path in enumerate(files):
                if path != self.path(index):
                    raise ValueError("Noncontiguous shards")
                self.check()
                self.accept(path, p87.read(path, CEILING))

    def __len__(self):
        return len(self.entries)

    def path(self, i):
        return self.directory / f"{i:07d}.bin"

    def header(self, meta, payload):
        return {
            "binding": self.binding, "previous": self.digest, "index": len(self),
            "meta": meta, "bytes": len(payload), "payload": data.digest(payload),
        }

    def accept(self, path, raw):
        line, payload = raw.split(b"\n", 1)
        row = p87.json_object(line)
        if data.canonical(self.header(row["meta"], payload)) != line + b"\n":
            raise ValueError("Unbound or damaged shard")
        self.digest = data.digest(raw)
        self.entries.append(Entry(path, row["meta"], len(line) + 1, len(payload), self.digest, stamp(path.stat())))

    def append(self, meta, payload):
        header = self.header(meta, payload)
        raw = data.canonical(header) + payload
        if len(raw) > CEILING:
            raise ValueError("Oversize shard")
        path = self.path(len(self))
        self.check()
        p87.publish(path, raw)
        self.accept(path, raw)

    def payload(self, i):
        entry = self.entries[i]
        return p87.checked(entry.path, entry.digest, CEILING)[entry.offset:]


class Window:
    def __init__(self, ctx):
        self.ctx = ctx
        self.added = 0
        self.last = 0.0
        self.start = 0.0

    def proceed(self):
        remaining = self.ctx.budget.remaining()
        if self.ctx.limit is not None and self.added >= self.ctx.limit:
            return False
        if remaining < max(15.0, 5.0 + 1.5 * self.last):
            return False
        self.start = remaining
        return True

    def saved(self):
        self.added += 1
        self.last = self.start - self.ctx.budget.remaining()


def paused(series, total, rows):
    return {"paused": True, "sealed_chunks": len(series), "total_chunks": total, "population": rows}


def current(ctx):
    return Series(WORK / "chunks" / ctx.stage, ctx.binding, ctx.budget.check)


def sealed(ctx, stage, key):
    record = ctx.records[stage]
    series = Series(WORK / "chunks" / stage, record["binding"], ctx.budget.check)
    if series.digest != record["result"][key] or len(series) != record["result"]["chunks"]:
        raise ValueError("Changed sealed artifact")
    return series


def chunks(n, size=CHUNK):
    return (n + size - 1) // size


class Layout:
    def __init__(self, cells):
        self.cells = cells
        vocab = {text for row in cells for text in row.texts()}
        self.texts = sorted(vocab, key=audit.key_of)
        self.text_chunks = chunks(len(self.texts))
        self.count = self.text_chunks + chunks(len(cells))

    def group(self, index):
        if not 0 <= index < self.count:
            raise ValueError("Unexpected embedding index")
        if index < self.text_chunks:
            offset = CHUNK * index
            return "text", self.texts[offset:offset + CHUNK]
        offset = CHUNK * (index - self.text_chunks)
        return "cells", self.cells[offset:offset + CHUNK]

    def metadata(self, index):
        name, rows = self.group(index)
        keys = rows if name == "text" else [row.key() for row in rows]
        return {"kind": name, "input": audit.key_of(keys), "rows": len(rows)}

    def compute(self, index, backend, check):
        import numpy as np

        name, rows = self.group(index)
        codes, blocks = [], []
        for item in rows:
            check()
            if name == "cells":
                status = backend.admit(item)
            else:
                status, matrix = backend.vector(item)
                if status == "ok":
                    if (
                        matrix.shape != (len(data.words(item)), 384)
                        or not 1 <= len(matrix) <= WIDTH or matrix.dtype != np.dtype("<f2")
                        or not np.isfinite(matrix).all()
                    ):
                        raise ValueError("Invalid P84 word features")
                    blocks.append(matrix.tobytes())
                elif matrix is not None:
                    raise ValueError("Unusable utterance has vectors")
            if status != "ok" and status not in ERRORS:
                raise ValueError("Invalid embedding status")
            codes.append(status)
        return self.metadata(index) | {"status": codes}, b"".join(blocks)


class Vectors:
    def __init__(self, layout, series):
        if len(series) != layout.count:
            raise ValueError("Partial embedding archive")
        self.references, self.codes, self.status = {}, {}, []
        self.cache = OrderedDict()
        self.used = 0
        for i, entry in enumerate(series.entries):
            name, items = layout.group(i)
            codes = entry.meta["status"]
            if (
                layout.metadata(i) | {"status": codes} != entry.meta or len(codes) != len(items)
                or any(code not in ERRORS and code != "ok" for code in codes)
            ):
                raise ValueError("Changed utterance layout")
            offset = 0
            if name == "text":
                for text, code in zip(items, codes, strict=True):
                    self.codes[text] = code
                    if code == "ok":
                        size = len(data.words(text)) * BLOCK
                        self.references[text] = entry, entry.offset + offset, size
                        offset += size
            else:
                for row, code in zip(items, codes, strict=True):
                    if code == "ok":
                        code = next((self.codes[t] for t in sorted(row.texts()) if self.codes[t] != "ok"), "ok")
                    self.status.append(code)
            if entry.size != offset:
                raise ValueError("Unexpected vector payload length")

    def __getitem__(self, text):
        import numpy as np

        if text in self.cache:
            self.cache.move_to_end(text)
            return self.cache[text]
        entry, offset, size = self.references[text]
        with entry.path.open("rb") as file:
            if stamp(os.fstat(file.fileno())) != entry.stamp:
                raise ValueError("Vector changed after verification")
            file.seek(offset)
            raw = file.read(size)
        values = np.frombuffer(raw, dtype="<f2").reshape(-1, 384)
        if len(raw) != size or not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite vector")
        while self.cache and self.used + size > 192 * 2**20:
            self.used -= self.cache.popitem(last=False)[1].nbytes
        self.cache[text] = values
        self.used += size
        return values


def embeddings(ctx, split):
    packet = audit.population(split, ctx.result("audit"))
    layout = Layout(packet)
    series, window = current(ctx), Window(ctx)
    backend = None
    while len(series) < layout.count:
        if not window.proceed():
            return paused(series, layout.count, len(packet))
        if backend is None:
            backend = Backend(ctx.environment)
        series.append(*layout.compute(len(series), backend, ctx.budget.check))
        window.saved()
    table = Vectors(layout, series)
    return {
        "embeddings": series.digest, "chunks": len(series), "rows": len(packet),
        "vectors": len(table.references), "unique_utterances": len(layout.texts),
        "words": sum(size // BLOCK for _, _, size in table.references.values()),
        "utterance_status": dict(Counter(table.codes.values())), "status": dict(Counter(table.status)),
    }


def training_batches(ctx):
    targets = ctx.result("targets")
    raw = p87.checked(WORK / "targets.json", targets["sha256"], targets["bytes"])
    labels = p87.json_object(raw)["targets"]
    packet = audit.population("train", ctx.result("audit"))
    table = Vectors(Layout(packet), sealed(ctx, "embed-train", "embeddings"))
    if len(labels) != targets["rows"] or labels != sorted(labels):
        raise ValueError("Training rows changed")
    cells, supervised = [], []
    for i, index, start, length in labels:
        if not 0 <= i < len(packet):
            raise ValueError("Unknown training row")
        if table.status[i] == "ok":
            cells.append(packet[i])
            supervised.append((index, start, length))
    nulls = sum(turn == 0 for turn, _, _ in supervised)
    if not 0 < nulls < len(cells):
        raise ValueError("No usable supervision")
    return cells, supervised, table, nulls


def fit(ctx):
    environment(ctx.environment)
    from scripts import policy_spokenwoz_link_model as model

    cells, labels, vectors, nulls = training_batches(ctx)
    shuffled = model.shuffled_keys(cells)
    matched = sum(
        q == original for cell, row in zip(cells, shuffled, strict=True)
        for (original, _), q in zip(cell.memory[1:], row[1:], strict=True)
    )
    count, epochs, batch = len(cells), FIT["epochs"], FIT["batch_size"]
    per_epoch = chunks(count, batch)
    steps = per_epoch * epochs
    groups = chunks(steps, UPDATES)
    total = len(ARMS) * groups
    series, window = current(ctx), Window(ctx)

    @lru_cache(maxsize=1)
    def order(epoch):
        items = list(range(count))
        random.Random(FIT["order_seed_plus_epoch"] + epoch).shuffle(items)
        return items

    def part(i):
        arm, group = divmod(i, groups)
        return {"arm": ARMS[arm], "start": group * UPDATES, "stop": min(steps, (group + 1) * UPDATES)}

    if len(series) > total or any(entry.meta != part(i) for i, entry in enumerate(series.entries)):
        raise ValueError("Unexpected fit continuation")
    while len(series) < total:
        if not window.proceed():
            return paused(series, total, count)
        meta = part(len(series))
        if meta["start"] == 0:
            net, opt = model.initialize()
        else:
            net, opt = model.restore(series.payload(-1), meta["start"])
        for update in range(meta["start"], meta["stop"]):
            ctx.budget.check()
            epoch, step = divmod(update, per_epoch)
            ids = order(epoch)[step * batch:(step + 1) * batch]
            items = [cells[j] for j in ids]
            targets = [labels[j] for j in ids]
            keys = None
            if meta["arm"] == "shuffled_train":
                keys = [shuffled[j] for j in ids]
            elif meta["arm"] == "no_keys":
                keys = [(None,) * len(c.memory) for c in items]
            model.update(net, opt, items, vectors, targets, keys)
        blob = model.checkpoint(net, opt, meta["stop"])
        series.append(meta, blob)
        window.saved()
    final = {}
    for i, arm in enumerate(ARMS):
        pos = (i + 1) * groups - 1
        raw = series.payload(pos)
        net, opt = model.restore(raw, steps)
        if model.checkpoint(net, opt, steps) != raw:
            raise ValueError("Fit round trip failed")
        final[arm] = {"chunk": pos, "sha256": data.digest(raw)}
    return {
        "checkpoints": series.digest, "chunks": len(series), "choices": final, "steps": steps,
        "epochs": epochs, "rows": count, "null": nulls, "invalid": ctx.result("targets")["rows"] - count,
        "shuffled_keys": sum(len(cell.memory) - 1 for cell in cells), "identical_after_shuffle": matched,
    }


def restore_models(ctx):
    environment(ctx.environment)
    from scripts import policy_spokenwoz_link_model as model

    series = sealed(ctx, "fit", "checkpoints")
    info = ctx.result("fit")
    if info["epochs"] != FIT["epochs"] or set(info["choices"]) != set(ARMS) or model.POLICIES != POLICIES:
        raise ValueError("Changed model selection")
    models = {}
    for arm in ARMS:
        choice = info["choices"][arm]
        position = choice["chunk"]
        entry = series.entries[position]
        raw = series.payload(position)
        if entry.meta["arm"] != arm or entry.meta["stop"] != info["steps"] or data.digest(raw) != choice["sha256"]:
            raise ValueError("Incomplete or rebound classifier")
        models[arm] = model.restore(raw, info["steps"])[0]
    return models


def readout(cell, record):
    if type(record) is not dict or set(record) != {"status", "paths", "trace"}:
        raise ValueError("Incomplete P91 forecast")
    if record["status"] in ERRORS:
        if record["paths"] is not None or record["trace"] is not None:
            raise ValueError("Prediction on unreadable cell")
        return dict.fromkeys(POLICIES)
    if (
        record["status"] != "ok" or type(record["paths"]) is not dict or set(record["paths"]) != set(POLICIES)
        or type(record["trace"]) is not str or not p87.reader.SHA.fullmatch(record["trace"])
    ):
        raise ValueError("Missing forecast decision")
    choices = {}
    for name, path in record["paths"].items():
        if type(path) is not list:
            raise ValueError("Bad forecast path")
        choices[name] = tuple(path)
        localize(cell, choices[name])
    return choices


def prediction_chunk(index, cells, vectors, models, prior, check):
    from scripts import policy_spokenwoz_link_model as model

    first = index * CHUNK
    group = cells[first:first + CHUNK]
    outputs = [{"status": s, "paths": None, "trace": None} for s in vectors.status[first:first + len(group)]]
    valid = [i for i, row in enumerate(outputs) if row["status"] == "ok"]
    size = FIT["batch_size"]
    for offset in range(0, len(valid), size):
        check()
        indices = valid[offset:offset + size]
        tables = model.forecast(models, [group[i] for i in indices], vectors, prior)
        for j, table in zip(indices, tables, strict=True):
            outputs[j] = table
    for cell, record in zip(group, outputs, strict=True):
        readout(cell, record)
    return {
        "kind": "forecast", "input": audit.key_of([cell.key() for cell in group]),
        "rows": len(group), "ok": len(valid),
    }, data.canonical({"outputs": outputs})


def forecasts(ctx):
    cells = audit.population("held", ctx.result("audit"))
    layout = Layout(cells)
    embeddings = sealed(ctx, "embed-held", "embeddings")
    vectors = Vectors(layout, embeddings)
    verifying = ctx.stage == "verify"
    predicted = sealed(ctx, "predict", "decisions") if verifying else None
    series, window = current(ctx), Window(ctx)
    split = layout.count if verifying else 0
    total = split + chunks(len(cells))
    info = ctx.result("fit")
    prior = info["null"] / info["rows"]
    if len(series) > total or verifying and len(predicted) != total - split:
        raise ValueError("Wrong continuation size")
    backend = models = None
    for i in range(total):
        encoding = i < split
        index = i if encoding else i - split
        if verifying:
            compare = embeddings if encoding else predicted
            proof = {"kind": "embedding" if encoding else "decision", "chunk": index,
                     "matched": compare.entries[index].digest}
        if i < len(series):
            if verifying and (series.entries[i].meta != proof or series.entries[i].size):
                raise ValueError("Mismatched verification prefix")
            continue
        if not window.proceed():
            return paused(series, total, len(cells))
        if encoding:
            if backend is None:
                backend = Backend(ctx.environment)
            meta, raw = layout.compute(index, backend, ctx.budget.check)
        else:
            backend = None
            if models is None:
                models = restore_models(ctx)
            meta, raw = prediction_chunk(index, cells, vectors, models, prior, ctx.budget.check)
        if verifying:
            if meta != compare.entries[index].meta or raw != compare.payload(index):
                raise ValueError("Held replay mismatch")
            series.append(proof, b"")
        else:
            series.append(meta, raw)
        window.saved()
    if verifying:
        return {
            "verified": True, "embeddings": embeddings.digest, "decisions": predicted.digest,
            "proof": series.digest, "chunks": total, "rows": len(cells),
        }
    predictions(cells, series)
    return {
        "decisions": series.digest, "chunks": total, "rows": len(cells), "status": dict(Counter(vectors.status)),
    }


def predictions(cells, series):
    if len(series) != chunks(len(cells)):
        raise ValueError("Incomplete prediction table")
    table = {}
    for index, entry in enumerate(series.entries):
        group = cells[index * CHUNK:(index + 1) * CHUNK]
        rows = p87.json_object(series.payload(index))["outputs"]
        if (
            entry.meta["kind"] != "forecast" or entry.meta["input"] != audit.key_of([c.key() for c in group])
            or entry.meta["rows"] != len(group) or entry.meta["ok"] != sum(r["status"] == "ok" for r in rows)
        ):
            raise ValueError("Prediction rows were rebound")
        for cell, row in zip(group, rows, strict=True):
            readout(cell, row)
            table[cell] = row
    return table


def score_inputs(ctx):
    proof = ctx.result("verify")
    if (
        proof["verified"] is not True or proof["decisions"] != ctx.result("predict")["decisions"]
        or proof["embeddings"] != ctx.result("embed-held")["embeddings"]
    ):
        raise ValueError("Held forecast not verified")
    log = sealed(ctx, "verify", "proof")
    forecasts = sealed(ctx, "predict", "decisions")
    features = sealed(ctx, "embed-held", "embeddings")
    expected = [
        {"kind": kind, "chunk": i, "matched": entry.digest}
        for kind, series in (("embedding", features), ("decision", forecasts))
        for i, entry in enumerate(series.entries)
    ]
    if [entry.meta for entry in log.entries] != expected or any(entry.size for entry in log.entries):
        raise ValueError("Incomplete replay proof")
    frame = ctx.result("audit")
    held = audit.population("held", frame)
    table = predictions(held, forecasts)
    training = {cell.history_key() for cell in audit.population("train", frame)}
    identity, _ = p87.registration()
    records, _, _ = p87.history("score", identity)
    if records["freeze"]["result"] != frame["held"]:
        raise ValueError("P87 frozen inputs changed")
    prompts = p87.inputs(frame["held"])
    original = p87.archives("predict", records, prompts)
    if p87.archives("verify", records, prompts) != original:
        raise ValueError("Unverified P87 archive")
    flat = {prompt: p87.reader.paths(prompt, row) for prompt, row in original.items()}
    return training, table, flat


def run(ctx):
    if ctx.stage == "targets":
        return training_targets(ctx)
    if ctx.stage in ("embed-train", "embed-held"):
        return embeddings(ctx, ctx.stage.removeprefix("embed-"))
    if ctx.stage == "fit":
        return fit(ctx)
    if ctx.stage in ("predict", "verify"):
        return forecasts(ctx)
    if ctx.stage not in ("score", "replay"):
        raise ValueError("Unregistered stage")
    training, table, flat = score_inputs(ctx)
    from scripts import policy_spokenwoz_link_score as scoring

    if ctx.environment["python"] != sys.version or ctx.environment["numpy"] != scoring.np.__version__:
        raise ValueError("Scoring environment differs from training")
    rows = (row for _, row in audit.held_stream(ctx.budget.check))
    survey, report = scoring.evaluate(rows, training, table, flat, ctx.budget.check)
    frame = ctx.result("audit")
    if survey != frame["held"]["survey"] or any(
        report[kind]["unseen_structural"] != count for kind, count in frame["unseen"].items()
    ):
        raise ValueError("Changed scoring cohort")
    return report
