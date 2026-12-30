from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit


PLAN = Path("experiments/policy/spokenwoz_transfer/plan.json")
PROTOCOL = "58b5e682ba8109c484391517bb3a0250d8e98fe06cecb318dae0176d3a677947"
SPEC = p87.json_object(p87.checked(PLAN, PROTOCOL, 32768))
CONFIG = SPEC["execution"]
WORK = Path(CONFIG["work"])
DONORS = SPEC["donors"]
ROUTE = SPEC["route"]
TRAINED = tuple(ROUTE["fit_arms"])
CALIBRATED = TRAINED + tuple(ROUTE["retrieval"])
SELECTORS = CALIBRATED + tuple(ROUTE["extra"])
DIRECT = tuple(ROUTE["direct"])
HIGH = tuple(SPEC["grading"]["high_bar"])
EVAL = ("dev", "fixed")
TAGS = {"singleton": (0, 1), "quartet": (1, 0, 1, 2)}
LEX = re.compile(r"[^\W_]+")
REFERENTS = frozenset(DONORS["referents"])
INITIAL = frozenset(DONORS["soft_initial"])
Field = tuple[str, str]
key = audit.key_of


def lexical(text):
    text = data.mask(unicodedata.normalize("NFKC", text).casefold())
    return tuple(LEX.findall(text))


def form(text):
    return key(lexical(text))


def distinct(original, candidate):
    a, b = sorted((lexical(original), lexical(candidate)), key=len)
    if not a or 4 * len(set(a) & set(b)) > 3 * len(set(a) | set(b)):
        return False
    if len(b) - len(a) > 1:
        return True
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) >= 2
    first = next((i for i, token in enumerate(a) if token != b[i]), len(a))
    return a[first:] != b[first + 1:]


def partition(names):
    sizes = SPEC["lineage"]["sizes"]
    ids = [audit.identifier(name) for name in names]
    if len(ids) != sum(sizes.values()) or len(set(ids)) != len(ids):
        raise ValueError("Invalid training ID set")
    ids.sort(key=lambda name: key(("P93", "roles", name)))
    roles, at = {}, 0
    for group, count in sizes.items():
        roles.update(dict.fromkeys(ids[at:at + count], group))
        at += count
    return roles


def owner(name):
    return key(("P93", "owner", audit.identifier(name)))


def excluded(turn):
    if turn.unsafe or turn.role != "agent" or not turn.field:
        return "unsafe"
    if len(turn.acts) != 1 or turn.acts[0][1] != "request":
        return "multi_act"
    value = turn.acts[0][3][1]
    if turn.spans or data.DIGITS.search(turn.text) or (
        value is not None and (type(value) is not str or data.normal(value) not in DONORS["placeholder"])
    ):
        return "value_or_span"
    words = lexical(turn.text)
    if not DONORS["min_words"] <= len(words) <= DONORS["max_words"]:
        return "length"
    if not REFERENTS.isdisjoint(words):
        return "referent"
    return None


@dataclass(frozen=True, slots=True)
class Donor:
    owner: str
    text: str


class Catalog:
    def __init__(self, candidates, fields, fingerprints, summary):
        self.fields = fields
        self.fingerprints = fingerprints
        self.summary = summary
        self.banks = defaultdict(list)
        used = set()
        for pool, field, identity, text in candidates:
            lexical_id = form(text)
            if (
                pool not in ("fit", *EVAL) or data.mask(text) != text or lexical_id in used
                or self.fields[lexical_id] != {tuple(field)}
            ):
                raise ValueError("Mixed donor banks")
            used.add(lexical_id)
            self.banks[pool, tuple(field)].append(Donor(identity, text))

    def encoded(self):
        records = [
            (pool, field, donor.owner, donor.text)
            for (pool, field), bank in sorted(self.banks.items()) for donor in bank
        ]
        return data.canonical({
            "candidates": records, "fields": {k: sorted(v) for k, v in self.fields.items()},
            "fingerprints": {k: sorted(v) for k, v in self.fingerprints.items()}, "summary": self.summary,
        })

    @classmethod
    def unpack(cls, raw):
        row = p87.json_object(raw)
        book = cls(
            row["candidates"], {k: set(map(tuple, v)) for k, v in row["fields"].items()},
            {k: set(v) for k, v in row["fingerprints"].items()}, row["summary"],
        )
        if book.encoded() != raw:
            raise ValueError("Noncanonical donor bank")
        return book

    def choose(self, pool, name, turn, field, question):
        available = self.banks.get((pool, field), ())
        if not available or not lexical(question):
            return None
        source = owner(name)
        first = int(key(("P93", "event", source, turn)), 16) % len(available)
        for i in range(len(available)):
            candidate = available[(first + i) % len(available)]
            if candidate.owner != source and distinct(question, candidate.text):
                return candidate
        return None


def fingerprint(name, row):
    whole, caller, _ = audit.fingerprints(row)
    return {"ids": owner(name), "dialogues": whole, "callers": caller}


def catalog(roles, calls, check=lambda: None):
    counts, schemas = Counter(), set()
    labels, options, exposed = defaultdict(set), [], set()
    fingerprints = {k: set() for k in ("ids", "dialogues", "callers")}
    assigned = set()
    reasons = Counter()
    for name, row in calls:
        check()
        if name not in roles or name in assigned:
            raise ValueError("Changed training membership")
        assigned.add(name)
        for kind, stamp in fingerprint(name, row).items():
            if stamp is not None:
                fingerprints[kind].add(stamp)
        role = roles[name]
        turns = data.read_turns(row, counts, schemas)
        for turn in turns:
            shape = form(turn.text)
            if role in ("fit", "calibration"):
                exposed.add(shape)
            if turn.field:
                labels[shape].add(turn.field)
        if role == "calibration":
            continue
        for win in data.windows(turns, counts):
            if win.kind != "singleton":
                continue
            turn = turns[win.start]
            reason = excluded(turn)
            if reason:
                reasons[reason] += 1
            else:
                options.append((role, turn.field, owner(name), data.mask(turn.text)))
    if assigned != roles.keys():
        raise ValueError("Incomplete training stream")
    records, taken = [], set()
    sizes = Counter()
    for row in sorted(options, key=key):
        role, field, source, text = row
        shape = form(text)
        if len(labels[shape]) > 1:
            reasons["multiple_fields"] += 1
        elif role in EVAL and shape in exposed:
            reasons["seen_by_router"] += 1
        elif shape in taken:
            reasons["duplicate_form"] += 1
        else:
            records.append(row)
            taken.add(shape)
            sizes[role] += 1
    summary = {
        "roles": dict(Counter(roles.values())), "by_pool": dict(sizes), "excluded": dict(reasons),
        "training_forms": len(labels), "ambiguous": sum(len(v) > 1 for v in labels.values()),
        "multi_domain": sum(len({f[0] for f in v}) > 1 for v in labels.values()),
        "eval_forms_seen_router": sum(role in EVAL and form(text) in exposed for role, _, _, text in records),
    }
    if summary["eval_forms_seen_router"]:
        raise ValueError("Reserved query reached fit or calibration")
    return Catalog(records, dict(labels), fingerprints, summary)


@dataclass(frozen=True, slots=True)
class Trial:
    original: tuple[audit.Cell, ...]
    cells: tuple[audit.Cell | None, ...]
    targets: tuple[int, ...]
    donors: tuple[Donor | None, ...]
    flags: frozenset[str]


def overlap(a, b):
    left, right = set(lexical(a)), set(lexical(b))
    return len(left & right) / max(1, len(left | right))


def diagnostics(questions, fields, donors, book):
    flags = set()
    for j, (question, field, donor) in enumerate(zip(questions, fields, donors, strict=True)):
        seen = book.fields.get(form(question), set())
        if any(other != field for other in seen):
            flags.add("field_collision")
        if any(other[0] != field[0] for other in seen):
            flags.add("wrong_domain")
        for text in (question, donor.text if donor else ""):
            words = lexical(text)
            if words and (words[0] in INITIAL or not REFERENTS.isdisjoint(words)):
                flags.add("anaphora_risk")
        if not donor or len(questions) != 2:
            continue
        other = questions[1 - j]
        if lexical(donor.text) == lexical(other):
            flags.add("exact_decoy")
            if fields[1 - j][0] != field[0]:
                flags.add("wrong_domain")
        decoy = overlap(donor.text, other)
        if decoy > 0 and decoy >= overlap(donor.text, question):
            flags.add("lexical_decoy")
    if not flags & {"anaphora_risk", "field_collision", "wrong_domain"}:
        flags.add("without_risk")
    return frozenset(flags)


def collect(calls, pool, book, visitor=None, check=lambda: None, blocked=None, remember=None):
    population, events = set(), {}
    uses, wordings, missing, risks = Counter(), Counter(), Counter(), Counter()
    signals = Counter(dict.fromkeys((
        "unique_same_field_other_call", "identical_lexemes", "disjoint_lexemes", "overlap_above_half",
        "native_multifield", "native_other_domain", "native_referent", "donor_soft_initial",
    ), 0))
    by_field = defaultdict(lambda: Counter({"requested": 0, "assigned": 0}))
    assignment = hashlib.sha256()
    current = None

    def rows():
        nonlocal current
        for name, row in calls:
            check()
            current = name
            if blocked is not None:
                for kind, stamp in fingerprint(name, row).items():
                    if stamp is not None and stamp in blocked[kind]:
                        raise ValueError("Overlapping evaluation splits")
                    if stamp is not None and remember is not None:
                        remember[kind].add(stamp)
            yield row

    def visit(index, turns, win):
        check()
        positions = (win.start,) if win.kind == "singleton" else (win.start, win.start + 2)
        fields = [turns[pos].field for pos in positions]
        questions = [data.mask(turns[pos].text) for pos in positions]
        donors = []
        for pos, field, question in zip(positions, fields, questions, strict=True):
            event = (index, pos)
            if event not in events:
                bucket = by_field[".".join(field)]
                bucket["requested"] += 1
                seen = book.fields.get(form(question), set())
                signals["native_multifield"] += any(candidate != field for candidate in seen)
                signals["native_other_domain"] += any(candidate[0] != field[0] for candidate in seen)
                signals["native_referent"] += not REFERENTS.isdisjoint(lexical(question))
                donor = book.choose(pool, current, pos, field, question)
                events[event] = donor
                if donor:
                    if (
                        donor.owner == owner(current) or not distinct(question, donor.text)
                        or book.fields[form(donor.text)] != {field}
                    ):
                        raise ValueError("Incorrect transfer assignment")
                    bucket["assigned"] += 1
                    signals["unique_same_field_other_call"] += 1
                    signals["donor_soft_initial"] += lexical(donor.text)[0] in INITIAL
                    common = overlap(question, donor.text)
                    signals["identical_lexemes"] += common == 1
                    signals["disjoint_lexemes"] += common == 0
                    signals["overlap_above_half"] += common > 0.5
                    uses[donor.owner] += 1
                    wordings[form(donor.text)] += 1
                else:
                    reason = "no_bank" if not book.banks.get((pool, field)) else "no_distinct_other_call"
                    missing[reason] += 1
                selection = [donor.owner, form(donor.text)] if donor else None
                assignment.update(data.canonical((owner(current), pos, field, form(question), selection)))
            donors.append(events[event])
        original = audit.cells(win)
        challenged = tuple(
            audit.Cell(cell.memory, donor.text) if donor else None
            for cell, donor in zip(original, donors * 2, strict=True)
        )
        flags = diagnostics(questions, fields, donors, book)
        risks.update(flags)
        population.update(c for c in challenged if c)
        if visitor:
            visitor(index, turns, win, Trial(original, challenged, TAGS[win.kind], tuple(donors), flags))

    survey, _ = data.survey(rows(), visit)
    packet = tuple(sorted(population, key=audit.Cell.key))
    if sum(uses.values()) + sum(missing.values()) != len(events) or signals["identical_lexemes"]:
        raise ValueError("Transfer assignment denominator or lexical separation changed")
    return {
        "survey": survey, "assignment": assignment.hexdigest(), "unique": len(packet),
        "audit": dict(signals), "by_field": {k: dict(v) for k, v in by_field.items()},
        "events": {"requested": len(events), "assigned": sum(uses.values()), "missing": dict(missing)},
        "sources": {"calls": len(uses), "forms": len(wordings), "max_call": max(uses.values(), default=0),
                    "max_form": max(wordings.values(), default=0)},
        "risk_windows": dict(risks),
    }, packet


def save(name, raw):
    path = WORK / name
    digest = data.digest(raw)
    if path.exists():
        p87.checked(path, digest, len(raw))
    else:
        p87.publish(path, raw)
    return {"sha256": digest, "bytes": len(raw)}


def read(name, info):
    return p87.checked(WORK / name, info["sha256"], info["bytes"])


def official(split, check):
    if split == "fixed":
        yield from audit.held_stream(check)
    elif split == "dev":
        validation = audit.development()
        for name, row in audit.train_stream(check):
            if name in validation:
                yield name, row
    else:
        raise ValueError("Unknown panel")


@dataclass(frozen=True, slots=True)
class Sample:
    cell: audit.Cell
    native: str
    target: int

    def encoded(self):
        return data.canonical({
            "memory": self.cell.memory, "query": self.cell.query, "native": self.native, "target": self.target,
        })

    @classmethod
    def unpack(cls, chunk):
        item = p87.json_object(chunk)
        cell = audit.Cell(tuple(map(tuple, item["memory"])), item["query"])
        row = cls(cell, item["native"], item["target"])
        if (
            type(row.target) is not int or not 0 <= row.target < len(cell.memory) or len(cell.memory) < 2
            or row.target > 0 and cell.memory[row.target][0] != row.native
            or data.mask(row.native) != row.native or not distinct(row.native, cell.query) or row.encoded() != chunk
        ):
            raise ValueError("Unbound training example")
        return row


def bank(ctx):
    check = ctx.budget.check
    excluded_ids = audit.development()

    def training():
        for name, row in audit.train_stream(check):
            if name not in excluded_ids:
                yield name, row

    roles = partition(name for name, _ in training())
    book = catalog(roles, training(), check)
    packet = book.encoded()
    if Catalog.unpack(packet).encoded() != packet:
        raise ValueError("Training catalog changed")
    seal = save("bank.json", packet)
    names = []
    collected = {"fit": [], "calibration": []}

    def recipients():
        for name, row in training():
            if roles[name] in collected:
                names.append(roles[name])
                yield name, row

    def supervision(i, turns, win, trial):
        for cell, original, target in zip(trial.cells, trial.original, trial.targets, strict=True):
            if cell is not None and len(cell.memory) > 1:
                collected[names[i]].append(Sample(cell, original.query, target).encoded())

    report, _ = collect(recipients(), "fit", book, supervision, check)
    if dict(Counter(names)) != {name: SPEC["lineage"]["sizes"][name] for name in collected}:
        raise ValueError("Wrong router split")
    sets = {}
    for name, rows in collected.items():
        if not rows:
            raise ValueError("Empty supervision")
        sets[name] = save(name + ".jsonl", b"".join(rows)) | {"rows": len(rows)}
    return {"catalog": seal, "summary": book.summary, "supervision": sets, "assignment": report}


def samples(ctx, name):
    info = ctx.result("bank")["supervision"][name]
    raw = read(name + ".jsonl", info)
    examples = [Sample.unpack(line) for line in raw.splitlines(keepends=True)]
    if len(examples) != info["rows"]:
        raise ValueError("Changed training count")
    return examples


def load_catalog(ctx):
    return Catalog.unpack(read("bank.json", ctx.result("bank")["catalog"]))


def freeze(ctx):
    check = ctx.budget.check
    frame = ctx.prior.result("audit")
    train = audit.projection(audit.population("train", frame))
    book = load_catalog(ctx)
    blocked = {k: set(v) for k, v in book.fingerprints.items()}
    panels, union, forms = {}, set(), set()
    for split in EVAL:
        remember = {k: set() for k in blocked}
        report, packet = collect(official(split, check), split, book, check=check, blocked=blocked, remember=remember)
        if (
            report["survey"]["counts"]["dialogs"] != SPEC["lineage"]["recipient_sets"][split]
            or split == "fixed" and report["survey"] != frame["held"]["survey"]
        ):
            raise ValueError("Changed official panel")
        current = {form(c.query) for c in packet}
        if forms & current or union.intersection(packet):
            raise ValueError("Shared donor wording")
        forms.update(current)
        union.update(packet)
        for k in blocked:
            blocked[k].update(remember[k])
        projection = audit.projection(packet)
        exposure = {
            k: {"prior": len(train[k]), "panel": len(projection[k]), "shared": len(train[k] & projection[k])}
            for k in projection
        }
        panels[split] = {
            "audit": report, "prior_overlap": exposure,
            "queries": save(split + ".jsonl", b"".join(c.encoded() for c in packet)),
        }
    if not union:
        raise ValueError("No assigned queries across either split")
    return {"panels": panels, "rows": len(union), "shared_forms": 0}


def population(ctx, split):
    info = ctx.result("freeze")["panels"][split]
    cells = audit.unpack(read(split + ".jsonl", info["queries"]))
    if len(cells) != info["audit"]["unique"]:
        raise ValueError("Changed recipient membership")
    return cells


def inputs(ctx):
    packet = tuple(sorted((row for split in EVAL for row in population(ctx, split)), key=audit.Cell.key))
    if len(packet) != ctx.result("freeze")["rows"] or len(set(packet)) != len(packet):
        raise ValueError("Duplicated or missing held query")
    return packet
