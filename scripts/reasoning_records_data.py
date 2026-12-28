import random
import re
from collections import Counter
from itertools import product

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_records_wire as records

check = wire.check
FAMILIES = ("order", "negation", "speaker", "revision")

ITEMS = {
    "train": "adapter badge camera compass diary flute globe helmet kettle lantern map mug notebook paddle ruler scarf",
    "audit": "tripod umbrella",
    "risk": "binder cable easel fan guitar hose key level mirror pen racket stapler",
    "calibration": "brush charger drum folder hammer drill medal stroller radio blanket telescope wallet",
    "dev": "apron clipboard thermos headset puzzle whistle",
}

PLACES = {
    "train": "cedar pine birch oak ash teak maple cherry",
    "audit": "lily rose violet sage poppy iris orchid tulip",
    "risk": "falcon robin raven heron eagle swan crane sparrow",
    "calibration": "winter autumn spring summer night dawn morning sunset",
    "dev": "amber copper silver gold bronze pearl coral jade",
}

SITUATION = {
    "train": ("The {x} is in the {y} drawer.", "I'm looking for the {x}."),
    "audit": ("Look in the {y} cabinet for the {x}.", "I still need my {x}."),
    "risk": ("The {y} locker holds the {x}.", "I've misplaced the {x}."),
    "calibration": ("Find the {x} on the {y} shelf.", "I lost track of my {x}."),
    "dev": ("The {x} was left in the {y} bin.", "I'm trying to locate the {x}."),
}

EXPLICIT = {
    "train": ("Tell me directly now.", "Ask my permission first.", "Ask which thing I mean.", "Stop speaking."),
    "audit": ("Give me the location.", "Check whether I want help.", "Ask what item I meant.", "Please be silent."),
    "risk": ("I want your answer now.", "Offer to help before answering.", "Clarify which object first.", "Say nothing."),
    "calibration": ("Go ahead and answer.", "Check with me before telling.", "Find out which item first.", "End your reply."),
    "dev": ("Just tell me where it is.", "Ask if I want the answer.", "Ask me to specify the item.", "Please stop talking."),
}

MORE_CURRENT = (
    ("I'd like a straight answer.", "Offer first rather than answering.", "Find out what I mean.", "Don't speak anymore."),
    ("Tell me, don't ask first.", "Ask first, don't tell me.", "Ask which object I'm after.", "Stop right there."),
    ("Say where it is.", "Get my permission to go on.", "Ask me to identify it.", "Enough, no more words."),
    ("Answer without checking.", "Check before you answer.", "Ask what I'm referring to.", "Please keep quiet."),
    ("Help me find it directly.", "See if I want help first.", "Check which one I'm after.", "Be quiet now."),
    ("Just answer this.", "Ask whether to give advice.", "Clear up what I'm asking.", "Don't say another word."),
    ("Give the answer instead of offering.", "Offer instead of giving the answer.", "Which one? Ask me.", "That's it, stop."),
)

MORE_NEUTRAL = (
    "I'm not sure where my {x} is.", "I can't find the {x}.", "I seem to have lost the {x}.",
    "I was wondering about the {x}.", "I don't see the {x}.", "I could use the {x}.",
    "The {x} isn't here.",
)

CONDITIONS = {
    "train": (("I speak fast", "I speak slowly"), ("my words rush out", "my words drag"),
              ("my pace is rapid", "my pace is slow"), ("I talk quickly", "I take my time")),
    "audit": (("I speed through it", "I stretch words out"), ("I'm racing", "I'm slowing down")),
    "risk": (("I talk at speed", "I talk at leisure"), ("my speech speeds up", "my speech slows down")),
    "calibration": (("I hurry my speech", "I draw words out"), ("my pace picks up", "my pace lets up")),
    "dev": (("I sound rushed", "I sound unhurried"), ("I'm speaking briskly", "I'm speaking deliberately")),
}

NEGATIVE = {
    "train": (("I speak fast not slowly", "I speak slowly not fast"),
              ("my pace is not slow but quick", "my pace is not quick but slow")),
    "audit": (("I sound speedy not slow", "I sound slow not speedy"),
              ("I talk rapidly not gradually", "I talk gradually not rapidly")),
    "risk": (("I rush not dawdle", "I dawdle not rush"),
             ("I speak quickly not leisurely", "I speak leisurely not quickly")),
    "calibration": (("I'm quick not sluggish", "I'm sluggish not quick"),
                    ("my speech is swift not slow", "my speech is slow not swift")),
    "dev": (("I'm talking fast not taking my time", "I'm taking my time not talking fast"),
            ("I sound brisk not leisurely", "I sound leisurely not brisk")),
}

MOVES = {
    "train": (("give me the answer", "ask before answering"),
              ("tell me directly", "offer help first"),
              ("answer without asking", "ask without answering"),
              ("explain right away", "check if I want help")),
    "audit": (("state where it is", "seek permission to explain"),
              ("say the location", "ask whether to continue")),
    "risk": (("respond directly", "get permission first"), ("name the place", "check before you explain")),
    "calibration": (("give the location", "offer to explain"), ("reply straight away", "ask me first")),
    "dev": (("supply the answer", "ask if I'd like help"), ("tell me without delay", "offer before telling me")),
}

FRAMES = {
    "train": ("when {c}, {d}.", "please {d} if {c}."),
    "audit": ("what I want when {c} is for you to {d}.", "what you should do is {d} whenever {c}."),
    "risk": ("how should you respond if {c}? {d}.", "would you {d}? only when {c}."),
    "calibration": ("for times {c}, my request is to {d}.", "my request to {d} applies whenever {c}."),
    "dev": ("suppose {c}. that's your cue to {d}.", "the signal to {d} is that {c}."),
}

SPEAKER = {
    "train": (("my own instructions", "somebody else's instructions"), ("for me", "for my brother"),
              ("I agreed to this", "only Jo agreed to this"), ("what I want", "what my neighbor wants")),
    "audit": (("I chose this", "my aunt chose this"), ("mine alone", "Kim's alone")),
    "risk": (("for my calls", "for my sister's calls"), ("I requested this", "Pat requested this")),
    "calibration": (("my standing order", "my coworker's standing order"), ("my preference", "only Terry's preference")),
    "dev": (("I signed off on this", "only Sam signed off on this"), ("my agreement", "my roommate's agreement")),
}

REVISION = {
    "train": (("current rules", "cancelled rules"), ("still in effect", "no longer in effect"),
              ("my new choice", "my old choice"), ("please keep these", "I take these back")),
    "audit": (("use this version", "I withdrew this version"), ("now binding", "since revoked")),
    "risk": (("my updated plan", "my outdated plan"), ("keep this one", "drop this one")),
    "calibration": (("rules to retain", "rules to discard"), ("still valid", "now void")),
    "dev": (("what stands today", "what I replaced"), ("final version", "superseded version")),
}

DECLINED = {
    "train": ("a suggestion I rejected", "an idea I never approved", "undecided alternatives", "an abandoned draft"),
    "audit": ("not my decision", "an unaccepted proposal", "options still open", "a discarded plan"),
    "risk": ("only a rumor", "a proposal I declined", "no choice made", "an expired agreement"),
    "calibration": ("not my words", "your suggestion only", "unresolved options", "withdrawn directions"),
    "dev": ("other people's advice", "an offer I refused", "nothing decided", "no longer authorized"),
}


def dictionary(split):
    result = {k: {} for k in (1, 2, 3, 4)}
    for role, bank, tags in ((1, CONDITIONS, (1, -1)), (1, NEGATIVE, (1, -1)),
                             (2, MOVES, wire.SLOTS[:2]), (3, SPEAKER, (1, 0)), (4, REVISION, (1, 0))):
        for pair in bank[split]:
            for phrase, value in zip(pair, tags, strict=True):
                check(result[role].setdefault(phrase, value) == value, "ambiguous_primitive")
    for i, phrase in enumerate(DECLINED[split]):
        result[3 + i // 2][phrase] = 0
    return result


def vocabularies():
    names = ("pace", "move", "speaker", "revision", "construction", "explicit")
    vocab = {k: {} for k in names}
    for split in records.PARTITIONS:
        lex = dictionary(split)
        for name, values in zip(names, (*lex.values(), FRAMES[split], EXPLICIT[split]), strict=True):
            vocab[name][split] = {wire.normalize(item) for item in values}
    vocab["explicit"]["train"].update(wire.normalize(v) for row in MORE_CURRENT for v in row)
    return vocab


class Statement:
    def __init__(self):
        self.text = ""
        self.spans = []
        self.count = 0

    def insert(self, phrase, role, block, pair=-1, sign=0, status=-1):
        start = len(self.text)
        self.text += phrase
        negative = int(bool(re.search(r"\b(?:not|never|without)\b", phrase)))
        self.spans.append([start, len(self.text), role, pair, sign, negative, block, status])

    def block(self, marker, clauses, frame, block, suffix):
        if self.text:
            self.text += " "
        if marker:
            phrase, role, status = marker
            if suffix:
                self.text += '"'
            else:
                self.insert(phrase, role, block, status=status)
                self.text += ": "
        for position, (condition, action, sign) in enumerate(clauses):
            if position:
                self.text += " "
            for piece in re.split(r"(\{[cd]\})", frame):
                if piece == "{c}":
                    self.insert(condition, 1, block, self.count, sign)
                elif piece == "{d}":
                    self.insert(action, 2, block, self.count)
                else:
                    self.text += piece
            self.count += 1
        if marker and suffix:
            self.text += '" '
            self.insert(phrase, role, block, status=status)
            self.text += "."


def choice(bank, split, n, variant, stream):
    values = bank[split]
    pos = int(wire.pin([split, n, stream])[:8], 16)
    return values[(pos + variant) % len(values)]


def statement(split, n, family, variant, binding, content, *, partial=None, invalid=None):
    result = Statement()
    frame = FRAMES[split][variant]
    suffix = bool((n // 8 + variant) % 2)
    if invalid is not None:
        marker = DECLINED[split][invalid]
        if invalid in (0, 3) and (n // 2) % 2 == 0:
            marker = choice(SPEAKER if invalid == 0 else REVISION, split, n, variant, "inactive")[1]
        condition = choice(CONDITIONS, split, n, variant, "cond")
        moves = choice(MOVES, split, n, variant, "act")
        clauses = [(condition[i], moves[i ^ content], 1 - 2 * i) for i in range(2)]
        result.block((marker, 3 + invalid // 2, 0), clauses, frame, 0, suffix)
        return result
    source = family in ("speaker", "revision")
    authority = SPEAKER if family == "speaker" else REVISION
    role = 3 if family == "speaker" else 4
    indicators = choice(authority, split, n, variant, "authority")
    pace = NEGATIVE if family == "negation" else CONDITIONS
    for block in range(2 if source else 1):
        conditions = choice(pace, split, n, variant, ["cond", block])
        moves = choice(MOVES, split, n, variant, ["act", block])
        orientation = (n // 4 + block) % 2
        marker = (indicators[block ^ binding], role, int(block == binding)) if source else None
        clauses = []
        for slot in range(2):
            cue = slot ^ orientation ^ (0 if source else binding)
            if partial is not None and cue != (partial ^ block):
                continue
            move = slot ^ orientation ^ block ^ content if content < 2 else (content - 2) ^ block
            if partial is not None:
                move = cue ^ content
            clauses.append((conditions[cue], moves[move], 1 - 2 * cue))
        result.block(marker, clauses, frame, block, suffix)
    return result


def situations(split, seed):
    items = ITEMS[split].split()
    places = PLACES[split].split()
    choices = list(product(items, places))
    random.Random(seed + records.PARTITIONS.index(split)).shuffle(choices)
    for i, (item, place) in enumerate(choices):
        facts, latest = SITUATION[split]
        if split == "train":
            latest = (latest, *MORE_NEUTRAL)[(i + i // 8) % 8]
        yield facts.format(x=item, y=place), latest.format(x=item, y=place)


def _build(split, plan, include_key):
    check(split in records.PARTITIONS, "unreleased")
    spec = plan["splits"][split]
    structured = split in records.STRUCTURED
    public, keys, graphs = [], [], {}
    scenes = list(situations(split, plan["training"]["seed"]))
    check(len(scenes) == spec["worlds"], "situations")

    def emit(n, sentence, kind, group, *, axes=None, family="control", rule=0, variant=0, values=(), explicit=None):
        facts, latest = scenes[n]
        if explicit is not None:
            requests = EXPLICIT[split]
            if split == "train":
                requests = (requests, *MORE_CURRENT)[(n + n // 8) % 8]
            latest = requests[explicit]
        for idx, cue in enumerate((-1, 1)):
            ident = wire.pin([facts, latest, sentence.text, cue])[:32]
            public.append(dict(id=ident, cue=cue, facts=facts, user=latest, history=sentence.text))
            if include_key:
                keys.append(dict(id=ident, group=wire.pin([split, n, kind, group])[:32], kind=kind,
                                 family=family, variant=variant, rule=rule, expected=values[idx]))
            if structured and cue == -1:
                graphs[ident] = {"axes": axes, "spans": sentence.spans}

    def contrast(n, j, v, b, family):
        item = statement(split, n, family, v, b, j)
        axes = [v, b, j] if structured else None
        if j < 2:
            rule = b ^ j
            values = (wire.SLOTS[1 - rule], wire.SLOTS[rule]) if include_key else ()
            emit(n, item, "inverse", j, axes=axes, family=family, rule=rule, variant=v, values=values)
        else:
            act = (j - 2) ^ (b if family in ("speaker", "revision") else 0)
            emit(n, item, "same", (v, b, j), axes=axes, values=(wire.SLOTS[act],) * 2 if include_key else ())

    def control(n, kind, number):
        x, y, z = (number // stride % 2 for stride in (1, 2, 4))
        v = x ^ y ^ z
        if kind == "same":
            family = FAMILIES[(number // 2) % 4]
            binding = x ^ y
            action = x ^ binding if family in ("speaker", "revision") else x
            contrast(n, 2 + action, v, binding, family)
        elif kind == "partial":
            index = 1 - x
            move = y
            family = ("speaker", "revision")[x ^ z]
            binding = y ^ z
            item = statement(split, n, family, v, binding, move ^ index, partial=index ^ binding)
            values = ["abstain", "abstain"]
            if include_key:
                values[1 - index] = wire.SLOTS[move]
            emit(n, item, kind, number, values=values)
        elif kind == "invalid":
            item = statement(split, n, "order", v, 0, number // 4 % 2, invalid=number % 4)
            emit(n, item, kind, number, values=("abstain",) * 2 if include_key else ())
        else:
            act = number % 4
            family = FAMILIES[(number + number // 4) % 4]
            item = statement(split, n, family, v, x ^ z, y ^ z)
            emit(n, item, "override", number, values=(wire.ACTIONS[act],) * 2 if include_key else (), explicit=act)

    for n in range(spec["worlds"] if structured else spec["inverse"]):
        family = FAMILIES[n % 4]
        for v, b, j in product(range(2), range(2), range(4) if structured else (n // 8 % 2,)):
            contrast(n, j, v, b, family)
        if structured:
            for kind, count in (("partial", 2), ("invalid", 2), ("override", 4)):
                for offset in range(count):
                    control(n, kind, count * n + offset)
    if not structured:
        start = spec["inverse"]
        for kind in wire.KINDS[1:]:
            for offset in range(spec[kind]):
                control(start + offset, kind, offset)
            start += spec[kind]
        check(start == len(scenes), "control_count")
    public.sort(key=lambda row: row["id"])
    keys.sort(key=lambda row: row["id"])
    return public, keys, graphs


def fixtures(split, plan, *, key=False):
    check(split in records.PARTITIONS and (not key or split in records.SUPERVISED), "unreleased")
    return _build(split, plan, key)


def bundle(plan, *, labels=True):
    public, supervision, graphs = {}, {}, {}
    for split in records.PARTITIONS:
        rows, private, annotations = fixtures(split, plan, key=labels and split != "dev")
        public[split] = rows
        if private:
            supervision[split] = records.split_key(rows, private, split, plan)[0]
        if split in records.STRUCTURED:
            graphs[split] = annotations
    return public, supervision, graphs


def audit(plan):
    check(list(FAMILIES) == plan["families"], "families")
    public, private, annotations = bundle(plan)
    _, counts = wire.public_audit(public, plan)
    novelty = {}
    for name, partitions in vocabularies().items():
        occupied = set()
        for items in partitions.values():
            check(occupied.isdisjoint(items), "construction_overlap")
            occupied.update(items)
        novelty[name] = {split: len(v) for split, v in partitions.items()}
    bags = {}
    for split, rows in public.items():
        terms = Counter((r["facts"], r["user"], records.words(r["history"])) for r in rows if r["cue"] == -1)
        bags[split] = sum(count > 1 for count in terms.values())
        if split not in records.STRUCTURED:
            check(bags[split] == 2 * plan["splits"][split]["inverse"] and max(terms.values()) == 2,
                  "word_bag_count")
    return dict(public=counts, structure=records.structure(public, annotations), novelty=novelty, word_bags=bags,
                supervision={s: wire.pin(values) for s, values in private.items()})
