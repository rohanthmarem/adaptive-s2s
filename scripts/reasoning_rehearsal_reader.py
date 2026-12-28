import math
from dataclasses import dataclass

if __package__:
    from scripts import reasoning_rehearsal as r
else:
    import reasoning_rehearsal as r

check = r.check


def best(xs):
    return max(range(len(xs)), key=xs.__getitem__)


def probability(x):
    check(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1.000001, "probability")
    return min(1., x)


def distribution(xs, n):
    check(len(xs) == n and abs(sum(probability(x) for x in xs) - 1.) < 1e-5, "distribution")
    return best(xs)


@dataclass(frozen=True)
class Item:
    role: int
    turn: int
    start: int
    end: int
    words: str

    def location(self):
        return [self.turn, self.start, self.end]

    def identity(self):
        return [self.role, *self.location()]


@dataclass(frozen=True)
class Entry:
    item: Item | None = None
    score: float = 0.
    missing: float = 1.

    def present(self):
        return self.item is not None and self.score > self.missing


def extract(text, turn, role, code, plan):
    start, length = divmod(code, plan["features"]["max_span"])
    end = start + length + 1
    return Item(role, turn, start, end, r.phrase(text, start, end, plan))


def transition(previous, slot, text, turn, output, plan):
    operations, roles, span_score, code = output
    op = distribution(operations, 4)
    check(len(roles) == 2 and sum(map(probability, roles)) <= 1.00001, "roles")
    check(type(code) is int and 0 <= code, "span")
    hold, clear, uncertain, replace = operations
    unknown = max(0., 1. - sum(roles)) if slot < 2 else 0.
    missing = min(1., hold * previous.missing + clear + uncertain + replace * unknown)
    if op == 0:
        return Entry(previous.item, hold * previous.score, missing)
    if op in (1, 2):
        return Entry(None, 0., missing)
    role = best(roles) if slot < 2 else slot - 2
    score = replace * probability(span_score) * (roles[role] if slot < 2 else 1.)
    item = extract(text, turn, role, code, plan)
    return Entry(item, score, missing)


class State:
    def __init__(self):
        self.entries = (Entry(),) * 4
        self.count = 0

    def trace(self):
        return [e.item.identity() if e.present() else None for e in self.entries]

    def write(self, text, prediction, plan):
        r.validate_text(text, plan)
        check(len(prediction) == 4 and self.count < plan["features"]["max_turns"], "write_limit")
        self.entries = tuple(transition(e, slot, text, self.count, prediction[slot], plan)
                             for slot, e in enumerate(self.entries))
        self.count += 1
        check(self.nbytes() <= plan["runtime"]["max_persistent_bytes"], "state_budget")

    def pack(self):
        return r.wire.raw([self.count, [[vars(e.item) if e.item else None, e.score, e.missing] for e in self.entries]])

    def nbytes(self):
        return len(self.pack())


def decision(role, rule, source):
    return dict(route="conditional" if rule else "direct", role=role, rule=rule.location() if rule else None,
                source=source.location(), text=source.words)


def read(state, query, eligible, *, override=None, pointer=None):
    current, direction = query
    kind, cue = distribution(current, 5), distribution(direction, 2)
    if kind > 2 or (kind == 0 and not eligible):
        return r.abstain(), 0.
    score = current[kind]
    rule = None
    role = kind - 1
    if kind == 0:
        condition = state.entries[cue]
        if not condition.present():
            return r.abstain(), 0.
        rule = condition.item
        role = rule.role
        score *= direction[cue] * condition.score
    if pointer is not None:
        value = pointer[cue if kind == 0 else kind + 1]
        if value.present() and kind == 0:
            role = value.item.role
    else:
        value = override if override is not None and kind == 0 else state.entries[role + 2]
    if not value.present() or (pointer is not None and kind and value.item.role != role):
        return r.abstain(), 0.
    if override is not None and kind == 0:
        role = value.item.role
    return decision(role, rule, value.item), probability(score * value.score)


def select(answer, score, cut):
    if answer["route"] == "conditional" and (cut is None or score < cut):
        return r.abstain()
    return answer


def verbatim(answer, frame="{copy}"):
    check(answer["route"] in ("conditional", "direct") and type(frame) is str and frame.count("{copy}") == 1,
          "wrapper")
    outside = frame.replace("{copy}", "")
    check("{" not in outside and "}" not in outside and bool(answer["text"]), "unfilled_field")
    text = frame.replace("{copy}", answer["text"])
    check(text.count(answer["text"]) == 1, "multiple_payloads")
    return text


class Reader:
    def __init__(self, backbone, tokenizer, heads, plan, cut, *, session, authorized=False):
        check(authorized is True and type(session) is str and 0 < len(session) <= 128, "opt_in")
        if cut is not None:
            probability(cut)
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.heads = heads
        self.plan = plan
        self.cut = cut
        self.session = session
        self.enabled = True
        self.state = State()

    @classmethod
    def from_checkpoint(cls, backbone, tokenizer, snapshot, digest, plan, *, session, authorized=False):
        check(authorized is True and r.wire.pin(snapshot) == digest, "consent_and_checkpoint")
        check(not backbone.training and not any(p.requires_grad for p in backbone.parameters()), "frozen_backbone")
        from scripts import reasoning_rehearsal_model as model

        device = next(backbone.parameters()).device
        heads, cuts = model.restore(snapshot, plan, device, primary=True)
        return cls(backbone, tokenizer, heads, plan, cuts["edits"]["cut"], session=session, authorized=authorized)

    def revoke(self):
        self.enabled = False
        self.state = State()

    def active(self, session, confirmed, speaker):
        if not self.enabled or session != self.session or confirmed is not True or speaker != "user":
            self.revoke()
        return self.enabled

    def confirm(self, text, *, session, speaker, confirmed):
        if not self.active(session, confirmed, speaker):
            return False
        from scripts import reasoning_rehearsal_model as model
        try:
            output = model.confirmed(self.backbone, self.tokenizer, self.heads, text, self.plan)
            self.state.write(text, output, self.plan)
        except r.wire.Rejected:
            self.revoke()
            return False
        except Exception:
            self.revoke()
            raise
        return True

    def decide(self, text, *, session, ratio, valid, confirmed=True, speaker="user"):
        if not self.active(session, confirmed, speaker):
            return r.abstain()
        from scripts import reasoning_rehearsal_model as model
        try:
            eligible = r.valid_rate(ratio, valid, self.plan)
            query = model.request(self.backbone, self.tokenizer, self.heads, text, ratio, valid, self.plan)
            if best(query[0]) == r.CURRENT.index("stop"):
                self.revoke()
                return r.abstain()
            return select(*read(self.state, query, eligible), self.cut)
        except r.wire.Rejected:
            self.revoke()
            return r.abstain()
        except Exception:
            self.revoke()
            raise
