import re
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from math import ceil
from statistics import median
from threading import Event, Lock, current_thread


ROWS = (0, 36, 72)
CUES = (0, 1, 2, 3)
ORDERS = tuple("".join(order) for order in permutations("ABC"))
MAX_PROMPT = 224
CAP = 192
VOCAB = 248320
STOPS = (248046, 248044)
CUT = 19
REPEATS = 3
BUDGET = 900
REFUSALS = ("edited", "aba", "resumed", "fallback")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def valid_ids(ids):
    return (
        type(ids) is tuple and 0 < len(ids) <= MAX_PROMPT
        and all(type(i) is int and 0 <= i < VOCAB and i not in (248044, 248070, 248076, 248071) for i in ids)
    )


@dataclass(frozen=True, slots=True)
class Prompt:
    owner: object
    epoch: int
    revision: int
    voice_end: int
    covered: int
    pcm: bytes
    text: bytes
    ids: tuple[int, ...]

    def __post_init__(self):
        require(
            self.owner is not None and valid_ids(self.ids)
            and all(type(x) is int and x >= 0 for x in (self.epoch, self.revision, self.voice_end, self.covered))
            and 0 < self.voice_end <= self.covered <= 480000
            and all(type(x) is bytes and len(x) == 32 for x in (self.pcm, self.text)),
            "Expected an immutable prompt and a verified turn prefix",
        )


class Turn:
    def __init__(self, decoder, key, current):
        require(type(key) is Prompt and callable(current), "Invalid turn lease")
        self._key = key
        self._decoder = decoder
        self._current = current
        self._thread = current_thread()
        self._cancelled = Event()
        self._lock = Lock()
        self._phase = "open"
        self._state = None

    def cancel(self):
        self._cancelled.set()
        with self._lock:
            self._state = None

    def _active(self):
        if not self._cancelled.is_set() and self._current() is True:
            return not self._cancelled.is_set()
        self._cancelled.set()
        return False

    def _check(self, phases):
        if current_thread() is not self._thread or self._phase not in phases:
            raise RuntimeError("Expected a single-use turn on the issuing worker")

    def prepare(self):
        self._check(("open",))
        self._phase = "building"
        try:
            if self._active():
                state = self._decoder.prepare(self._key.ids, self._active)
                if self._active():
                    require(state is not None, "Missing lower state")
                    with self._lock:
                        if not self._cancelled.is_set():
                            self._state = state
                            self._phase = "ready"
                            return True
            self.cancel()
            self._phase = "cancelled"
            return False
        except BaseException:
            self._phase = "spent"
            self.cancel()
            raise

    def finish(self, final, code, *, origin="stream", limit=CAP):
        self._check(("open", "ready", "cancelled"))
        self._phase = "spent"
        with self._lock:
            state, self._state = self._state, None
        require(type(final) is Prompt and origin in ("stream", "fallback", "declined"), "Invalid capture")
        if (
            origin == "declined" or not self._active()
            or final.owner is not self._key.owner or final.epoch != self._key.epoch
        ):
            return "revoked", None
        require(
            type(code) is int and code in CUES and type(limit) is int and 1 <= limit <= CAP,
            "Expected final hard cue and bounded decode",
        )
        route = "native"
        if state is not None:
            if origin == "stream" and self._key == final:
                route = "resume"
            else:
                route, state = "fresh", None
        data = self._decoder.decode(final.ids, code, state, limit, self._active)
        if not self._active():
            return "revoked", None
        require(data is not None, "Active decoder omitted output")
        return route, data


def panel(raw):
    import struct

    require(type(raw) is bytes and len(raw) == len(ROWS) * MAX_PROMPT * 8, "Wrong prompt payload size")
    prompts = []
    for row in struct.iter_unpack(f"<{MAX_PROMPT}q", raw):
        count = row.index(-1) if -1 in row else len(row)
        ids = row[:count]
        require(valid_ids(ids) and all(x == -1 for x in row[count:]), "Malformed P40 text prompt")
        prompts.append(ids)
    require(len(set(prompts)) == len(ROWS), "Expected three distinct P40 prompts")
    return tuple(prompts)


def render_order(case, repeat):
    order = ORDERS[case % len(ORDERS)]
    return order[repeat:] + order[:repeat]


def cases():
    for i, row in enumerate(ROWS):
        for code in CUES:
            yield i * len(CUES) + code, row, code


def finish_reason(tokens, limit):
    require(
        type(tokens) is list and 1 <= len(tokens) <= limit
        and all(type(t) is int and 0 <= t < VOCAB for t in tokens)
        and all(t < 248044 for t in tokens[:-1]),
        "Invalid generated sequence",
    )
    if tokens[-1] in STOPS:
        return "stop"
    if tokens[-1] >= 248044:
        return "reserved"
    require(len(tokens) == limit, "Truncated generated sequence")
    return "length" if limit == CAP else "first"


def _digest(value):
    return type(value) is str and bool(re.fullmatch("[0-9a-f]{64}", value))


def _positive(n):
    return type(n) is int and n > 0


def _distribution(ns):
    ordered = sorted(ns)
    return {
        "p50_ms": median(ordered) / 1e6,
        "p95_ms": ordered[ceil(len(ordered) * 0.95) - 1] / 1e6,
        "max_ms": ordered[-1] / 1e6,
    }


def _trial(obs, route, limit, length, zero_lead=False):
    require(set(obs) == {
        "route", "ids", "reason", "first_ns", "end_ns", "prep_ns", "cpu_ns",
        "state_length", "hybrid", "first_logits", "trajectory", "lower",
    }, "Unexpected trial fields")
    tokens = obs["ids"]
    require(
        obs["route"] == route and obs["reason"] == finish_reason(tokens, limit)
        and type(obs["state_length"]) is int and obs["state_length"] == length + len(tokens) - 1
        and all(_positive(obs[k]) for k in ("first_ns", "end_ns", "cpu_ns"))
        and obs["first_ns"] <= obs["end_ns"]
        and all(_digest(obs[k]) for k in ("hybrid", "first_logits", "trajectory"))
        and (len(tokens) != 1 or obs["first_logits"] == obs["trajectory"]),
        "Corrupted token, cache or clock record",
    )
    preparation = obs["prep_ns"]
    if route == "native":
        require(type(preparation) is int and preparation == 0, "Preparation in native arm")
    else:
        require(_positive(preparation), "Missing prefill time")
    if zero_lead:
        require(preparation < obs["first_ns"], "Zero-lead prefill excluded from timing")
    require(_digest(obs["lower"]) if route == "resume" else obs["lower"] is None, "Missing or stale boundary")
    return obs["end_ns"] + (0 if zero_lead else preparation)


def _same(left, right):
    return all(left[k] == right[k] for k in ("ids", "reason", "state_length", "hybrid", "trajectory", "first_logits"))


def _case(item, index, row, code, length):
    require(
        set(item) == {"row", "code", "length", "oracle", "trials"}
        and all(type(item[k]) is int for k in ("row", "code", "length"))
        and (item["row"], item["code"], item["length"]) == (row, code, length)
        and type(item["trials"]) is list and len(item["trials"]) == REPEATS,
        "Wrong prompt, cue or number of repetitions",
    )
    oracle = item["oracle"]
    require(
        set(oracle) == {"first", "first_logits", "hybrid", "lower", "elapsed_ns", "resident_bytes", "guard_bytes"}
        and all(_digest(oracle[k]) for k in ("first_logits", "hybrid", "lower"))
        and type(oracle["first"]) is int and 0 <= oracle["first"] < VOCAB
        and all(_positive(oracle[k]) for k in ("elapsed_ns", "resident_bytes", "guard_bytes"))
        and oracle["resident_bytes"] >= 2 * oracle["guard_bytes"],
        "Wrong independent native boundary audit",
    )
    total = oracle["elapsed_ns"]
    split = item["trials"][0]["C"]
    for repeat, trial in enumerate(item["trials"]):
        require(
            set(trial) == {"order", "A", "B", "C"} and trial["order"] == render_order(index, repeat),
            "Incorrect crossover order",
        )
        for arm in "ABC":
            result = trial[arm]
            limit = 1 if repeat or arm == "C" else CAP
            total += _trial(result, "native" if arm == "A" else "resume", limit, length, arm == "C")
            reference = oracle if arm == "A" else split
            require(
                result["ids"][0] == (oracle["first"] if arm == "A" else split["ids"][0])
                and result["first_logits"] == reference["first_logits"]
                and (len(result["ids"]) > 1 or result["hybrid"] == reference["hybrid"])
                and (arm == "A" or result["lower"] == split["lower"]),
                "Native or split replay inconsistency",
            )
    return total


def _summary(records, revisions):
    full = [r["trials"][0] for r in records]
    medians = {
        arm: [median(t[arm]["first_ns"] for t in r["trials"]) for r in records]
        for arm in "ABC"
    }
    returns = {arm: [t[arm]["end_ns"] for t in full] for arm in "AB"}
    gain = [a - b for a, b in zip(medians["A"], medians["B"], strict=True)]
    end_gain = [a - b for a, b in zip(returns["A"], returns["B"], strict=True)]
    exact = {
        "boundary": sum(r["oracle"]["lower"] == r["trials"][0]["C"]["lower"] for r in records),
        "prompt_cache": sum(r["oracle"]["hybrid"] == r["trials"][0]["C"]["hybrid"] for r in records),
        "first_logits": sum(t["A"]["first_logits"] == t["B"]["first_logits"] for t in full),
        "tokens": sum(t["A"]["ids"] == t["B"]["ids"] for t in full),
        "all_logits": sum(t["A"]["trajectory"] == t["B"]["trajectory"] for t in full),
        "exit_cache": sum(t["A"]["hybrid"] == t["B"]["hybrid"] for t in full),
    }
    eligible = (
        all(n == len(records) for n in exact.values())
        and median(gain) >= 20_000_000 and sum(n > 0 for n in gain) >= 10 and median(end_gain) >= 0
    )
    prep = [t["B"]["prep_ns"] for r in records for t in r["trials"]]
    return {
        "status": "candidate_for_opportunity_census" if eligible else "negative",
        "distinct_prompts": len(ROWS), "cases": len(records), "exact": exact,
        "terminals": {
            arm: {reason: sum(t[arm]["reason"] == reason for t in full) for reason in ("stop", "length", "reserved")}
            for arm in "AB"
        },
        "generated": {arm: sum(len(t[arm]["ids"]) for t in full) for arm in "AB"},
        "first": {k: _distribution(v) for k, v in medians.items()},
        "return": {k: _distribution(v) for k, v in returns.items()},
        "faster_first": sum(n > 0 for n in gain), "faster_return": sum(n > 0 for n in end_gain),
        "paired_first_ms": median(gain) / 1e6, "paired_return_ms": median(end_gain) / 1e6,
        "worst_first_regression_ms": max(0, -min(gain)) / 1e6,
        "worst_return_regression_ms": max(0, -min(end_gain)) / 1e6,
        "preparation": _distribution(prep),
        "charged_first": _distribution([
            median(t["B"]["first_ns"] + t["B"]["prep_ns"] for t in r["trials"]) for r in records
        ]),
        "charged_return": _distribution([t["B"]["end_ns"] + t["B"]["prep_ns"] for t in full]),
        "full_cpu": {arm: _distribution([t[arm]["cpu_ns"] for t in full]) for arm in "AB"},
        "peak_resident_bytes": max(r["oracle"]["resident_bytes"] for r in records),
        "peak_guard_bytes": max(r["oracle"]["guard_bytes"] for r in records),
        "revisions": {
            "fresh_exact": len(revisions),
            "wasted_prep_ns": sum(r["result"]["prep_ns"] for r in revisions),
            "median_penalty_ms": median(
                r["result"]["end_ns"] + r["result"]["prep_ns"] - full[r["case"]]["A"]["end_ns"]
                for r in revisions
            ) / 1e6,
            "first": _distribution([r["result"]["first_ns"] for r in revisions]),
            "return": _distribution([r["result"]["end_ns"] for r in revisions]),
            "charged_return": _distribution([r["result"]["prep_ns"] + r["result"]["end_ns"] for r in revisions]),
        },
    }


def check(receipt, raw):
    prompts = panel(raw)
    require(
        set(receipt) == {
            "study", "input_sha", "budget_s", "wall_ns", "warmup_ns", "records", "revisions",
            "cancellation", "summary", "work", "cold_first_ns",
        }
        and receipt["study"] == "D40" and receipt["input_sha"] == sha256(raw).hexdigest()
        and type(receipt["budget_s"]) is int and receipt["budget_s"] == BUDGET
        and _positive(receipt["wall_ns"]) and receipt["wall_ns"] <= BUDGET * 10**9
        and _positive(receipt["warmup_ns"]) and type(receipt["records"]) is list
        and _positive(receipt["cold_first_ns"]) and receipt["cold_first_ns"] <= receipt["warmup_ns"]
        and type(receipt["revisions"]) is list and len(receipt["revisions"]) == len(REFUSALS),
        "Invalid D40 worker manifest",
    )
    records = receipt["records"]
    require(len(records) == len(ROWS) * len(CUES), "Incomplete panel")
    accounted = receipt["warmup_ns"]
    for index, row, code in cases():
        item = records[index]
        n = len(prompts[ROWS.index(row)])
        accounted += _case(item, index, row, code, n)
        require(item["oracle"]["lower"] == records[index - code]["oracle"]["lower"], "Cue leaked below layer 19")
    for i, (reason, control) in enumerate(zip(REFUSALS, receipt["revisions"], strict=True)):
        require(
            set(control) == {"reason", "case", "result"} and control["reason"] == reason
            and type(control["case"]) is int and control["case"] == i,
            "Incorrect late edit control",
        )
        accounted += _trial(control["result"], "fresh", CAP, len(prompts[0]))
        require(_same(control["result"], records[i]["trials"][0]["A"]), "Stale state after a refused offer")
    cancellation = receipt["cancellation"]
    require(
        set(cancellation) == {"route", "elapsed_ns", "prep_ns", "emitted"}
        and cancellation["route"] == "revoked" and type(cancellation["emitted"]) is int
        and cancellation["emitted"] == 0 and _positive(cancellation["prep_ns"])
        and _positive(cancellation["elapsed_ns"]) and cancellation["elapsed_ns"] >= cancellation["prep_ns"],
        "Cancellation failure",
    )
    require(accounted + cancellation["elapsed_ns"] <= receipt["wall_ns"], "Impossible elapsed time")
    decisions = sum(
        len(t[arm]["ids"]) for r in records for t in r["trials"] for arm in "ABC"
    ) + sum(len(r["result"]["ids"]) for r in receipt["revisions"]) + 3
    attempts = len(records) * REPEATS + 1
    expected_work = {
        "preparations": 2 * attempts + len(REFUSALS) + 1, "resumptions": 2 * attempts,
        "native_prompts": attempts + len(REFUSALS), "decisions": decisions,
    }
    require(
        receipt["work"] == expected_work and all(_positive(n) for n in receipt["work"].values()),
        "Unaccounted lower work, generation or revocation",
    )
    summary = _summary(records, receipt["revisions"])
    require(receipt["summary"] == summary, "Incorrect D40 summary")
    return summary
