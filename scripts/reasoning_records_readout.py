import math
import time

import torch

if __package__:
    from scripts import reasoning_records_model as model
else:
    import reasoning_records_model as model

base = model.base
wire = model.wire
records = model.records
check = wire.check


def predicted(heads, bank, arm):
    batches = []
    indices = torch.arange(len(bank.positions), device=bank.current.device)
    for i in indices.split(32):
        read = heads.predict(bank.rows(i), arm)
        batches.append((read.logits, read.margin, read.certainty))
    return model.Read(*(torch.cat(field) for field in zip(*batches, strict=True)))


def attributes(gate, slots, margin, certainty):
    support = slots[..., :2].sum(-1)
    conditional = slots[..., :2].amax(-1) / support.clamp_min(1e-20)
    return torch.stack((gate[:, :1].expand_as(support), support, conditional,
                        1 - model.entropy(slots), margin, certainty), -1)


def calibrator(x, target, cfg):
    x = x.flatten(0, 1)
    y = target.flatten().float()
    check(len(x) > 0 and bool(torch.isfinite(x).all()), "calibration_inputs")
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(.05)
    standardized = (x - mean) / scale
    weight = torch.zeros_like(mean)
    intercept = torch.zeros((), device=x.device)
    for _ in range(cfg["risk_steps"]):
        grad = (standardized @ weight + intercept).sigmoid() - y
        delta = standardized.T @ grad / len(y) + cfg["risk_l2"] * weight
        weight = (weight - cfg["risk_lr"] * delta).clamp_min(0)
        intercept -= cfg["risk_lr"] * grad.mean()
    coefficients = weight / scale
    return dict(weights=coefficients.tolist(), bias=float(intercept - coefficients @ mean), count=len(y))


def constants(rules, device):
    return {k: torch.tensor(d["weights"], device=device) for k, d in rules["risk"].items()}


def situation(gate, read, arm, rules, weights, mute=False):
    slots = (read.logits / rules["temperatures"][arm]).softmax(-1)
    margin, confidence = read.margin, read.certainty
    if mute:
        slots, margin, confidence = [v.mean(1, keepdim=True).expand_as(v) for v in (slots, margin, confidence)]
    x = attributes(gate, slots, margin, confidence)
    score = (x @ weights[arm] + rules["risk"][arm]["bias"]).sigmoid()
    return slots, score


def decisions(gate, slots, score, cut, cfg, variant="", absent=False):
    explicit, trusted = base.choice(gate, cfg)
    action = slots.argmax(-1)
    if variant == "slot":
        explicit = torch.zeros_like(explicit)
    if variant in ("slot", "raw", "slot_only"):
        trusted = torch.ones_like(trusted)
    current = (explicit > 0) & trusted
    eligible = ((explicit == 0) & trusted)[:, None] & (action < 2)
    eligible &= torch.isfinite(slots).all(-1) & torch.isfinite(score)
    if variant == "legacy":
        eligible &= base.choice(slots, cfg)[1]
    elif variant in ("", "slot_only"):
        eligible &= score >= (cut if cut is not None else 2.)
    else:
        check(variant in ("gate_only", "slot", "raw"), "variant")
    if absent:
        eligible = torch.zeros_like(eligible)
    act = torch.where(current[:, None], explicit[:, None] - 1, torch.where(eligible, action, 4))
    route = torch.where(current[:, None], 1, torch.where(eligible, 0, 2))
    return torch.stack((act, route), -1)


@torch.no_grad()
def fit_risk(heads, bank, target, plan, guard):
    cfg = plan["calibration"]
    current = heads.gate(bank.current[bank.positions[:, 1]])
    fit = {"gate": base.temperature(current, target.current, cfg)}
    gate = (current / fit["gate"]["value"]).softmax(-1)
    neutral = target.current == 0
    weights = {}
    for arm in plan["comparisons"]:
        guard()
        read = predicted(heads, bank, arm)
        y = target.slots[neutral]
        fit[arm] = base.temperature(read.logits[neutral].flatten(0, 1), y.flatten(), cfg)
        slots = (read.logits / fit[arm]["value"]).softmax(-1)
        x = attributes(gate, slots, read.margin, read.certainty)[neutral]
        correct = (slots[neutral].argmax(-1) == y) & (y != 2)
        weights[arm] = calibrator(x, correct, cfg)
    return dict(temperatures={a: v["value"] for a, v in fit.items()}, risk=weights), fit


@torch.no_grad()
def calibrate(heads, bank, target, rules, plan, guard):
    gate = (heads.gate(bank.current[bank.positions[:, 1]]) / rules["temperatures"]["gate"]).softmax(-1)
    cfg = plan["calibration"]
    constants_by_arm = constants(rules, gate.device)
    cuts, selection = {}, {}
    for arm in plan["comparisons"]:
        guard()
        slots, score = situation(gate, predicted(heads, bank, arm), arm, rules, constants_by_arm)
        current = decisions(gate, slots, score, None, cfg, variant="gate_only")
        check(bool(torch.isfinite(score).all()), "calibration_score")
        events, forced = [], []
        for moves, ranks, label, expected in zip(current.tolist(), score.tolist(), target.current.tolist(),
                                                  target.slots.tolist(), strict=True):
            if label:
                continue
            for (move, route), confidence, act in zip(moves, ranks, expected, strict=True):
                if route == 1:
                    forced.append((act != 2, False))
                else:
                    events.append((confidence if route == 0 else None, act != 2, move == act))
        cut, metrics = records.select_cut(events, plan, forced)
        cuts[arm] = cut
        result = decisions(gate, slots, score, cut, cfg)
        explicit = target.current != 0
        correct = (result[..., 0] == target.current[:, None] - 1) & (result[..., 1] == 1)
        metrics["explicit_ok"] = bool(correct[explicit].all())
        metrics["explicit"] = int(correct[explicit].sum())
        metrics["cut"] = cut
        metrics["accepted_neutral"] = int((result[~explicit, :, 1] != 2).sum())
        check(metrics["accepted_neutral"] == metrics["accepted"], "threshold_replay")
        selection[arm] = metrics
    return rules | {"cuts": cuts}, selection


def validate(rules, plan):
    names = set(plan["comparisons"])
    check(set(rules) == {"temperatures", "risk", "cuts"}
          and set(rules["temperatures"]) == names | {"gate"} and set(rules["risk"]) == set(rules["cuts"]) == names,
          "calibration_keys")
    check(all(v in plan["calibration"]["temperatures"] for v in rules["temperatures"].values()), "temperature")
    for name in names:
        cut = rules["cuts"][name]
        risk = rules["risk"][name]
        check(cut is None or 0 <= cut <= 1, "threshold")
        check(set(risk) == {"weights", "bias", "count"} and risk["count"] > 0
              and len(risk["weights"]) == len(plan["calibration"]["error_features"])
              and all(0 <= v < math.inf for v in risk["weights"]) and math.isfinite(risk["bias"]), "risk_model")


@torch.no_grad()
def predict(heads, bank, rules, packet, plan):
    validate(rules, plan)
    gate = (heads.gate(bank.current[bank.positions[:, 1]]) / rules["temperatures"]["gate"]).softmax(-1)
    cfg = plan["calibration"]
    weights = constants(rules, gate.device)
    choices, ranks = {}, {k: {} for pair in packet.pairs for k in pair}
    for arm in plan["comparisons"]:
        read = predicted(heads, bank, arm)
        slots, score = situation(gate, read, arm, rules, weights)
        cut = rules["cuts"][arm]
        check(bool(torch.isfinite(slots).all() & torch.isfinite(score).all()), "forecast")
        for variant in ("", "raw", "slot", "legacy", "gate_only", "slot_only"):
            name = arm + ("_" + variant if variant else "")
            if name in plan["arms"]:
                choices[name] = decisions(gate, slots, score, cut, cfg, variant)
        trusted = decisions(gate, slots, score, None, cfg, "gate_only")[..., 1]
        for ids, scores, routes in zip(packet.pairs, score.tolist(), trusted.tolist(), strict=True):
            for ident, value, route in zip(ids, scores, routes, strict=True):
                ranks[ident][arm] = value if route == 0 else None
        if arm == "records":
            choices["absent"] = decisions(gate, slots, score, cut, cfg, absent=True)
            choices["reversed"] = choices[arm].flip(1)
            reverse = torch.tensor(packet.flip, device=gate.device) == -1
            choices["shuffle"] = torch.where(reverse[:, None, None], choices["reversed"], choices[arm])
            muted = situation(gate, read, arm, rules, weights, mute=True)
            choices["mute"] = decisions(gate, *muted, cut, cfg)
            for mode in ("uniform", "nearest"):
                altered = situation(gate, predicted(heads, bank, mode), arm, rules, weights)
                choices[mode] = decisions(gate, *altered, cut, cfg)
    for arm in ("lexical", "latest"):
        slots = predicted(heads, bank, arm).logits.softmax(-1)
        choices[arm] = decisions(gate, slots, slots[..., 0], None, cfg, "raw")
    check(set(choices) == set(plan["arms"]), "arm_set")
    return base.join({k: v.tolist() for k, v in choices.items()}, packet.pairs), ranks


def select(heads, memory, latest, rules, weights, cue, plan, arm="records"):
    gate = (heads.gate(latest) / rules["temperatures"]["gate"]).softmax(-1)
    slots, score = situation(gate, heads.read(memory, latest, arm), arm, rules, weights)
    actions = decisions(gate, slots, score, rules["cuts"][arm], plan["calibration"], absent=cue is None)
    choice, route = actions[0, int(cue == 1)].tolist()
    return wire.ACTS[choice], wire.ROUTES[route]


@torch.no_grad()
def cost(heads, rules, plan, device, guard):
    cfg = plan["runtime"]
    n, d = cfg["history_tokens"], plan["features"]["width"]
    gen = torch.Generator(device="cpu").manual_seed(plan["training"]["seed"])
    sample = model.Features(torch.randn(1, n, d, generator=gen).to(device),
                            torch.ones(1, n, device=device, dtype=torch.bool),
                            torch.randn(1, d, generator=gen).to(device), torch.zeros(1, d, device=device),
                            torch.randn(1, n, d, generator=gen).to(device),
                            torch.randn(1, n, d, generator=gen).to(device))
    weights = constants(rules, device)
    names = plan["comparisons"]
    measurements = {k: {arm: [] for arm in names} for k in ("write", "cached", "recompute")}
    sizes = {}
    for i in range(-cfg["warmups"], cfg["timing_pairs"]):
        pivot = i % len(names)
        cue = -1 if i % 2 else 1
        for arm in names[pivot:] + names[:pivot]:
            guard()
            base.synchronize(device)
            begin = time.perf_counter_ns()
            cache = heads.write(sample, arm)
            base.synchronize(device)
            middle = time.perf_counter_ns()
            answer = select(heads, cache, sample.latest, rules, weights, cue, plan, arm)
            base.synchronize(device)
            end = time.perf_counter_ns()
            direct = select(heads, heads.write(sample, arm), sample.latest, rules, weights, cue, plan, arm)
            base.synchronize(device)
            finish = time.perf_counter_ns()
            check(answer == direct, "cache_replay")
            if i >= 0:
                measurements["write"][arm].append((middle - begin) / 1e6)
                measurements["cached"][arm].append((end - middle) / 1e6)
                measurements["recompute"][arm].append((finish - end) / 1e6)
            contents = vars(cache).values() if isinstance(cache, model.Record) else (cache,)
            sizes[arm] = sum(v.element_size() * v.numel() for v in contents)
    return dict(history_tokens=n, warmups=cfg["warmups"], cache_bytes=sizes, milliseconds=measurements)


@torch.no_grad()
def cold_cost(heads, rules, plan, lm, tok, rows, guard):
    device = next(lm.parameters()).device
    weights = constants(rules, device)
    values = {k: [] for k in records.cold_fields(plan)}
    contexts = sorted({wire.context(row) for row in rows}, key=lambda k: wire.pin(["cold", k]))
    for i in range(plan["runtime"]["prefill_pairs"]):
        guard()
        facts, user, history = contexts[i % len(contexts)]
        base.synchronize(device)
        times = [time.perf_counter_ns()]
        frame, _ = records.history_frame(tok, history, plan)
        times.append(time.perf_counter_ns())
        final, lexical, middle, words = model.index_batch(lm, [frame])[0]
        base.synchronize(device)
        times.append(time.perf_counter_ns())
        x = model.Features(final[None], torch.ones(1, len(final), device=device, dtype=torch.bool),
                           torch.zeros_like(lexical)[None], lexical[None], middle[None], words[None])
        cache = heads.write(x, "records")
        base.synchronize(device)
        times.append(time.perf_counter_ns())
        query = records.current_frame(tok, facts, user, plan)
        times.append(time.perf_counter_ns())
        latest = model.current_batch(lm, [query])
        base.synchronize(device)
        times.append(time.perf_counter_ns())
        cue = 1 if i % 2 else -1
        observed = select(heads, cache, latest, rules, weights, cue, plan)
        base.synchronize(device)
        times.append(time.perf_counter_ns())
        durations = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
        for name, value in zip(records.COLD, [*durations, sum(durations)], strict=True):
            values[name].append(value)
        names = plan["comparisons"]
        pivot = i % len(names)
        for arm in names[pivot:] + names[:pivot]:
            guard()
            base.synchronize(device)
            begin = time.perf_counter_ns()
            memory = heads.write(x, arm)
            base.synchronize(device)
            stored = time.perf_counter_ns()
            selected = select(heads, memory, latest, rules, weights, cue, plan, arm)
            base.synchronize(device)
            end = time.perf_counter_ns()
            uncached = select(heads, heads.write(x, arm), latest, rules, weights, cue, plan, arm)
            base.synchronize(device)
            finish = time.perf_counter_ns()
            check(uncached == selected and (arm != "records" or observed == selected), "cold_replay")
            values[arm + "_store"].append((stored - begin) / 1e6)
            values[arm + "_read"].append((end - stored) / 1e6)
            values[arm + "_recompute"].append((finish - end) / 1e6)
    return values
