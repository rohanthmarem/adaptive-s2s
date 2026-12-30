from __future__ import annotations

from time import perf_counter_ns, process_time_ns

from scripts.decode_d58.audit import CACHE, verify_shadow
from scripts.decode_d58.policy import STOPS
from scripts.decode_d58.primitive import Twin
from scripts.decode_d58.score import PROMPT, STEPS, TOTAL, measured, numbers
from scripts.decode_d58.screen import observe
from scripts.decode_d58.target import Target
from scripts.reasoning_audio_repair.common import pin, require

from .contract import ORACLE, ORDERS
from .inputs import check_tokens, identity


STARTS = STEPS - 1


def walk(target, prompt, tokens, row, *, now=perf_counter_ns, cpu=process_time_ns):
    row.update(generated=0, discarded=0, pair_ns=[], pair_cpu_ns=[])
    try:
        require(len(prompt) == PROMPT and len(tokens) == TOTAL and tokens[-1] in STOPS
                and all(t not in STOPS for t in tokens[:-1]), "oracle input")
        cache = target._text.make_cache()
        for i, token in enumerate(tokens):
            if not i:
                branch = target.prefill(prompt, cache)
            elif i <= STARTS:
                start, begin_cpu = now(), cpu()
                branch, bonus = target.pair(tokens[i - 1], token, cache)
                elapsed_cpu, elapsed = cpu() - begin_cpu, now() - start
                row["pair_ns"].append(elapsed)
                row["pair_cpu_ns"].append(elapsed_cpu)
                require(bonus.token == tokens[i + 1] and bonus.state is not branch.state
                        and bonus.state is not cache and branch.state is not cache, "oracle second row")
                del bonus
                row["discarded"] += 1
            else:
                branch = target.single(tokens[i - 1], cache)
            require(branch.token == token, "oracle first row")
            if branch.state is not cache:
                cache[:] = branch.state
            target.committed(branch, cache)
            row["generated"] += 1
            del branch
        row["terminal"] = "stop"
    finally:
        target.close()


def retained(row):
    value = row["retained_bytes"]
    require(type(value) is int and value <= CACHE, "retained graph")


def check_probe(row, expected, audit):
    require(row["arm"] == "oracle" and row["identity_sha256"] == expected and ("shadow" in row) is audit
            and row["generated"] == TOTAL and row["terminal"] == "stop" and row["discarded"] == STARTS
            and row["paired_calls"] == 151 * STARTS, "oracle proof")
    numbers((row["wall_ns"], row["cpu_ns"]), 1)
    for key, bound, minimum in (("pair_ns", "wall_ns", 1), ("pair_cpu_ns", "cpu_ns", 0)):
        numbers(row[key], minimum)
        require(len(row[key]) == STARTS and sum(row[key]) <= row[bound], "verifier clocks")
    retained(row)
    if audit:
        verify_shadow(row["shadow"], dict(attempts=STARTS, hits=0))


def contrasts(data, expected):
    check_probe(data["audit"], expected, True)
    rows = data["first"] + data["warm"]
    require(len(data["first"]) == 2 and len(data["warm"]) == 8, "oracle population")
    result = []
    for i, order in enumerate((ORACLE, *ORDERS)):
        block = rows[2 * i:2 * i + 2]
        require(tuple(r["arm"] for r in block) == order, "oracle order")
        native, probe = block if order == ORACLE else reversed(block)
        require(native["paired_calls"] == 0 and native["identity_sha256"] == expected
                and "shadow" not in native and "common" not in native, "oracle control")
        retained(native)
        check_probe(probe, expected, False)
        result.append((measured(native)["feedback_ns"], probe["pair_ns"]))
    return result


def perform(agent, prompt, code, tokens, expected, data):
    from scripts.decode_d45_delivery import accepted

    check_tokens(tokens, expected)
    key = identity(expected)
    owner = agent.generator.generator
    mx = owner._mx
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    start, cpu = perf_counter_ns(), process_time_ns()
    engine = Twin(mx)
    data.update(setup_ns=perf_counter_ns() - start, setup_cpu_ns=process_time_ns() - cpu, audit={}, first=[], warm=[])

    def run(arm, audit, row):
        mx.synchronize()
        calls = engine.calls
        if arm == "native":
            trial = observe(agent, None, None, prompt, code, arm, False, row)
            require(tuple(trial.observed) == tokens, "oracle control IDs")
            actual = accepted(prompt, code, trial.observed, trial.text, trial.native, expected)
            row.update(identity_sha256=pin(actual), paired_calls=engine.calls - calls)
            require(row["identity_sha256"] == key and not row["paired_calls"], "oracle control approval")
            measured(row)
            del trial
        else:
            row.update(arm=arm)
            start, cpu = perf_counter_ns(), process_time_ns()
            target = Target(owner, code, engine, audit)
            walk(target, prompt, tokens, row)
            if audit:
                row.update(shadow=target.proof)
            del target
            mx.synchronize()
            mx.clear_cache()
            row.update(wall_ns=perf_counter_ns() - start, cpu_ns=process_time_ns() - cpu,
                       identity_sha256=key, paired_calls=engine.calls - calls)
        mx.synchronize()
        mx.clear_cache()
        row["retained_bytes"] = mx.get_active_memory() - baseline
        require(mx.get_cache_memory() == 0, "oracle cache")
        retained(row)
        if arm == "oracle":
            check_probe(row, key, audit)

    run("oracle", True, data["audit"])
    for name, order in (("first", ORACLE), ("warm", [arm for block in ORDERS for arm in block])):
        for arm in order:
            row = {}
            data[name].append(row)
            run(arm, False, row)
    start, cpu = perf_counter_ns(), process_time_ns()
    del engine
    mx.synchronize()
    mx.clear_cache()
    data.update(disposal_ns=perf_counter_ns() - start, disposal_cpu_ns=process_time_ns() - cpu)
    contrasts(data, key)
