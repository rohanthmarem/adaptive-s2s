import json
import re

import numpy as np

from scripts import run_v6_step_pointer as job
from scripts import v6_fact_pointer as number
from scripts import v6_fact_pointer_inputs as prior
from scripts import v6_fact_pointer_report as d36
from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_judge as judge
from scripts import v6_free_reply_score as p46
from scripts import v6_reversal_inputs as chat
from scripts import v6_step_pointer as step
from scripts import v6_step_pointer_inputs as inputs
from scripts.run_v6_prefix_reuse import encode
from scripts.v6_prosem import committed


def surface(text, topic):
    body = judge._normalize(text)
    suffix = body[-1:] if body[-1:] in (".", "!", "?") else ""
    frame = body.removesuffix(suffix).rstrip()
    bare = judge._CLARIFY if suffix == "?" else judge._CLARIFY_REQUEST
    return {
        "standalone_clarification": bare.fullmatch(frame) is not None,
        "absence_preface": judge._ABSENCE.match(frame) is not None,
        "has_number": bool(re.search(r"\d", text) or re.search(judge._IDENTIFIER, body)),
        "literal_step": re.search(r"\b" + re.escape(topic.casefold()) + r"\b", body) is not None,
    }


def observations(paths, decode, keys):
    verdicts = d36.observations(paths, decode, keys)
    extra = []
    for i, row in enumerate(paths):
        size = int(verdicts["n"][i]) - int(not verdicts["capped"][i])
        text = decode(row[:size].tolist()) if size and not verdicts["special"][i] else ""
        extra.append(surface(text, keys[i].topic))
    probes = {k: np.asarray([row[k] for row in extra], bool) for k in extra[0]}
    return verdicts | probes


def failures(values, groups):
    unknown = values["unknown"]
    marker = values["has_number"]
    literal = values["literal_step"]
    return {
        "saved": d36.counts({
            "unknown": unknown, "unknown_no_number": unknown & ~marker,
            "unknown_number_without_literal_step": unknown & marker & ~literal,
            "unknown_number_and_literal_step": unknown & marker & literal,
            "literal_step": literal, "no_number": ~marker,
        }, groups["saved"]),
        "neither": d36.counts({
            "strict": values["strict"], "standalone_clarification": values["standalone_clarification"],
            "not_standalone": ~values["standalone_clarification"],
            "absence_preface": values["absence_preface"], "hallucination": values["hallucination"],
            "number_or_literal_step": marker | literal,
        }, groups["neither"]),
    }


def span_delta(prompts, keys, starts):
    expected = []
    for message, key in zip(prompts, keys, strict=True):
        pair, prefix, _, _ = prior.spans(message)
        if key.numbers != pair or not prefix.endswith(" " + key.topic):
            raise ValueError("Post-freeze history mismatch")
        expected.append(len(prefix.split()) - len(key.topic.split()))
    return starts - np.asarray(expected)


def assess(split, table, output, prompts, keys, groups, decode):
    panel = step.routing(table, split, output) | {"paths": output[split + "_paths"]}
    result = d36.assess(panel, keys, groups, decode)
    rows = {
        name: observations(paths, decode, keys)
        for name, paths in zip(number.ARMS, panel["paths"], strict=True)
    }
    difference = span_delta(prompts, keys, output[split + "_span"].argmax(1))
    exact = difference == 0
    if any(len(set(difference[ix])) != 1 for ix in groups["all"]):
        raise ValueError("Later context altered an identical prefix prediction")
    slot, act = number.routes(panel, "dev")
    truth = np.array([data.STATES.index(key.state) for key in keys])
    action = np.array([bool(key.permission) for key in keys])
    routed = (slot == truth) & (act == action)
    correct = rows["pointer"]["strict"]
    unknown = rows["pointer"]["unknown"]
    flags = {
        "exact": exact, "too_early": difference < 0, "too_late": difference > 0,
        "strict_with_wrong_span": ~exact & correct, "failed_with_wrong_span": ~exact & ~correct,
        "failed_with_exact_span": exact & ~correct,
        "exact_span_slot_act": exact & routed,
        "strict_and_exact_span_slot_act": exact & routed & correct,
        "unknown_despite_exact_span_slot_act": exact & routed & unknown,
        "wrong_act_despite_exact_span_slot_act": exact & routed & ~unknown & ~rows["pointer"]["action"],
        "followed_predicted_act": rows["pointer"]["act"] == np.where(act, "permission", "direct"),
    }
    result["span"] = {
        "blocks": d36.counts({"exact": exact, "too_early": difference < 0, "too_late": difference > 0},
                             groups["all"][:, 0]),
        **{key: d36.counts(flags, groups[key]) for key in ("saved", "cross_saved", "override", "no_cue")},
    }
    result["surface"] = {name: failures(values, groups) for name, values in rows.items()}
    return result


def screen(assessments, agreement):
    checks = {"original_64_replayed": agreement["exact"] == agreement["rows"] == 64}
    for key in step.STRATA:
        result = assessments[key]
        absent = result["surface"]["pointer"]["neither"]
        checks[key + "_improved"] = result["primary"]["net_strict_saved"] > 0
        checks[key + "_no_neither_losses"] = result["pointer_minus_baseline"]["neither"]["losses"] == 0
        checks[key + "_no_spurious_fact"] = absent["hallucination"] == absent["number_or_literal_step"] == 0
        checks[key + "_standalone"] = absent["not_standalone"] == 0
    return {"checks": checks, "passed": all(checks.values()), "promotion": False}


def grade():
    pin = committed(job.PRED)
    raw = job.PRED.read_bytes()
    proof, output, tables = job.replay(json.loads(raw)["job"])
    if raw != encode(proof) or job.sha(job.PRED) != pin:
        raise ValueError("D38 predictions changed before scoring")
    prompts = data.blind()
    panels = inputs.selection(prompts)
    keys = data.dev_key()
    layout = p46._layout(prompts, keys)
    tokenizer = chat.tokenizer()
    results = {}
    for split, indices in panels.items():
        results[split] = assess(
            split, tables[split], output, [prompts[i] for i in indices], [keys[i] for i in indices],
            d36.subset(layout, indices), lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        )
    agreement = proof["summary"]["D36_path_replay"]
    return {
        "study": "D38", "job": proof["job"], "protocol": job.PROTOCOL, "predictions": pin,
        "scope": "reused_P46_synthetic_development_no_independent_test_or_acoustic_claim",
        "arms": {"baseline": "D36", "pointer": "D38", "swap": "D38_slot_swap", "flip": "D38_act_flip"},
        "D36_path_replay": agreement, "strata": results, "screen": screen(results, agreement),
    }
