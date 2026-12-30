import json

import numpy as np

from scripts import v6_fact_pointer as worker
from scripts import v6_fact_pointer_inputs as inputs
from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_judge as judge
from scripts import v6_free_reply_score as p46
from scripts import v6_reversal_inputs as chat


def subset(layout, indices):
    remap = np.full(p46.ROWS, -1, np.int64)
    if len(indices) != 64 or indices != sorted(set(indices)) or not 0 <= min(indices) <= max(indices) < len(remap):
        raise ValueError("Unexpected P46 panel positions")
    remap[indices] = np.arange(len(indices))
    blocks = (remap[layout["all"]] >= 0).all(1)
    if int(blocks.sum()) != 4:
        raise ValueError("Expected four complete number blocks")
    groups = {name: remap[index[blocks]] for name, index in layout.items()}
    if any(g.shape != (4, p46.WIDTHS[name]) or g.min() < 0 for name, g in groups.items()):
        raise ValueError("Missing natural controls")
    return groups


def observations(paths, decode, keys):
    raw = [judge.observe(row, decode, key) for row, key in zip(paths, keys, strict=True)]
    values = {k: np.asarray([r[k] for r in raw]) for k in raw[0]}
    values.update({
        "overclarify": np.array([k.number is not None for k in keys]) & values["clarify"],
        "wrong_topic": np.array([
            r["topic"] is not None and r["topic"] != k.topic for k, r in zip(keys, raw, strict=True)
        ]),
        "other_number": np.array([
            r["number"] is not None and r["number"] not in k.numbers for k, r in zip(keys, raw, strict=True)
        ]),
        "capped": np.array([r["stop"] is None for r in raw]),
    })
    return values


def counts(flags, index):
    return {"rows": int(index.size), **{name: int(value[index].sum()) for name, value in flags.items()}}


def arm(rows, groups):
    flags = {k: rows[k] for k in (*p46.OUTCOMES, *p46.FLAGS, "direct", "permission", "clarify", "capped")}
    errors = p46._errors(rows)
    return {
        name: counts(flags, ix) | {
            "blocks_all_strict": int(rows["strict"][ix].all(1).sum()),
            "exclusive_failures": {k: int(v[ix].sum()) for k, v in errors.items()},
        }
        for name, ix in groups.items()
    }


def paired(base, new, groups):
    delta = new["strict"].astype(int) - base["strict"].astype(int)
    result = {}
    for name, ix in groups.items():
        change = delta[ix].sum(1)
        result[name] = {
            "rows": int(ix.size), "gains": int((delta[ix] > 0).sum()), "losses": int((delta[ix] < 0).sum()),
            "both_strict": int((base["strict"] & new["strict"])[ix].sum()),
            "both_fail": int((~base["strict"] & ~new["strict"])[ix].sum()),
            "net": int(change.sum()), "block_deltas": change.tolist(),
        }
    return result


def paired_actions(groups, rows, reader):
    x = groups["cross_saved"].reshape(4, 2, 2, 2)
    index = {
        "rule": x.swapaxes(2, 3).reshape(-1, 2), "cue": x.reshape(-1, 2),
        "override": groups["override"], "no_cue": groups["no_cue"],
    }
    return {
        label: {
            "pairs": len(ix), "both_reader_correct": int(reader[ix].all(1).sum()),
            **{"both_" + k: int(rows[k][ix].all(1).sum()) for k in ("action", "fact", "strict")},
        }
        for label, ix in index.items()
    }


def controls(records, output, keys, state, ask, groups):
    original, swap, flip = (records[k] for k in ("pointer", "swap", "flip"))
    pos = np.arange(len(keys))
    eligible = pos[state != 2]
    absent = pos[state == 2]
    numbers = np.array([(*key.numbers, "") for key in keys])
    topic = np.array([key.topic for key in keys])
    expect = np.where(ask, "permission", "direct")
    number = numbers[pos, state]
    other = numbers[pos, np.where(state == 2, 2, 1 - state)]

    def bound(rows, candidate):
        return (
            (rows["number"] == candidate) & (rows["topic"] == topic)
            & (rows["direct"] | rows["permission"]) & ~rows["capped"]
        )

    selected = bound(original, number)
    swapped = selected & bound(swap, other)
    held = selected & bound(flip, number)
    followed = original["act"] == expect
    acted = followed & (swap["act"] == expect)
    changed = followed & (flip["act"] == np.where(ask, "direct", "permission"))
    disagreement = (output["paths"][1] != output["paths"][3]).any(1)
    no_fact = {
        "both_clarify": original["clarify"] & flip["clarify"], "changed_path": disagreement,
        "either_hallucination_on_true_neither": original["hallucination"] | flip["hallucination"],
        "both_strict": original["strict"] & flip["strict"],
    }
    return {
        "swap_predicted_number": counts({
            "original_bound": selected, "both_bound_to_respective_numbers": swapped,
            "both_follow_same_action": acted, "both_bound_and_acted": swapped & acted,
            "unchanged_path": (output["paths"][1] == output["paths"][2]).all(1),
        }, eligible),
        "flip_act_predicted_number": counts({
            "both_keep_predicted_fact": held, "both_follow_respective_actions": changed,
            "both_bound_and_acted": held & changed, "unchanged_path": ~disagreement,
        }, eligible),
        "flip_act_predicted_none": counts(no_fact, absent),
        "flip_act_true_neither": counts(no_fact, groups["neither"]),
    }


def assess(output, keys, groups, decode):
    rows = {
        name: observations(paths, decode, keys)
        for name, paths in zip(worker.ARMS, output["paths"], strict=True)
    }
    truth = np.array([data.STATES.index(key.state) for key in keys])
    wanted = np.array([bool(key.permission) for key in keys])
    state, ask = worker.routes(output, "dev")
    reader = ask == wanted
    joint = reader & (state == truth)
    records = {name: arm(r, groups) for name, r in rows.items()}
    comparison = paired(rows["baseline"], rows["pointer"], groups)
    proposed = rows["pointer"]
    flags = {
        "state_correct": state == truth, "reader_correct": reader,
        "reader_tie": output["dev_action"].mean(0, dtype=np.float32) == 0,
        "both_correct": joint, "strict_given_both_correct": joint & proposed["strict"],
        "wrong_act_given_both_correct": joint & ~proposed["action"],
        "slot_only_miss_given_both_correct": joint & proposed["action"] & ~proposed["fact"],
        "failed_stop_given_both_correct": joint & proposed["correct"] & proposed["capped"],
        "strict_despite_upstream_miss": ~joint & proposed["strict"],
        "proposed_act_followed": proposed["act"] == np.where(ask, "permission", "direct"),
        "baseline_act_followed": rows["baseline"]["act"] == np.where(ask, "permission", "direct"),
    }
    return {
        "primary": {
            "saved_rows": int(groups["saved"].size), "net_strict_saved": comparison["saved"]["net"],
            **{label: {
                "strict_saved": records[label]["saved"]["strict"],
                "blocks_all_12_cross": records[label]["cross"]["blocks_all_strict"],
            } for label in ("baseline", "pointer")},
        },
        "arms": records, "pointer_minus_baseline": comparison,
        "selector": worker.uncertainty(output["dev_scores"], truth),
        "saved_pipeline": {k: counts(flags, groups[k]) for k in ("saved", "cross_saved", "no_cue", "override")},
        "matched_action_pairs": {
            k: paired_actions(groups, rows[k], reader) for k in ("baseline", "pointer")
        },
        "interventions": controls(rows, output, keys, state, ask, groups),
    }


def grade():
    from scripts import run_v6_fact_pointer as runner
    from scripts.run_v6_prefix_reuse import encode
    from scripts.v6_prosem import committed

    frozen = committed(runner.PRED)
    raw = runner.PRED.read_bytes()
    proof, output = runner.replay(json.loads(raw)["job"])
    if raw != encode(proof) or runner.sha(runner.PRED) != frozen:
        raise ValueError("Changed prediction seal")
    blind = data.blind()
    indices = inputs.selection(blind)
    keys = data.dev_key()
    groups = subset(p46._layout(blind, keys), indices)
    selected = [keys[i] for i in indices]
    tokenizer = chat.tokenizer()
    return {
        "study": "D36", "protocol": runner.PROTOCOL, "predictions": frozen, "job": proof["job"],
        "scope": "exposed_synthetic_development", "blocks": 4, "promotion": False,
        "assessment": assess(output, selected, groups, lambda ids: tokenizer.decode(ids, skip_special_tokens=False)),
    }
