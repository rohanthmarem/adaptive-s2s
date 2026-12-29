import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from inkling_duplex import tone_stop as stop
from scripts import v6_tone_prompt as prompts

HERE = Path("scripts/v6_tone_stop_replay.py")
REPORT = prompts.PLAN.with_name("tone_stop_replay.json")
SHAPE = (12, 5, 192)
GROUPS = {"all": slice(None), "context": slice(4), "zero": slice(4, 5)}
ENDINGS = (".", "!", "?", "。", "！", "？", "…")


def nonblank(ids, decode):
    prompts._array(ids, SHAPE)
    lengths, stopped = prompts._layout(ids)
    present = np.zeros_like(ids, dtype=bool)
    for i, j in np.ndindex(lengths.shape):
        count = int(lengths[i, j] + stopped[i, j])
        path = ids[i, j, :count].tolist()
        for pos in range(1, count):
            present[i, j, pos] = bool(decode(path[:pos]).strip())
    return present


def safety(original, changed):
    prompts._array(original, SHAPE)
    prompts._array(changed, SHAPE)
    before, stopped = prompts._layout(original)
    after, ended = prompts._layout(changed)
    replaced = (changed != original).any(-1)
    kept = np.arange(stop.CAP) < after[..., None]
    if (
        not np.array_equal(original[kept], changed[kept])
        or (replaced & (~ended | (after >= before) | (after < stop.MIN_CONTENT))).any()
        or (stopped & ~ended).any()
    ):
        raise ValueError("A stop intervention may only shorten a lexical prefix")
    return replaced


def summarize(ids, output, decode):
    changed = output["generated"]
    replaced = safety(ids, changed)
    after, ended = prompts._layout(changed)
    _, natural = prompts._layout(ids)
    if (
        not np.array_equal(output["assisted"], replaced)
        or not np.array_equal(output["content_length"], after)
        or not np.array_equal(output["native"], ended & ~replaced)
        or not np.array_equal(output["capped"], ~ended)
        or (replaced & ~output["opportunity"]).any()
    ):
        raise ValueError("Inconsistent counterfactual stop")
    terminal = np.zeros_like(replaced)
    for i, j in zip(*np.nonzero(replaced), strict=True):
        text = decode(ids[i, j, : after[i, j]].tolist()).strip()
        if not text:
            raise ValueError("Invisible content at stop")
        terminal[i, j] = text.rstrip("\"'”’)]}").rstrip().endswith(ENDINGS)
    record = {"sha256": prompts._sha(changed)}
    for key, cols in GROUPS.items():
        sample = changed[:, cols]
        _, metrics = prompts._metrics(sample)
        hit = replaced[:, cols]
        where = after[:, cols][hit]
        record[key] = metrics | {
            "intercepts": int(hit.sum()),
            "eligible_paths": int(output["opportunity"][:, cols].sum()),
            "cap_to_stop": int((hit & ~natural[:, cols]).sum()),
            "earlier_than_natural": int((hit & natural[:, cols]).sum()),
            "new_stops_at_cap": int((where == stop.CAP - 1).sum()),
            "new_terminal_punctuation": int(terminal[:, cols].sum()),
            "saved_steps": int(np.count_nonzero(ids[:, cols] >= 0) - metrics["issued"]),
            "shortest_intercept": int(where.min()) if len(where) else None,
        }
    return record


def evaluate(trace, heads, decode):
    if (
        set(heads) != set(stop.ARMS)
        or any(heads[k]["arm"] != k for k in stop.ARMS)
        or prompts.STOPS != stop.STOPS
    ):
        raise ValueError("Incomplete or mismatched controls")
    source = trace["generated"]
    visible = nonblank(source, decode)
    native = {"arm": "constant", "weight": [], "bias": 0.0, "offset": None}
    original = stop.replay(trace, native, visible)
    if not np.array_equal(original["generated"], source):
        raise ValueError("Baseline changed")
    result = {
        "original": summarize(source, original, decode),
        "arms": {},
        "scope": "training_trace_only",
        "promote": False,
        "punctuation": "surface_only_not_completeness",
        "visible_sha256": hashlib.sha256(visible.tobytes()).hexdigest(),
    }
    for name in stop.ARMS:
        output = stop.replay(trace, heads[name], visible)
        result["arms"][name] = summarize(source, output, decode)
    return result


def frozen_trace():
    from scripts import run_v6_tone_trace as job
    from scripts import v6_prosem as ps
    from scripts import v6_tone_stop_fit as fit

    heads, record = fit.frozen()
    plan = prompts._registration()
    pins = {
        str(p): ps.committed(p)
        for p in (
            HERE,
            fit.RESULT,
            fit.CORE,
            fit.PLAN,
            job.REPORT,
            job.PLAN,
            prompts.PLAN,
            Path("scripts/v6_tone_prompt.py"),
        )
    }
    receipt = json.loads(job.REPORT.read_bytes())
    original = job.outputs(receipt["job"])
    source = json.loads(fit.PLAN.read_bytes())
    if (
        original != receipt
        or original["audit"]["passed"] is not True
        or any(
            source["training"][k] != plan["population"][k]
            for k in ("model_sha256", "context_sha256", "train_sha256")
        )
        or tuple(source["replay"]["stops"]) != stop.STOPS
        or tuple(job.DESIGN["decode"]["order"]) != prompts.ROWS
        or source["replay"]["minimum_content"] != stop.MIN_CONTENT
        or source["replay"]["maximum_boost"] != stop.MAX_BOOST
        or source["replay"]["cap"] != stop.CAP
    ):
        raise ValueError("Mismatched training trace or protocol")
    path = prompts.TOKENIZER / "tokenizer.json"
    if path.is_symlink() or ps.digest(path) != plan["tokenizer"][path.name]:
        raise ValueError("Changed vocabulary")
    with np.load(job.folder(original["job"]) / "trace.npz", allow_pickle=False) as z:
        trace = {
            k: z[k]
            for k in ("hidden", "generated", "stop_id", "nonstop_id", "stop_logit", "nonstop_logit")
        }
    prompts._array(trace["hidden"], (*SHAPE, 1024), np.float16)
    return (
        trace,
        heads,
        path,
        {
            "pins": pins,
            "fit_job": record["job"],
            "head_sha256": record["heads"],
            "input_sha256": original["outputs"]["trace.npz"],
            "fit_screen": record["audit"]["passed"],
            "tokenizer_sha256": ps.digest(path),
        },
    )


def compute():
    from tokenizers import Tokenizer, __version__

    trace, heads, path, signature = frozen_trace()
    tokenizer = Tokenizer.from_file(str(path))
    result = evaluate(trace, heads, lambda ids: tokenizer.decode(ids, skip_special_tokens=False))
    original = result["original"]["all"]
    if any(original[k] != v for k, v in prompts.TRACE_COUNTS.items()):
        raise ValueError("Baseline trajectory count changed")
    return signature | {"tokenizers": __version__, "results": result}


def main():
    from scripts import v6_prosem as ps

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = compute()
    if args.verify:
        ps.committed(REPORT)
        if report != json.loads(REPORT.read_bytes()):
            raise ValueError("Replay drift")
    else:
        ps.write_json(REPORT, report)
    print({k: arm["all"]["capped"] for k, arm in report["results"]["arms"].items()})


if __name__ == "__main__":
    main()
