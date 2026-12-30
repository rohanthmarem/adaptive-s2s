from collections import Counter
from itertools import combinations

import numpy as np

from scripts import reasoning_softprefix_lock as lock

require = lock.require
STOPS = (248046, 248044)
CONTROLS = ("continued384", "g8", "timing", "shuffled")


def check_sequence(tokens, sizes, shape, limit):
    require(tokens.dtype == sizes.dtype == np.int64 and tokens.shape == (*shape, limit)
            and sizes.shape == shape and (tokens >= 0).all() and (tokens < 248320).all()
            and (sizes >= 1).all() and (sizes <= limit).all(), "Unexpected decoding shape")
    for row, n in zip(tokens.reshape(-1, limit), sizes.flatten(), strict=True):
        require(not np.isin(row[:n - 1], STOPS).any() and (row[n:] == STOPS[-1]).all()
                and (n == limit or row[n - 1] in STOPS), "Incorrect first stop or tail padding")


def unpack(folder, predictions, arm, phase):
    name = f"{arm}_{phase}.npz"
    path = folder / name
    require(lock.digest(path) == predictions["outputs"][name], "Changed predictions")
    fields = {"scores", "lengths", "tokens"}
    n = 142 if arm == "fixed_swap" else 110
    if arm not in ("fixed_swap", "no_content"):
        fields.update(("rule_tokens", "rule_lengths"))
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(fields) and set(f.files) == fields, "Missing independent outputs")
        out = {k: f[k] for k in fields}
    scores = out["scores"]
    require(scores.dtype == np.float32 and scores.shape == (n, 5) and np.isfinite(scores).all()
            and not (scores > 0).any(), "Invalid full-inventory mean log probabilities")
    check_sequence(out["tokens"], out["lengths"], (n,), 40)
    if "rule_tokens" in out:
        check_sequence(out["rule_tokens"], out["rule_lengths"], (n, 2), 8)
    return out


def decisions(matrix):
    result = []
    for i, j in combinations(range(matrix.shape[1]), 2):
        diff = matrix[:, i].astype(np.float64) - matrix[:, j]
        result.append((diff > 1e-6).astype(np.int8) - (diff < -1e-6))
    return np.stack(result, axis=1)


def compare_outputs(original, replay):
    require(set(original) == set(replay) and all(
        np.array_equal(original[key], replay[key]) for key in original if key != "scores"
    ), "Length, stop or greedy token changed in independent replay")
    a, b = original["scores"], replay["scores"]
    error = float(np.max(np.abs(a.astype(np.float64) - b)))
    require(error <= 1e-5 and np.array_equal(decisions(a), decisions(b)),
            "Score error or ternary option preference changed")
    return error


def verify(folder, predictions):
    cfg = lock.plan()
    files = lock.read("inputs")["files"]
    archive = lock.ROOT / "packs" / "test_language.npz"
    require(lock.digest(archive) == files[archive.name]["sha"], "Test prompts changed")
    with np.load(archive, allow_pickle=False) as f:
        _, ix, inv = np.unique(f["text"], axis=0, return_index=True, return_inverse=True)
    require(len(ix) == 3, "Unexpected text condition")
    report = {}
    for arm in cfg["evaluation"]["predictions"]:
        first, second = (unpack(folder, predictions, arm, name) for name in ("prediction", "replay"))
        error = compare_outputs(first, second)
        require(error == predictions["replay"][arm]["score_max_abs"], "Worker and owner audits disagree")
        if arm == "text":
            require(all(np.array_equal(x, x[ix][inv.reshape(-1)]) for x in first.values()),
                    "Text output varied with delivery")
        report[arm] = {"score_max_abs": error, "decisions": len(first["scores"]) * 10,
                       "generations": len(first["tokens"]) + first.get("rule_lengths", np.empty(0)).size,
                       "generated_tokens": int(first["lengths"].sum() + first.get("rule_lengths", np.empty(0)).sum())}
    return report


def exact_actor_test(left, right, metric="free"):
    actors = Counter()
    wins = losses = 0
    for a, b in zip(left, right, strict=True):
        require(all(a[k] == b[k] for k in ("actor", "key", "script")), "Paired comparison misaligned")
        delta = int(a[metric]) - int(b[metric])
        actors[a["actor"]] += delta
        wins += delta > 0
        losses += delta < 0
    require(actors and len(left) > 0, "Empty comparison")
    totals = Counter({0: 1})
    for value in actors.values():
        current = Counter()
        for score, count in totals.items():
            current[score + value] += count
            current[score - value] += count
        totals = current
    observed = wins - losses
    tail = sum(count for score, count in totals.items() if score >= observed)
    draws = 2**len(actors)
    require(sum(totals.values()) == draws, "Incomplete sign enumeration")
    return {"pairs": len(left), "actors": len(actors), "wins": wins, "losses": losses,
            "delta": observed / len(left), "tail": tail, "draws": draws, "p_greater": tail / draws}


def contrast(left, right):
    scenes = sorted({row["script"] for row in left})
    result = {m: exact_actor_test(left, right, m) for m in ("free", "both")}
    result["omit"] = {
        k: exact_actor_test([r for r in left if r["script"] != k], [r for r in right if r["script"] != k])
        for k in scenes if len(scenes) > 1
    }
    return result


def gates(contrasts, commands, changed, thresholds):
    matched = [contrasts[arm] for arm in CONTROLS]
    command = commands["g960"]["both_rate"]
    controls = {
        "free_gain": all(x["free"]["delta"] >= thresholds["minimum_free_gain_over_each_matched_fit"]
                         for x in matched),
        "actor_test": all(x["free"]["p_greater"] <= thresholds["maximum_exact_p_each"] for x in matched),
        "ranked": all(x["both"]["delta"] >= 0 for x in matched),
        "leave_one_out": all(len(x["omit"]) == 3 and all(v["delta"] >= 0 for v in x["omit"].values())
                             for x in matched),
        "ablation": all(contrasts[k]["free"]["delta"] > 0 for k in ("text", "fixed_swap", "no_content")),
        "change_at_fixed_clocks": changed > 0,
        "command_minimum": command >= thresholds["command_both_words_success_rate_minimum"],
        "command_vs_text": command + thresholds["command_both_words_max_drop_vs_text"] >= commands["text"]["both_rate"],
    }
    return {"all_pass": all(controls.values()), "conditions": controls, "promotion": False}


def decode(vocab, tokens, lengths):
    text, terminated = [], []
    for row, n in zip(tokens, lengths, strict=True):
        stopped = int(row[n - 1]) in STOPS
        ids = row[:int(n) - int(stopped)].tolist()
        text.append(vocab.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        terminated.append(stopped)
    return text, terminated


def rule_scores(vocab, output, words):
    correct = []
    for j, word in enumerate(words):
        text, stopped = decode(vocab, output["rule_tokens"][:, j], output["rule_lengths"][:, j])
        correct.append([stop and value.strip().casefold() == word
                        for value, stop in zip(text, stopped, strict=True)])
    both = np.all(correct, axis=0)
    return {"clips": len(both), "both": int(both.sum()), "both_rate": float(both.mean()),
            "per_rule": [sum(row) for row in correct]}


def grade(folder, predictions):
    require(lock.read("verified")["owner_verified"] == lock.committed(lock.record("predictions"))
            and lock.read("predictions") == predictions, "Commit an independent verification first")
    from scripts import reasoning_softprefix_data as data
    from scripts import v6_reply_metrics as metric

    cfg = lock.plan()["evaluation"]
    inputs = lock.read("inputs")["files"]
    panel = data.inventory()["test"]
    vocab = data.load_tokens()
    observed = data.load_input("test_features.npz", inputs)
    clock = observed["g960"][..., -4:]
    counts = observed["valid"].sum(1)
    ticks = np.rint(clock[..., 1].sum(1) / 0.08).astype(int)
    level = (clock[..., 2] * clock[..., 1]).sum(1) / clock[..., 1].sum(1)
    language = data.load_input("test_language.npz", inputs)
    swapped = data.load_input("fixed_swap.npz", inputs)
    data.validate_swap(panel, observed, language, swapped)
    outputs = {arm: unpack(folder, predictions, arm, "prediction") for arm in cfg["predictions"]}
    reference = outputs["text"]["scores"]
    results, events, commands, normalized = {}, {}, {}, {}
    for arm, output in outputs.items():
        if arm == "fixed_swap":
            continue
        texts, stopped = decode(vocab, output["tokens"], output["lengths"])
        normalized[arm] = [tuple(metric.words(t)) for t in texts]
        detail = metric.grade(panel, texts, output["scores"], reference, counts, level)
        events[arm] = detail
        table = metric.aggregate(detail)
        table["unique"]["limit_without_stop"] = len(texts) - sum(stopped)
        table["timing"]["equal_ticks"] = metric.summary([
            event for event in detail["primary"] if ticks[event["key"][0]] == ticks[event["key"][1]]
        ])
        results[arm] = table
        if "rule_tokens" in output:
            commands[arm] = rule_scores(vocab, output, cfg["commands"])
    primary = events["g960"]["primary"]
    ordered = data.swapped_order(panel["pairs"])
    lookup = {pair: idx for idx, pair in enumerate(ordered)}
    receiver = np.asarray([i for i, _ in ordered])
    fixed_panel = {"clips": [panel["clips"][i] for i in receiver], "choices": panel["choices"],
                   "pairs": [(lookup[i, j], lookup[j, i]) for i, j in panel["pairs"]],
                   "expressive_pairs": []}
    fixed = outputs["fixed_swap"]
    texts, stopped = decode(vocab, fixed["tokens"], fixed["lengths"])
    swapped_events = metric.grade(fixed_panel, texts, fixed["scores"], reference[receiver],
                                  counts[receiver], level[receiver])
    for row, key in zip(swapped_events["primary"], panel["pairs"], strict=True):
        row["key"] = key
    events["fixed_swap"] = swapped_events
    changed = sum(tuple(metric.words(t)) != normalized["g960"][i]
                  for t, i in zip(texts, receiver, strict=True))
    results["fixed_swap"] = {"primary": metric.summary(swapped_events["primary"]),
                             "directed_rows": len(ordered), "normalized_changes": changed,
                             "limit_without_stop": len(texts) - sum(stopped)}
    comparisons = {arm: contrast(primary, table["primary"])
                   for arm, table in events.items() if arm != "g960"}
    expressive = {arm: contrast(events["g960"]["expressive"], events[arm]["expressive"])
                  for arm in (*CONTROLS, "text", "no_content")}
    require(len(primary) == 71 and len(events["g960"]["expressive"]) == 44
            and all(item["free"]["draws"] == 2**18 for item in comparisons.values()),
            "Incorrect actor or pair census")
    return {
        "results": results, "contrasts": comparisons, "expressive": expressive,
        "whole_exchange": {"both": sum(int(row["opposite"]) for row in primary),
                           "free": sum(int(row["free_opposite"]) for row in primary)},
        "no_content_normalized_changes": sum(a != b for a, b in zip(
            normalized["g960"], normalized["no_content"], strict=True
        )),
        "synthetic_rule_control": commands,
        "gate": gates(comparisons, commands, changed, cfg["gate_all"]),
        "scope": lock.plan()["scope"],
    }
