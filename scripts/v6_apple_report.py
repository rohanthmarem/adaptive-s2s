import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean, median

DESIGN = Path("experiments/encoder_v6/apple_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
BLOCKS = PLAN["protocol"]["order"]
FOLDER = Path("out/encoder_v6/apple_inference")
REPORT = DESIGN.with_name("apple_dev.json")


def block_path(index):
    return FOLDER / f"block-{index}.json"


def check(blocks):
    if len(blocks) != len(BLOCKS):
        raise ValueError("Incomplete replay")
    reference = blocks[0]
    order = [(v["key"], v["arm"]) for v in reference["rows"]]
    keys = list(dict.fromkeys(key for key, _ in order))
    if len(keys) != PLAN["cohort"]["recordings"] or order != list(
        product(keys, PLAN["cohort"]["controls"])
    ):
        raise ValueError("Incomplete turn or acoustic control")
    for i, (backend, block) in enumerate(zip(BLOCKS, blocks, strict=True)):
        reverse = PLAN["protocol"]["reverse"][i]
        if (
            block["backend"] != backend
            or block["index"] != i
            or block["stamp"] != reference["stamp"]
            or not block["stamp"]
            or [(v["key"], v["arm"]) for v in block["rows"]] != (order[::-1] if reverse else order)
        ):
            raise ValueError("Version, prompt order or backend mismatch")
        for row in block["rows"]:
            if (
                not row["tokens"]
                or not all(type(t) is int and t >= 0 for t in row["tokens"])
                or not all(
                    math.isfinite(row[k]) and row[k] > 0 for k in ("first_s", "full_s", "cpu_s")
                )
                or (backend == "torch" and row["reference"] is not True)
            ):
                raise ValueError("Invalid timing, tokens, or reference replay")
    return list(
        zip(
            *(
                block["rows"][::-1] if PLAN["protocol"]["reverse"][i] else block["rows"]
                for i, block in enumerate(blocks)
            ),
            strict=True,
        )
    )


def performance(rows):
    result = {"count": len(rows)}
    if not rows:
        return result
    for metric in ("full_s", "first_s", "cpu_s"):
        cpu = [fmean((a[metric], d[metric])) for a, b, c, d in rows]
        metal = [fmean((b[metric], c[metric])) for a, b, c, d in rows]
        result[metric] = {
            "torch": median(cpu),
            "mlx": median(metal),
            "ratio": median(ml / pt for ml, pt in zip(metal, cpu, strict=True)),
            "faster": sum(ml < pt for ml, pt in zip(metal, cpu, strict=True)),
            "mean_ratio": sum(metal) / sum(cpu),
        }
    return result


def same(group, key):
    return all(v[key] == group[0][key] for v in group[1:])


def shared(group):
    count = 0
    for ids in zip(*(v["tokens"] for v in group)):
        if len(set(ids)) != 1:
            break
        count += 1
    return count / len(group[0]["tokens"])


def agreement(rows):
    return {
        "pairs": len(rows),
        "same_tokens": sum(same(group, "tokens") for group in rows),
        "same_first": sum(same(group, "one") for group in rows),
        "same_stop": sum(same(group, "limited") for group in rows),
        "same_text": sum(same(group, "text_sha") for group in rows),
        "new_unfinished": sum(
            (b["limited"] or c["limited"]) and not (a["limited"] or d["limited"])
            for a, b, c, d in rows
        ),
        "prefix_fraction": fmean(map(shared, rows)),
    }


def summarize(blocks):
    rows = check(blocks)
    result = agreement(rows)
    stable = all(
        a["tokens"] == d["tokens"]
        and b["tokens"] == c["tokens"]
        and all(o["one"] == o["tokens"][0] for o in (a, b, c, d))
        for a, b, c, d in rows
    )
    matches = [g for g in rows if same(g, "tokens")]
    result.update(
        stable=stable,
        all=performance(rows),
        matching=performance(matches),
        by_arm={
            arm: agreement([g for g in rows if g[0]["arm"] == arm])
            for arm in PLAN["cohort"]["controls"]
        },
        loads=[block["load_s"] for block in blocks],
        num_tokens=[sum(len(row["tokens"]) for row in block["rows"]) for block in blocks],
    )
    gate = PLAN["report"]["gate"]
    result["passed"] = (
        result["same_tokens"] >= gate["min_identical_ids"] * len(rows)
        and result["new_unfinished"] <= gate["max_new_unfinished"]
        and stable
        and result["all"]["full_s"]["ratio"] < gate["paired_full_ratio_below"]
    )
    return result


def run():
    from scripts import v6_prosem as ps

    paths = [block_path(i) for i in range(len(BLOCKS))]
    blocks = [json.loads(path.read_bytes()) for path in paths]
    stamp = blocks[0]["stamp"]
    if stamp["plan"] != ps.committed(DESIGN) or any(
        ps.committed(Path(k)) != v for k, v in stamp["code"].items()
    ):
        raise ValueError("Stale replay")
    result = summarize(blocks)
    ps.write_json(
        REPORT,
        {
            "stamp": stamp,
            "blocks": [ps.digest(path) for path in paths],
            "result": result,
        },
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    run()
