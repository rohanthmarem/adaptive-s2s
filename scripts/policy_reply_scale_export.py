import argparse
import re
from pathlib import Path

from scripts import policy_reply_audit as original
from scripts.policy_reply_mask import (
    DIRECTORY as ORIGINAL,
    LABELS,
    PLAN,
    PLAN_PATH,
    canonical,
    fingerprint,
    parse,
    require,
    sha,
)

DIRECTORY = ORIGINAL.with_name("reply_scale")
REGISTRATION = DIRECTORY / "protocol.json"
RULES = parse(REGISTRATION.read_bytes())
RELEASE = RULES["release"]
EXPORT = Path(RELEASE["input"])
ARMS = tuple(RELEASE["arms"])
BASELINE = RELEASE["baseline"]
BRANCHES = ("late", "scale")
SCALE_PATH = PLAN_PATH.with_name("decoder_scale_plan.json")
LATE_PATH = PLAN_PATH.with_name("decoder_late_plan.json")
SCALE = parse(SCALE_PATH.read_bytes())
LATE = parse(LATE_PATH.read_bytes())
REVIEWER = Path("scripts/v6_decoder_late.py")
SOURCES = (
    REGISTRATION,
    Path("scripts/policy_reply_scale_export.py"),
    Path("scripts/policy_reply_scale.py"),
    Path("scripts/policy_reply_scale_metrics.py"),
)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def sources():
    for name, blob in RULES["bindings"].items():
        require(original.git("rev-parse", f"HEAD:{name}").decode().strip() == blob, "Pin changed")
        original.committed(Path(name))
    return {str(path): sha(original.committed(path)) for path in SOURCES}


def check_record(branch, record, score, design, predictions, reviewer):
    names = SCALE["arms"] + SCALE["controls"]
    files = {name + ".npz" for name in names}
    files.update(key + suffix for key in SCALE["arms"] for suffix in (".pt", "_dev.npy"))
    require(
        branch in BRANCHES
        and record["design"] == score["design"] == design
        and score["lock"] == predictions
        and record["plan"] == LATE["primary_plan_sha256"]
        and record["inputs"] == SCALE["base"]["reply_inputs"]
        and record["study"] == SCALE["study"]
        and re.fullmatch("[0-9a-f]{32}", record["job"])
        and set(record["outputs"]) == files
        and all(map(digest, record["outputs"].values()))
        and set(score["arms"]) == set(names) | {BASELINE},
        "Unbound scale results",
    )
    seconds, deadline = record["seconds"], SCALE["deadline_seconds"]
    if branch == "late":
        require(
            record["job"] == LATE["job"]
            and record["source"] == LATE["payload_sha256"]
            and record["hardware"] == LATE["hardware"]
            and record["reviewer"] == reviewer
            and deadline < seconds <= LATE["maximum_seconds"]
            and record["late_by_seconds"] == seconds - deadline
            and record["primary_eligible"] is False
            and all(score["gate"][k] is False for k in ("time_passed", "eligible", "promote")),
            "Not the registered exploratory overrun",
        )
    else:
        require(
            design == LATE["primary_plan_sha256"]
            and 0 < seconds <= deadline
            and "primary_eligible" not in record
            and type(score["gate"]["passed"]) is bool,
            "Not the registered on-time run",
        )


def upstream(branch, test_sha):
    require(branch in BRANCHES and digest(test_sha), "Explicit branch and released test required")
    result = original.committed(PLAN_PATH.with_name(f"decoder_{branch}_test.json"))
    require(sha(result) == test_sha, "Unreleased scale score")
    other = next(b for b in BRANCHES if b != branch)
    files = [str(PLAN_PATH.with_name(f"decoder_{other}_{k}.json")) for k in ("predictions", "test")]
    require(not original.git("ls-tree", "HEAD", "--", *files), "Conflicting branch locks")
    pins = sources()
    require(sha(original.committed(SCALE_PATH)) == LATE["primary_plan_sha256"], "Changed plan")
    for key, expected in SCALE["base"].items():
        raw = original.committed(PLAN_PATH.with_name(key + ".json"))
        require(sha(raw) == expected, "Changed original study")
    design = sha(original.committed(LATE_PATH if branch == "late" else SCALE_PATH))
    frozen = original.committed(PLAN_PATH.with_name(f"decoder_{branch}_predictions.json"))
    record, score = parse(frozen), parse(result)
    check_record(branch, record, score, design, sha(frozen), sha(original.committed(REVIEWER)))
    old_raw = original.committed(ORIGINAL / "score.json")
    old = parse(old_raw)
    previous, binding = original.release(old["binding"]["export"])
    binding, ballots = original.joined(previous, binding, "score")
    require(old["binding"] == binding, "Original ballots changed")
    locks = {
        "design": design,
        "predictions": sha(frozen),
        "test": test_sha,
        "inputs": record["inputs"],
        "original": sha(old_raw),
        "original_export": binding["export"],
        "panel": fingerprint(previous["test"]),
        "paired_08": fingerprint(previous["replies"]["paired"]),
        "sources": pins,
    }
    return locks, record, score, previous, ballots, old["arms"]["paired"]


def verify_outputs(panel, replies, score):
    require(set(replies) == set(ARMS) | {BASELINE}, "Wrong control inventory")
    for arm, output in replies.items():
        summary = score["arms"][arm]
        require(
            set(output) == {"texts", "limited"}
            and all(isinstance(v, list) and len(v) == len(panel["clips"]) for v in output.values())
            and all(isinstance(t, str) for t in output["texts"])
            and all(type(t) is bool for t in output["limited"])
            and sum(output["limited"]) == summary["unique"]["at_limit"],
            "Unexpected output or cap inventory",
        )
        tokens = [re.findall(r"[^\W_]+", t.casefold()) for t in output["texts"]]
        for group, field in (("primary", "pairs"), ("expressive", "expressive_pairs")):
            rows = panel[field]
            require(
                summary[group]["pairs"] == len(rows)
                and summary[group]["same"] == sum(tokens[i] == tokens[j] for i, j in rows),
                "Lexical control mismatch",
            )
    grouped, control = {}, replies["text"]
    for clip, text, cap in zip(panel["clips"], control["texts"], control["limited"], strict=True):
        require(grouped.setdefault(clip["script_id"], (text, cap)) == (text, cap), "Text varied")


def package(branch, locks, previous, score, replies):
    require(set(replies) == set(ARMS), "Unexpected exported condition")
    verify_outputs(previous["test"], replies | {BASELINE: previous["replies"]["paired"]}, score)
    return {"schema": RULES["schema"], "branch": branch, "locks": locks, "replies": replies}


def decode(record):
    from transformers import AutoTokenizer

    from scripts import v6_reply_report as report

    raw = original.committed(PLAN_PATH.with_name("reply_inputs.json"))
    require(sha(raw) == record["inputs"], "Changed decoding manifest")
    stamp = parse(raw)
    require(stamp["tokenizer"] == report.qd.vocabulary_pins(), "Changed decoding vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(report.qd.TOKENIZER, local_files_only=True)
    folder = EXPORT.parent / "decoder_scale" / "runs" / record["job"]
    replies = {}
    for key in ARMS:
        name = key + ".npz"
        arrays = report.audio.load(folder / name, record["outputs"][name])
        report.validate(
            arrays,
            PLAN["cohort"]["test"]["clips"],
            len(LABELS),
            report.PAD,
            stamp["stops"],
            PLAN["decoding"]["max_new_tokens"],
        )
        texts, limited = report.translations(arrays, tokenizer.decode, stamp["stops"])
        replies[key] = {"texts": texts, "limited": limited}
    return replies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=BRANCHES, required=True)
    parser.add_argument("--release-test-sha256", required=True)
    args = parser.parse_args()
    locks, record, score, previous, _, _ = upstream(args.branch, args.release_test_sha256)
    payload = package(args.branch, locks, previous, score, decode(record))
    raw = (canonical(payload) + "\n").encode()
    with EXPORT.open("xb") as stream:
        stream.write(raw)
    print(canonical({"export": str(EXPORT), "sha256": sha(raw), "branch": args.branch}))


if __name__ == "__main__":
    main()
