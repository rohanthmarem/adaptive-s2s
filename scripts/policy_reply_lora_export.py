import argparse
import re
import subprocess
import sys
from pathlib import Path

from scripts import policy_reply_audit as original
from scripts import policy_reply_scale as scale
from scripts import policy_reply_scale_export as previous
from scripts.policy_reply_mask import (
    LABELS,
    PLAN,
    PLAN_PATH,
    AuditError,
    canonical,
    fingerprint,
    parse,
    require,
    sha,
)

DIRECTORY = previous.DIRECTORY.with_name("reply_lora")
REGISTRATION = DIRECTORY / "protocol.json"
PROTOCOL_BLOB = "95df0a926b97923f85f4734ded140d9fbd2af218"
RULES = parse(REGISTRATION.read_bytes())
RELEASE = RULES["release"]
EXPORT = Path(RELEASE["input"])
ARMS = tuple(RELEASE["arms"])
FROZEN = dict(zip(RELEASE["frozen"], previous.ARMS, strict=True))
SOURCES = (
    REGISTRATION,
    Path("scripts/policy_reply_lora_export.py"),
    Path("scripts/policy_reply_lora.py"),
    Path("scripts/policy_reply_lora_metrics.py"),
    Path("tests/test_policy_reply_lora.py"),
)
DESIGN = PLAN_PATH.with_name("reply_lora_plan.json")
LOCKS = {
    "design": DESIGN,
    "runtime": PLAN_PATH.with_name("reply_lora_runtime.json"),
    "wiring_protocol": PLAN_PATH.with_name("reply_lora_wiring.json"),
    "interrupted_run": PLAN_PATH.with_name("reply_lora_interrupted.json"),
}


def sources():
    require(
        original.git("rev-parse", f"HEAD:{REGISTRATION}").decode().strip() == PROTOCOL_BLOB,
        "Unregistered protocol",
    )
    require(list(FROZEN) == ["frozen_" + key for key in previous.ARMS], "Changed baseline map")
    pins = {}
    for path, expected in RULES["bindings"].items():
        actual = original.git("rev-parse", f"HEAD:{path}").decode().strip()
        require(actual == expected, "Changed prerequisite")
        pins[path] = sha(original.committed(Path(path)))
    return pins | {str(path): sha(original.committed(path)) for path in SOURCES}


def prior_ballots(branch, export_sha):
    data, binding, prior, _, reference = scale.release(branch, export_sha)
    novel, carried = scale.partition(data, prior)
    binding, ballots = scale.joined(binding, novel, "score")
    grades = scale.combine(novel, carried, ballots)
    require(all(grades[k] == prior[k] for k in prior.keys() & grades.keys()), "Conflicting ballots")
    inventory = original.committed(previous.DIRECTORY / "inventory.json")
    require(
        parse(inventory) == {"binding": binding, **scale.failures(grades)},
        "Prior inventory changed",
    )
    binding["inventory"] = sha(inventory)
    summary = parse(original.committed(previous.DIRECTORY / "score.json"))
    require(summary["binding"] == binding, "Different prior ballot chain")
    frozen = {alias: data["replies"][arm] for alias, arm in FROZEN.items()}
    scores = {alias: summary["arms"][arm] for alias, arm in FROZEN.items()}
    old = {alias: reference["arms"][arm] for alias, arm in FROZEN.items()}
    base = {"test": data["test"], "train": data["train"], "replies": frozen}
    return base, prior | grades, scores, old, binding


def fixed_study(key):
    expected = RULES["studies"][key]
    path = Path(expected["path"])
    raw = original.committed(path)
    require(original.git("show", f"{expected['commit']}:{path}") == raw, "Study lock changed")
    return raw


def check_record(branch, record, score, locks, plan, base):
    require(
        tuple(plan["arms"] + plan["controls"]) == ARMS
        and RULES["study"] == record["study"] == "large"
        and record["design"] == record["plan"] == locks["design"]
        and record["inputs"] == locks["inputs"]
        and score["lock"] == locks["predictions"]
        and score["reference"] == locks["reference"]
        and all(score[key] == locks[key] for key in LOCKS)
        and re.fullmatch("[0-9a-f]{32}", record["job"])
        and previous.digest(record["source"])
        and set(record["arms"]) == set(plan["arms"])
        and set(score["arms"]) == set(ARMS) | {"base_paired"}
        and score["arms"]["base_paired"] == base,
        "Incompatible study or frozen baseline",
    )
    files = {key + ".npz" for key in ARMS}
    files.update(key + suffix for key in plan["arms"] for suffix in (".pt", "_dev.npy"))
    gate = score["gate"]
    legacy = record["wiring"]["legacy_exact"]
    require(
        set(record["outputs"]) == files
        and all(map(previous.digest, record["outputs"].values()))
        and branch in previous.BRANCHES
        and gate["promote"] is False
        and type(legacy) is bool
        and gate["legacy_wiring_exact"] is legacy
        and gate["exploratory"] is (branch == "late" or not legacy)
        and gate["elapsed_seconds"] == record["seconds"]
        and 0 < record["load_seconds"] < record["seconds"],
        "Output inventory or runtime qualifications changed",
    )


def upstream(branch, test_sha, prior_sha):
    require(
        branch in previous.BRANCHES and previous.digest(test_sha) and previous.digest(prior_sha),
        "Branch and release digests required",
    )
    pins = sources()
    test_raw = fixed_study("test")
    require(sha(test_raw) == test_sha, "Unexpected test digest")
    record_raw = fixed_study("predictions")
    record, score = parse(record_raw), parse(test_raw)
    base, grades, baseline, old, binding = prior_ballots(branch, prior_sha)
    locks = {key: pins[str(path)] for key, path in LOCKS.items()} | {
        "sources": pins,
        "predictions": sha(record_raw),
        "test": test_sha,
        "reference": binding["locks"]["predictions"],
        "inputs": binding["locks"]["inputs"],
        "prior_export": prior_sha,
        "prior_binding": fingerprint(binding),
        "panel": fingerprint(base["test"]),
        "frozen": fingerprint(base["replies"]),
    }
    check_record(branch, record, score, locks, parse(DESIGN.read_bytes()), old["frozen_paired"])
    reference = {"arms": {key: score["arms"][key] for key in ARMS} | old}
    return locks, record, reference, base, grades, baseline


def verify_outputs(panel, replies, reference):
    require(set(replies) == set(ARMS) | set(FROZEN), "Missing or extra arm")
    require(set(replies) == reference["arms"].keys(), "Unexpected reference arms")
    for name, output in replies.items():
        summary = reference["arms"][name]
        require(
            set(output) == set(RELEASE["arm_fields"])
            and all(isinstance(v, list) and len(v) == len(panel["clips"]) for v in output.values())
            and all(isinstance(text, str) for text in output["texts"])
            and all(type(flag) is bool for flag in output["limited"])
            and sum(output["limited"]) == summary["unique"]["at_limit"],
            "Invalid text or cap accounting",
        )
        tokens = [re.findall(r"[^\W_]+", text.casefold()) for text in output["texts"]]
        for group, field in (("primary", "pairs"), ("expressive", "expressive_pairs")):
            pairs = panel[field]
            require(
                summary[group]["pairs"] == len(pairs)
                and summary[group]["same"] == sum(tokens[i] == tokens[j] for i, j in pairs),
                "Lexical or panel mismatch",
            )
        if name in RELEASE["text_invariant"]:
            seen = {}
            rows = zip(panel["clips"], output["texts"], output["limited"], strict=True)
            for clip, text, limited in rows:
                pair = (text, limited)
                prior = seen.setdefault(clip["script_id"], pair)
                require(prior == pair, "Text varied within script")


def package(branch, locks, base, reference, replies):
    require(set(replies) == set(ARMS) and set(base["replies"]) == set(FROZEN), "Wrong export arms")
    verify_outputs(base["test"], replies | base["replies"], reference)
    return {"schema": RULES["schema"], "branch": branch, "locks": locks, "replies": replies}


def decode(record):
    from transformers import AutoTokenizer

    from scripts import v6_reply_report as report

    raw = original.committed(PLAN_PATH.with_name("reply_inputs.json"))
    require(sha(raw) == record["inputs"], "Changed reply inputs")
    stamp = parse(raw)
    require(stamp["tokenizer"] == report.qd.vocabulary_pins(), "Changed vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(report.qd.TOKENIZER, local_files_only=True)
    folder = EXPORT.parent / "decoder_scale" / "adapters" / "large" / record["job"]
    decoded = {}
    for arm in ARMS:
        name = arm + ".npz"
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
        decoded[arm] = {"texts": texts, "limited": limited}
    return decoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=previous.BRANCHES, required=True)
    parser.add_argument("--test-sha", required=True)
    parser.add_argument("--prior-sha", required=True)
    args = parser.parse_args()
    require(not EXPORT.exists(), "Already exported")
    inputs = upstream(args.branch, args.test_sha, args.prior_sha)
    locks, record, reference, base, _, _ = inputs
    payload = package(args.branch, locks, base, reference, decode(record))
    raw = (canonical(payload) + "\n").encode()
    with EXPORT.open("xb") as stream:
        stream.write(raw)
    print(canonical({"branch": args.branch, "sha256": sha(raw), "export": str(EXPORT)}))


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, IndexError):
        sys.exit("Unverified or unavailable frozen records, public projections or token arrays")
