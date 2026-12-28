import argparse
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

from scripts import policy_reply_audit as original
from scripts import policy_reply_lora as large
from scripts import policy_reply_lora_export as ancestor
from scripts import policy_reply_scale as scale
from scripts import policy_reply_small as audit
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
    unmask,
)

RULES = audit.RULES
ANALYSIS = RULES["analysis"]
BASE = "base_paired"
ARMS = tuple(ANALYSIS["arms"][:-1])
STUDY = RULES["study"]


def pinned_inputs():
    for path, expected in RULES["bindings"].items():
        blob = original.git("rev-parse", f"HEAD:{path}").decode().strip()
        require(blob == expected, "Changed predecessor")
        original.committed(Path(path))
    result = {}
    for name, commit in RULES["studies"].items():
        path = PLAN_PATH.with_name(f"reply_lora_{STUDY}_{name}.json")
        raw = original.committed(path)
        require(original.git("show", f"{commit}:{path}") == raw, "Study archive drift")
        result[name] = raw
    return result


def prior_ballots(prior_sha):
    raw = ancestor.EXPORT.read_bytes()
    require(sha(raw) == prior_sha, "Wrong predecessor projection")
    data, binding, earlier, _, _ = large.release(parse(raw)["branch"], prior_sha)
    novel, carried = scale.partition(data, earlier)
    binding, ballots = large.joined(binding, novel, "score")
    grades, agreement = large.combine(novel, carried, ballots)
    inventory = original.committed(ancestor.DIRECTORY / "inventory.json")
    require(
        parse(inventory) == {
            "binding": binding,
            "agreement": agreement,
            "distinct_prior": len(carried),
            "distinct_new": len(novel),
            **scale.failures(grades),
        },
        "Predecessor grades or inventory changed",
    )
    binding["inventory"] = sha(inventory)
    summary = parse(original.committed(ancestor.DIRECTORY / "score.json"))
    require(summary["binding"] == binding, "Unbound previous grades")
    first = parse(original.committed(original.DIRECTORY / "score.json"))
    initial, locked = original.release(first["binding"]["export"])
    locked, codes = original.joined(initial, locked, "score")
    oldest = unmask(initial, codes)
    require(
        locked == first["binding"]
        and initial["test"] == data["test"] and initial["train"] == data["train"]
        and all(earlier.get(k) == v for k, v in oldest.items())
        and all(earlier[k] == grades[k] for k in earlier.keys() & grades.keys()),
        "Conflicting ratings or panel order",
    )
    previous = earlier | grades
    origins = {
        k: "original" if k in oldest else "scale" if k in earlier else "large"
        for k in previous
    }
    base = {
        "test": initial["test"],
        "train": initial["train"],
        "replies": {BASE: initial["replies"]["paired"]},
    }
    evidence = {
        "prior_binding": fingerprint(binding),
        "original_binding": fingerprint(locked),
        "reference": locked["locks"]["mechanism"],
        "inputs": binding["locks"]["inputs"],
        "panel": fingerprint(initial["test"]),
        "baseline": fingerprint(base["replies"][BASE]),
    }
    return base, previous, origins, first["arms"]["paired"], evidence


def check_record(record, reference, locks, plan, expected_base):
    require(
        STUDY == record["study"] == "small"
        and plan["studies"][STUDY]["base"] == "reply_mechanism_predictions.json"
        and tuple(plan["arms"] + plan["controls"]) == ARMS == ancestor.ARMS
        and ANALYSIS["arms"][-1] == BASE
        and record["design"] == record["plan"] == locks["design"]
        and record["inputs"] == locks["inputs"]
        and re.fullmatch("[0-9a-f]{32}", record["job"])
        and audit.digest(record["source"])
        and set(record["arms"]) == set(plan["arms"])
        and reference["lock"] == locks["predictions"]
        and reference["reference"] == locks["reference"]
        and all(reference[key] == locks[key] for key in ancestor.LOCKS)
        and set(reference["arms"]) == set(ANALYSIS["arms"])
        and reference["arms"][BASE] == expected_base,
        "Wrong small study, provenance or baseline",
    )
    files = {k + ".npz" for k in ARMS}
    files.update(k + suffix for k in plan["arms"] for suffix in (".pt", "_dev.npy"))
    gate, legacy = reference["gate"], record["wiring"]["legacy_exact"]
    timeout = plan["studies"][STUDY]["timeout"]
    require(
        set(record["outputs"]) == files
        and all(map(audit.digest, record["outputs"].values()))
        and type(legacy) is bool and gate["legacy_wiring_exact"] is legacy
        and gate["promote"] is False and gate["exploratory"] is (not legacy)
        and gate["elapsed_seconds"] == record["seconds"]
        and 0 < record["load_seconds"] < record["seconds"]
        and gate["within_original_time"] is (record["seconds"] <= timeout),
        "Wrong output inventory or runtime",
    )


def upstream(test_sha, prior_sha):
    require(audit.digest(test_sha) and audit.digest(prior_sha), "Unreleased input")
    raw = pinned_inputs()
    require(test_sha == sha(raw["test"]), "Wrong small test digest")
    record, reference = parse(raw["predictions"]), parse(raw["test"])
    base, grades, origins, baseline, evidence = prior_ballots(prior_sha)
    locks = {key: sha(original.committed(path)) for key, path in ancestor.LOCKS.items()}
    locks.update(
        evidence, prior_export=prior_sha, predictions=sha(raw["predictions"]), test=test_sha,
    )
    original_test = parse(original.committed(PLAN_PATH.with_name("reply_test.json")))
    design = parse(ancestor.DESIGN.read_bytes())
    check_record(record, reference, locks, design, original_test["arms"]["paired"])
    return locks, record, reference, base, grades, origins, baseline


def package(replies, nonce, evidence):
    locks, _, reference, base, _, _, _ = evidence
    require(
        audit.digest(nonce) and set(replies) == set(ARMS) and set(base["replies"]) == {BASE},
        "Wrong projection fields",
    )
    merged = replies | base["replies"]
    for name, output in merged.items():
        expected = reference["arms"][name]
        require(
            set(output) == {"texts", "limited"}
            and all(
                isinstance(v, list) and len(v) == len(base["test"]["clips"])
                for v in output.values()
            )
            and all(isinstance(t, str) for t in output["texts"])
            and all(type(v) is bool for v in output["limited"])
            and sum(output["limited"]) == expected["unique"]["at_limit"],
            "Changed replies or cap count",
        )
        words = [re.findall(r"[^\W_]+", t.casefold()) for t in output["texts"]]
        for group, key in (("primary", "pairs"), ("expressive", "expressive_pairs")):
            pairs = base["test"][key]
            require(
                expected[group]["pairs"] == len(pairs)
                and expected[group]["same"] == sum(words[i] == words[j] for i, j in pairs),
                "Changed panel or reconstruction",
            )
        if name in ANALYSIS["text_invariant"]:
            contexts = {}
            for clip, text, limited in zip(
                base["test"]["clips"], output["texts"], output["limited"], strict=True,
            ):
                key = clip["script_id"]
                require(contexts.setdefault(key, (text, limited)) == (text, limited), "Text varied")
    reveal = {"schema": audit.SCHEMA, "nonce": nonce, "locks": locks, "replies": replies}
    return reveal, base | {"replies": merged}


def replay(reveal):
    locks = reveal["locks"]
    evidence = upstream(locks["test"], locks["prior_export"])
    expected, data = package(reveal["replies"], reveal["nonce"], evidence)
    require(audit.encoded(reveal) == audit.encoded(expected), "Different reveal or binding")
    _, _, _, _, grades, origins, baseline = evidence
    return data, grades, origins, baseline, locks


def decode(record):
    from transformers import AutoTokenizer

    from scripts import v6_reply_report as report

    raw = original.committed(PLAN_PATH.with_name("reply_inputs.json"))
    require(sha(raw) == record["inputs"], "Wrong input receipt")
    stamp = parse(raw)
    require(stamp["tokenizer"] == report.qd.vocabulary_pins(), "Wrong tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(report.qd.TOKENIZER, local_files_only=True)
    folder = audit.ROOT.parent / "decoder_scale" / "adapters" / STUDY / record["job"]
    replies = {}
    for name in ARMS:
        filename = name + ".npz"
        arrays = report.audio.load(folder / filename, record["outputs"][filename])
        report.validate(
            arrays,
            PLAN["cohort"]["test"]["clips"],
            len(LABELS),
            report.PAD,
            stamp["stops"],
            PLAN["decoding"]["max_new_tokens"],
        )
        texts, limited = report.translations(arrays, tokenizer.decode, stamp["stops"])
        replies[name] = {"texts": texts, "limited": limited}
    return replies


def publish(packets):
    require(set(packets) == set(RULES["release"]["files"]), "Missing packet")
    audit.ROOT.mkdir(mode=0o700, exist_ok=False)
    digests = {}
    for name in RULES["release"]["files"]:
        raw = audit.encoded(packets[name])
        target = audit.ROOT / f"{name}.json"
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(raw)
        require(target.read_bytes() == raw, "Packet write failed")
        digests[name] = sha(raw)
    return {
        "receipt_sha256": digests["receipt"],
        "withhold_reveal_sha256": digests["reveal"],
        "novel": packets["receipt"]["novel"],
        "displays_per_phase": len(packets["content"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-sha", required=True)
    parser.add_argument("--prior-sha", required=True)
    args = parser.parse_args()
    require(not audit.ROOT.exists(), "Export already exists")
    pinned = audit.sources()
    evidence = upstream(args.test_sha, args.prior_sha)
    reveal, data = package(decode(evidence[1]), secrets.token_hex(32), evidence)
    novel, carried = scale.partition(data, evidence[4])
    packets = audit.packets(reveal, novel, carried, pinned)
    print(canonical(publish(packets)))


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, KeyError, ValueError, IndexError, TypeError, subprocess.CalledProcessError):
        sys.exit("Unverified archives, prior ballots, decoding or output directory")
