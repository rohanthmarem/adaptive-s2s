import argparse
import json
import os
from collections import Counter
from pathlib import Path

from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.__main__ import DESIGN, ROOT, check_lock, design, save
from scripts.utterance_boundary.candidate import (
    MAX_ENCLOSED, MONTHS, NUMBER, PREFIX, REFERENCES, SUFFIX, WORDS, balance, boundary, sentences,
)
from scripts.utterance_boundary.gold import corpus
from scripts.utterance_boundary.metrics import CAPS, memory
from scripts.utterance_boundary.positions import compare, sites
from scripts.utterance_boundary.recall import CORPORA, ORIGINAL, PLAN, RESULTS, SHARED, plan
from scripts.utterance_boundary.replay import GAP
from scripts.utterance_boundary.sources import digest

REPORT = ROOT / "attribution.json"
LOCK = "20838daf785ca99a07fda7bd8426ce00802600c4d0467d21fef0a1432403db08"
ENCLOSED = {'"': "double_quote", "'": "single_quote", ")": "parenthesis", "]": "bracket", "}": "brace", "»": "guillemet"}


def reason(phrase, offset):
    start = 0
    for fragment in sentences(phrase, GAP):
        if start + len(fragment) >= offset:
            break
        start += len(fragment) + 1
    stack = []
    previous = ""
    for count, match in enumerate(WORDS.finditer(phrase[start:]), 1):
        if not stack:
            opened = count
        prior, previous = previous, match[1]
        balance(previous, stack)
        end = start + match.end(1)
        if not GAP.match(phrase, end):
            continue
        blocked = stack and count - opened < MAX_ENCLOSED
        following = phrase[start + match.end():]
        allowed = boundary(prior, previous, following)
        if not blocked and allowed is None:
            return "unresolved", False
        if end < offset and (blocked or not allowed):
            continue
        if end != offset or not blocked and allowed:
            break
        if blocked:
            return ENCLOSED[stack[-1]], allowed is not True
        word = previous.strip("([{\"'«)]}»").casefold()
        if word in SUFFIX:
            return "suffix", False
        if PREFIX.fullmatch(word):
            return "prefix", False
        if word.rstrip(".") in MONTHS or word in REFERENCES:
            return "calendar_reference", False
        if NUMBER.search(word) and following[0].isdigit():
            return "adjacent_numbers", False
        return "other_context", False
    raise ValueError("The guarded renderer did not veto this offset")


def explain(text, paths, i):
    if i not in paths["candidate_legacy"].edges:
        return "absent_before_renderer_guard", False
    start = 0
    for end in paths["candidate"].ends:
        if start < i < end:
            return reason(text[start:end], i - start)
        start = end + 1
    raise ValueError("Missing submission for the classified renderer veto")


def attribute(folder, name, cap, reference):
    split, joined = Counter(), Counter()
    overlap = later = 0
    for _, passage in corpus(name, folder):
        clocks, paths, _ = compare(passage, "pieces", cap)
        a, b = paths[ORIGINAL], paths[SHARED]
        for site in sites(passage)[0]:
            i = site.offset
            if site.kind not in ("terminal", "internal") or i not in a.edges or i in b.edges:
                continue
            label, also_blocked = explain(speakable(passage.text), paths, i)
            overlap += also_blocked
            if site.kind == "terminal":
                joined[label] += 1
                later += b.available(i, len(clocks) + 1) > a.available(i, len(clocks) + 1)
            else:
                split[label] += 1
    record, = (r for r in reference if r.get("table") == "paired" and r["source"] == name and r["cap"] == cap
               and r["mode"] == "pieces" and r["arm"] == SHARED and r["group"] == "all")
    if (split.total(), joined.total()) != (record.get("fixed", 0), record.get("lost", 0)):
        raise ValueError("Classification changed a predeclared comparison")
    return {"fixed_internal": split, "lost_terminal": joined, "lost_with_later_text": later,
            "enclosure_with_secondary_lexical_veto": overlap}


def report(folder):
    if digest(RESULTS) != LOCK:
        raise ValueError("Expected the original frozen recall counts")
    reference = list(map(json.loads, RESULTS.read_text().splitlines()))
    return {
        "source": LOCK, "method": "posthoc_active_veto_at_original_only_offsets_not_an_ablation",
        "schedule": "pieces", "priority": "enclosure_then_token_context_count_overlapping_conditions_separately",
        "runs": {name: {str(k): attribute(folder, name, k, reference) for k in CAPS} for name in CORPORA},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    check_lock(DESIGN, design())
    check_lock(PLAN, plan())
    (check_lock if args.check else save)(REPORT, report(args.folder))
    print(REPORT, digest(REPORT), "peak_mib", memory())


if __name__ == "__main__":
    main()
