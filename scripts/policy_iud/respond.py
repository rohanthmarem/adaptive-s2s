import argparse
import math
from collections import Counter
from pathlib import Path

from policy_iud import EXP, read, save, sha
from policy_iud.catalog import words
from policy_iud.options import CHOICES, CONTRACT, checked, response

MODES = ("repeat", "confirm", "choice_only")
REPORT = EXP / "render.json"


def contains(tokens, query):
    return any(tokens[k:k + len(query)] == query for k in range(len(tokens) - len(query) + 1))


def distinguishing_phrase(first, second):
    a, b = words(first), words(second)
    for width in range(2, len(a) + 1):
        for at in range(len(a) - width + 1):
            phrase = a[at:at + width]
            if not contains(b, phrase):
                return " ".join(phrase)
    return ""


def choose(entry, score, mode, *, require="", exclude="", allow=(0, 1)):
    if mode not in MODES or len(entry["options"]) != 2 or any(type(i) is not int or i not in (0, 1) for i in allow):
        raise ValueError("Unknown option or reply mode")
    if any(clause and not words(clause) for clause in (require, exclude)):
        raise ValueError("Invalid phrase restriction")
    if score is None or not math.isfinite(score):
        return None, ""
    for index in ((1, 0) if score < -1e-9 else (0, 1)):
        option = entry["options"][index]
        tokens = words(option["plan"])
        if index not in allow or require and not contains(tokens, words(require)):
            continue
        if exclude and contains(tokens, words(exclude)):
            continue
        return index, response(option, index, mode)
    return None, ""


def correct_form(entry, index, output, mode):
    if index not in (0, 1) or not output:
        return False
    plan = entry["options"][index]["plan"]
    if mode == "choice_only":
        return output == ("One.", "Two.")[index]
    if mode == "repeat":
        return output == plan
    return (
        mode == "confirm" and output.startswith("Do you mean ") and output.endswith("?")
        and output.count("?") == 1 and words(output)[3:] == words(plan)
    )


def stress(choices, vocabulary):
    results = Counter()
    maximum = {mode: 0 for mode in MODES}
    for entry in choices.values():
        reversed_entry = entry | {"options": entry["options"][::-1]}
        for index, option in enumerate(entry["options"]):
            signal = 1 - 2 * index
            alternative = entry["options"][1 - index]
            include = distinguishing_phrase(option["plan"], alternative["plan"])
            exclude = distinguishing_phrase(alternative["plan"], option["plan"])
            for mode in MODES:
                selected, output = choose(entry, signal, mode)
                ids = vocabulary.ordinary(output)
                if not correct_form(entry, index, output, mode) or selected != index or vocabulary.decode(ids) != output:
                    raise ValueError("Lost format or plan content")
                maximum[mode] = max(maximum[mode], len(ids))
                results[mode] += 1
                reverse, rendered = choose(reversed_entry, -signal, mode)
                if reverse != 1 - index or not correct_form(reversed_entry, reverse, rendered, mode):
                    raise ValueError("Reordering options changed the selection")
                results["reversal"] += 1
                tests = {"allow_only": {"allow": (index,)}}
                if include:
                    tests["require_phrase"] = {"require": include}
                if exclude:
                    tests["forbid_phrase"] = {"exclude": exclude}
                for name, control in tests.items():
                    if choose(entry, -signal, mode, **control) != (selected, output):
                        raise ValueError("Acoustics overrode an explicit restriction")
                    results[name] += 1
                if choose(entry, signal, mode, allow=()) != (None, ""):
                    raise ValueError("Spoke a forbidden action")
                results["no_action"] += 1
    if max(maximum.values()) > 56:
        raise ValueError("Native reply budget exceeded")
    return {"passes": dict(results), "max_reply_tokens": maximum}


def main():
    from reasoning_branch_tokens import HEADER_SHA, Vocabulary

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("score", "verify"))
    args = parser.parse_args()
    result = stress(checked(CHOICES), Vocabulary())
    result.update(
        method=sha(Path(__file__)), options=sha(CONTRACT), native_vocabulary=HEADER_SHA,
        structured_constraints=True, synthetic_opposite_scores=True, max_tokens=56,
        live_generation=False, natural_language_parsing=False, speech_synthesis=False,
    )
    if args.stage == "score":
        save(REPORT, result)
    elif result != read(REPORT):
        raise ValueError("Reply formatting changed")
    print(result["passes"], result["max_reply_tokens"])


if __name__ == "__main__":
    main()
