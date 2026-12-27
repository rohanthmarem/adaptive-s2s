import argparse
import json
import time
from collections import Counter

from reasoning_note_archive import encode, require, write
from reasoning_note_data import open_input
from reasoning_note_meter import inkling
from reasoning_note_replay import BUDGETS, COSTS, location, paths, verify, view_rows
from reasoning_note_units import header


def validate(indexed, units, questions, costs, tokens, render, vocab, envelope):
    result = Counter()
    for view, rows in indexed.items():
        visible, counts = view_rows(view, units, costs)
        anonymous = view == "anonymous"
        lines = [u.render(i, anonymous=anonymous) for i, u in enumerate(visible)]
        timed = visible[0].start_ms is not None
        expected = [tokens(text) for text in lines]
        require([len(ids) for ids in expected] == counts, "Edited line costs")
        for i, (q, row) in enumerate(zip(questions, rows, strict=True)):
            seen = set()
            noted = header(q, timed=timed)
            first = tokens(noted)
            require(len(first) == costs["header"][i], "Edited query costs")
            for outputs in row["rows"].values():
                for budget, choice in zip(BUDGETS, outputs, strict=True):
                    if not choice:
                        result["empty"] += 1
                        continue
                    require(choice == sorted(set(choice)), "Nonchronological quotes")
                    packed = len(first) + sum(counts[j] for j in choice)
                    require(packed <= budget, "Overflow")
                    result["selected"] += 1
                    tag = tuple(choice)
                    if tag in seen:
                        continue
                    seen.add(tag)
                    content = noted + "".join(lines[j] for j in choice)
                    actual = tokens(content)
                    ids = first + [item for j in choice for item in expected[j]]
                    require(ids == actual and len(actual) == packed, "Full prompt mismatch")
                    require(vocab.decode(ids) == content, "Quote bytes changed")
                    if len(seen) == 1:
                        via_runtime = vocab.tokenize(render(content))
                        require(len(via_runtime) == packed + envelope, "TML turn mismatch")
                        require(vocab.ordinary(content) == actual, "Direct tokenizer mismatch")
                        result["full_tml_check"] += 1
                    result["distinct"] += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("demo", "test"))
    args = parser.parse_args()
    verify(args.split)
    operators = inkling()
    tokens, vocab, render, verification = operators
    require(verification == json.loads((COSTS / "vocabulary.json").read_bytes()), "Wrong vocabulary")
    results = Counter()
    started = time.process_time()
    for source, costs in paths(args.split):
        data = json.loads((location(args.split) / source.name).read_bytes())
        units, questions = open_input(source)
        results.update(validate(data["views"], units, questions, costs, tokens, render, vocab, verification["empty_turn_tokens"]))
    write(location(args.split) / "parity.json", encode(results))
    print(args.split, dict(results), round(time.process_time() - started, 5))


if __name__ == "__main__":
    main()
