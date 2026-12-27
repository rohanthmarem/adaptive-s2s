import json
import sys
import time
from functools import lru_cache
from pathlib import Path

from reasoning_note_archive import OUT, ROOT, SPLITS, encode, require, sha, write
from reasoning_note_data import BLIND, checksum, open_input, prepare
from reasoning_note_units import header

COSTS = OUT / "costs"


def inkling():
    folder = (
        ROOT
        / f".venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    sys.path.extend([str(ROOT / "src"), str(folder)])
    import reasoning_branch_tokens as bpe

    from inkling_duplex.llm import VOICE_PERSONA, Turn, render_prompt

    vocab = bpe.Vocabulary()
    verification = vocab.verify()

    @lru_cache(maxsize=24576)
    def piece(value):
        return tuple(bpe.combine(value.encode(), vocab.ranks))

    def tokens(text):
        result = []
        end = 0
        for match in bpe.WORDS.finditer(text):
            if end != match.start():
                raise ValueError("Unmatched pretoken")
            result.extend(piece(match[0]))
            end = match.end()
        require(end == len(text), "Partial pretokenization")
        return result

    def wrapper(text):
        return render_prompt(VOICE_PERSONA, [Turn("user", text)], effort=0.0)

    verification["empty_turn_tokens"] = len(vocab.tokenize(wrapper("")))
    verification["runtime_template"] = sha(ROOT / "src/inkling_duplex/llm.py")
    verification["implementation"] = sha(Path(bpe.__file__))
    verification["output_reserve"] = 160
    return tokens, vocab, wrapper, verification


def measure(tokens, rows, questions):
    timed = rows[0].start_ms is not None
    require(all((u.start_ms is not None) == timed for u in rows), "Mixed clocks")
    plain = [len(tokens(u.text)) for u in rows]
    value = {
        "text": plain,
        "query": [len(tokens(q)) for q in questions],
        "header": [len(tokens(header(q, timed=timed))) for q in questions],
    }
    for mode in ("attributed", "anonymous"):
        lines = [u.render(i, anonymous=mode == "anonymous") for i, u in enumerate(rows)]
        value[mode] = [len(tokens(line)) for line in lines]
        joined = header(questions[0], timed=timed) + "".join(lines)
        require(
            len(tokens(joined)) == value["header"][0] + sum(value[mode]),
            "Nonadditive rows",
        )
    return value


def meter(paths, operators):
    tokens, vocab, wrapper, verification = operators
    manifest = {}
    timings = []
    for path in paths:
        target = COSTS / path.parent.name / path.name
        source_sha = sha(path)
        if target.exists():
            cached = json.loads(target.read_bytes())
            require(
                cached["input"] == source_sha
                and cached["meter"] == checksum(verification),
                "Stale costs",
            )
        else:
            rows, questions = open_input(path)
            start = time.process_time()
            costs = measure(tokens, rows, questions)
            timings.append(time.process_time() - start)
            snippet = header(questions[-1], timed=rows[0].start_ms is not None) + rows[
                -1
            ].render(len(rows) - 1)
            require(tokens(snippet) == vocab.ordinary(snippet), "Vocabulary mismatch")
            require(
                len(vocab.tokenize(wrapper(snippet)))
                == len(tokens(snippet)) + verification["empty_turn_tokens"],
                "Wrapper mismatch",
            )
            write(
                target,
                encode(
                    {
                        "input": source_sha,
                        "meter": checksum(verification),
                        "costs": costs,
                    }
                ),
            )
        manifest[path.stem] = sha(target)
    return manifest, sum(timings)


def generate():
    prepare(SPLITS)
    started = time.process_time()
    operators = inkling()
    record = operators[-1]
    write(COSTS / "vocabulary.json", encode(record))
    print(
        "parity",
        record["full_id_matches"],
        record["bytes_read"],
        record["empty_turn_tokens"],
        round(time.process_time() - started, 4),
        flush=True,
    )
    for split in ("demo", "train", "val", "test"):
        paths = sorted((BLIND / split).glob("*.json"))
        require(len(paths) == SPLITS.get(split, 1), "Missing blinded input")
        manifest, cpu = meter(paths, operators)
        write(COSTS / (split + ".json"), encode(manifest))
        print(split, len(manifest), checksum(manifest), round(cpu, 4), flush=True)


if __name__ == "__main__":
    generate()
