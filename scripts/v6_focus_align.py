import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from v6_focus_source import PROTOCOL, SPEC, WORK, sha, words


def viterbi(scores, labels):
    if (scores.ndim != 2 or not np.isfinite(scores).all() or labels.ndim != 1 or not len(labels)
            or not np.issubdtype(labels.dtype, np.integer) or labels.min() <= 0 or labels.max() >= scores.shape[1]
            or len(labels) + (labels[:-1] == labels[1:]).sum() > len(scores)):
        raise ValueError("Infeasible CTC alignment")
    states = np.zeros(2 * len(labels) + 1, np.int32)
    states[1::2] = labels
    skip = states[2:] != states[:-2]
    prev = np.full(len(states), -np.inf)
    prev[0] = 0.
    moves = np.zeros((len(scores), len(states)), dtype=np.uint8)
    for i, score in enumerate(scores):
        nxt = prev.copy()
        better = prev[:-1] > nxt[1:]
        moves[i, 1:][better] = 1
        nxt[1:][better] = prev[:-1][better]
        jump = skip & (prev[:-2] > nxt[2:])
        moves[i, 2:][jump] = 2
        nxt[2:][jump] = prev[:-2][jump]
        prev = nxt + score[states]
    position = len(states) - 2 + int(prev[-1] > prev[-2])
    path = np.empty(len(scores), np.int32)
    for i in range(len(scores) - 1, -1, -1):
        path[i] = position
        position -= int(moves[i, position])
    if position or set(path[path % 2 == 1]) != set(range(1, len(states), 2)):
        raise ValueError("Incomplete CTC alignment")
    return path


def expand(bounds, length):
    result = []
    for i, (start, end) in enumerate(bounds):
        a = (bounds[i - 1][1] + start) // 2 if i else 0
        b = (bounds[i + 1][0] + end) // 2 if i + 1 < len(bounds) else length
        result.append((max(a, start - 4), min(b, end + 4)))
    return result


def spans(scores, vocab, tokens):
    text = "|".join(tokens).upper()
    labels = np.array([vocab[c] for c in text])
    path = viterbi(scores, labels)
    indices = np.searchsorted(path, np.arange(1, 2 * len(text), 2))
    ends = np.searchsorted(path, np.arange(1, 2 * len(text), 2), side="right")
    start, bounds = 0, []
    for word in tokens:
        bounds.append((int(indices[start]), int(ends[start + len(word) - 1])))
        start += len(word) + 1
    inverse = {v: k.lower() for k, v in vocab.items()}
    cursor, guess, found = 0, "", []
    for c, group in groupby(scores.argmax(1)):
        count = len(list(group))
        letter = inverse.get(int(c))
        if letter == "|" and guess:
            found.append((guess, a, b))
            guess = ""
        elif letter and letter != "|":
            if not guess:
                a = cursor
            guess += letter
            b = cursor + count
        cursor += count
    if guess:
        found.append((guess, a, b))
    greedy = expand([(a, b) for _, a, b in found], len(scores))
    return expand(bounds, len(scores)), [(row[0], *span) for row, span in zip(found, greedy, strict=True)]


def read_clip(work, row):
    import soundfile as sf
    import soxr

    path = work / "clips" / (row["id"] + ".wav")
    if sha(path) != row["sha"]:
        raise ValueError("Speech clip checksum changed")
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(1)
    if rate != 16000:
        wave = soxr.resample(wave, rate, 16000)
    if not np.isfinite(wave).all() or len(wave) < 400 or wave.std() < 1e-5:
        raise ValueError("Empty, invalid or too short for CTC")
    return wave


def run(work):
    from benchmark_policy_check_asr import WEIGHTS, recognizer

    session, vocab = recognizer()
    chars = {v: k for k, v in vocab.items()}
    source = work / "sources.json"
    if sha(source) != SPEC["sources"]:
        raise ValueError("Unexpected input manifest")
    directory = work / "alignment"
    directory.mkdir(exist_ok=True)
    records = {}
    for i, row in enumerate(json.loads(source.read_text())):
        path = directory / (row["id"] + ".json")
        stamp = {"audio": row["sha"], "tokens": words(row["text"]), "ctc": WEIGHTS, "aligner": sha(Path(__file__))}
        if path.is_file() and (cache := json.loads(path.read_text()))["source"] == stamp:
            records[row["id"]] = cache
            continue
        audio = read_clip(work, row)
        normalized = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        scores = session.run(None, {"input_values": normalized[None]})[0][0]
        times, greedy = spans(scores, chars, stamp["tokens"])
        cache = dict(source=stamp, frames=len(scores), times=times, greedy=greedy)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(cache))
        tmp.replace(path)
        records[row["id"]] = cache
        if i % 50 == 0:
            print("processed", i + 1, flush=True)
    payload = {"protocol": sha(PROTOCOL), "sources": sha(source), "clips": records}
    (work / "align.json").write_text(json.dumps(payload, allow_nan=False))
    print("aligned", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    run(parser.parse_args().work)
