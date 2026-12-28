from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from .clock import RATE, Estimate, spelling
from .protocol import PROXIES, SEAL, SPEC, checked, digest, encode, fingerprint, sealed, wave

MODEL = SPEC["labeler"]


def edit_costs(a, b):
    table = [list(range(len(b) + 1))]
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(row[-1] + 1, table[i][j + 1] + 1, table[i][j] + int(x != y)))
        table.append(row)
    return table


def unique_matches(expected, heard):
    before = edit_costs(expected, heard)
    after = edit_costs(expected[::-1], heard[::-1])
    best = before[-1][-1]
    result = {}
    for i, word in enumerate(expected):
        matches = []
        for j in range(len(heard) + 1):
            cost = before[i][j]
            if cost + 1 + after[len(expected) - i - 1][len(heard) - j] == best:
                matches.append(None)
            if j < len(heard):
                same = word == heard[j]
                if cost + int(not same) + after[len(expected) - i - 1][len(heard) - j - 1] == best:
                    matches.append(j if same else None)
        if len(matches) == 1 and matches[0] is not None:
            result[i] = matches[0]
    return result


def center(frame, pad):
    return (frame * MODEL["stride"] + MODEL["receptive"] // 2 - pad) * RATE // MODEL["rate"]


@dataclass(frozen=True)
class Token:
    text: str
    first: int
    last: int


def greedy(ids, symbols, pad):
    words = []
    frames = 0
    letters = []
    starts = []

    def flush():
        if letters:
            words.append(Token("".join(letters), starts[0], starts[-1]))
            letters.clear()
            starts.clear()

    for label, group in groupby(ids):
        if label:
            char = symbols.get(int(label), "?")
            if char == "|":
                flush()
            else:
                letters.append(char.lower())
                starts.append(center(frames, pad))
        frames += sum(1 for _ in group)
    flush()
    return words


def forced(scores, expected, vocab, pad):
    import numpy as np
    from adaptive_s2s.delivery_words import _ctc_path

    letters = "|".join(expected).upper()
    if any(letter not in vocab for letter in letters):
        return None
    labels = [vocab[letter] for letter in letters]
    needed = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
    if needed > len(scores):
        return None
    path = _ctc_path(scores, labels)
    if path is None:
        return None
    locations = np.searchsorted(path, np.arange(1, 2 * len(labels), 2))
    if np.any(locations >= len(path)) or not np.array_equal(path[locations], np.arange(1, 2 * len(labels), 2)):
        raise ValueError("Incomplete reference path")
    result = []
    start = 0
    for word in expected:
        end = start + len(word)
        result.append(Token(word, center(int(locations[start]), pad), center(int(locations[end - 1]), pad)))
        start = end + 1
    return result


@dataclass(frozen=True)
class Phase:
    tokens: list[Token]
    matched: dict[int, int]
    reference: list[Token] | None


def support(phases, i, call):
    anchors = []
    for phase in phases:
        if phase.reference is None:
            return {"reason": "no_path"}
        a = phase.matched.get(i)
        b = phase.matched.get(i + 1)
        if a is None or b is None or a + 1 != b:
            return {"reason": "nonunique_or_missing_neighbor"}
        anchors.extend((
            (phase.tokens[a].last, phase.tokens[b].first),
            (phase.reference[i].last, phase.reference[i + 1].first),
        ))
    if len(anchors) != 4 or any(not call.start <= a < b < call.end for a, b in anchors):
        return {"reason": "out_of_call_or_order"}
    last, following = zip(*anchors, strict=True)
    spread = max(max(last) - min(last), max(following) - min(following))
    if spread > RATE * MODEL["max_phase_and_path_spread_ms"] // 1000:
        return {"reason": "phase_or_path_disagreement", "spread": spread}
    return dict(reason="supported", earliest=min(last), latest=max(following), spread=spread, anchors=anchors)


def constraints(trial, phases):
    n = len(trial.text.split())
    cells = [{"index": i, "reason": "unknown_calls"} for i in range(n)]
    offset = 0
    for call in trial.calls:
        count = len(call.text.split())
        for i in range(offset, offset + count - 1):
            cells[i] = dict(index=i, start=call.start, end=call.end, **support(phases, i, call))
        cells[offset + count - 1]["reason"] = "call_final"
        offset += count
    return cells


def assess_prefix(expected, decodes):
    common = len(expected)
    for decoded in decodes:
        n = 0
        for left, right in zip(expected, decoded):
            if left != right:
                break
            n += 1
        common = min(common, n)
    stable = decodes[0] == decodes[1] == expected[:len(decodes[0])]
    return dict(decoded=decodes, lcp=common, stable_words=len(decodes[0]) if stable else None)


class Recognizer:
    def __init__(self):
        import json
        import os
        from pathlib import Path

        if os.environ.get("SYNTHESIS_V5_PARENT") != str(os.getppid()):
            raise RuntimeError("Use the measured V5 runner")

        import onnxruntime as ort
        from huggingface_hub import try_to_load_from_cache

        def artifact(name, sha):
            path = try_to_load_from_cache(MODEL["model"], name, revision=MODEL["revision"])
            if not isinstance(path, (str, Path)):
                raise ValueError(f"Missing local alignment artifact {name}")
            checked(Path(path), sha)
            return Path(path)

        weights = artifact("onnx/model_quantized.onnx", MODEL["weights"])
        self.vocab = json.loads(artifact("vocab.json", MODEL["vocab"]).read_bytes())
        self.symbols = {v: k for k, v in self.vocab.items() if len(k) == 1}
        if self.vocab["<pad>"] != 0 or "|" not in self.vocab:
            raise ValueError("Unexpected CTC alphabet")
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"],
                                           enable_fallback=False, read_config_from_model=False)
        live = self.session.get_session_options()
        if (self.session.get_providers() != ["CPUExecutionProvider"] or live.intra_op_num_threads != 1
                or live.inter_op_num_threads != 1 or live.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
                or live.get_session_config_entry("session.intra_op.allow_spinning") != "0"):
            raise ValueError("Uncontrolled alignment execution")
        self.runs = 0

    def observe(self, signal, expected=None):
        import numpy as np
        import soxr

        samples = soxr.resample(signal.copy(), RATE, MODEL["rate"])
        phases = []
        for pad in MODEL["pad_after_resample"]:
            audio = np.pad(samples, (pad, 0))
            normalized = np.asarray((audio - audio.mean()) / np.sqrt(audio.var() + 1e-7), dtype=np.float32)
            if len(audio) < MODEL["receptive"] or (expected is not None and not np.any(audio)):
                raise ValueError("No analyzable audio before interruption")
            if self.runs >= MODEL["max_inferences"]:
                raise ValueError("Unregistered extra inference")
            self.runs += 1
            scores = self.session.run(None, {"input_values": normalized[None]})[0][0]
            frames = 1 + (len(audio) - MODEL["receptive"]) // MODEL["stride"]
            if scores.ndim != 2 or len(scores) != frames or not np.isfinite(scores).all():
                raise ValueError("Invalid CTC frame clock")
            tokens = greedy(scores.argmax(axis=1), self.symbols, pad)
            words = [token.text for token in tokens]
            if expected is None:
                phases.append(words)
            else:
                reference = forced(scores, expected, self.vocab, pad)
                phases.append(Phase(tokens, unique_matches(expected, words), reference))
        return phases


def measure(row, recognizer):
    trial = Estimate.restore(row)
    signal = wave(row["id"], row["pcm_sha256"], trial.samples)
    expected = [spelling(t) for t in trial.text.split()]
    prefix = signal[:row["prefix"]]
    if digest(prefix.tobytes()) != row["pulled_prefix_sha256"] or row["played_sha256"] != row["pcm_sha256"]:
        raise ValueError("The observed prefix must match the single Player cursor")
    short_decodes = recognizer.observe(prefix)
    phases = recognizer.observe(signal, expected)
    if digest(signal.tobytes()) != row["pcm_sha256"]:
        raise ValueError("Mutated playback samples")
    return dict(
        id=row["id"], pair=row["pair"], pcm_sha256=row["pcm_sha256"], prefix_samples=len(prefix),
        prefix_sha256=digest(prefix.tobytes()), prefix=assess_prefix(expected, short_decodes),
        full=[[t.text for t in phase.tokens] for phase in phases], cells=constraints(trial, phases),
    )


def run():
    predictions = sealed()
    lock = fingerprint(SEAL)
    model = Recognizer()
    with PROXIES.open("xb") as stream:
        for row in predictions:
            result = measure(row, model)
            stream.write(encode(result | {"seal": lock}))
            stream.flush()
    if model.runs != MODEL["max_inferences"] or fingerprint(SEAL) != lock:
        raise ValueError("Changed predictions or incomplete alignment")
    print("Offline CTC", model.runs, "runs", fingerprint(PROXIES), flush=True)


if __name__ == "__main__":
    run()
