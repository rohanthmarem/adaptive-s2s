import argparse
import hashlib
import json
import math
import struct
import zlib
from collections import deque
from numbers import Real
from pathlib import Path


TICK = 80
HEADER = struct.Struct("<4sII")
LABELS = ("speech_id", "delivery_id", "tone_id", "event_id")
TABLE = struct.Struct("<256f")


def align_intervals(ranges, times):
    if any(not 0 <= begin <= end < float("inf") for begin, end in times):
        raise ValueError("Invalid ASR word interval")
    spans = sorted(enumerate(times), key=lambda item: item[1][0])
    active, cursor, output = [], 0, []
    previous = -1
    for token_start, token_end in ranges:
        if token_start < previous:
            raise ValueError("Acoustic tokens are out of order")
        previous = token_end
        while cursor < len(spans) and spans[cursor][1][0] < token_end:
            active.append(spans[cursor])
            cursor += 1
        active = [(i, time) for i, time in active if time[1] > token_start]
        intervals = [(min(end, token_end) - max(start, token_start), -i) for i, (start, end) in active]
        amount, index = max(intervals, default=(0, 0))
        output.append(-index if amount > 0 else None)
    return output


def envelope(tag, fields, body):
    header = json.dumps(fields, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    data = header + body
    return HEADER.pack(tag, len(header), zlib.crc32(data)) + data


def split(tag, raw):
    if len(raw) < HEADER.size:
        raise ValueError("Truncated note or table")
    kind, length, crc = HEADER.unpack_from(raw)
    data = raw[HEADER.size:]
    if kind != tag or length > len(data) or zlib.crc32(data) != crc:
        raise ValueError("Unexpected version or checksum")
    meta = json.loads(data[:length])
    if not isinstance(meta, dict):
        raise ValueError("Missing metadata")
    return meta, data[length:]


def parse_words(rows):
    words = []
    for text, start, end, prob in rows:
        if (not isinstance(text, str) or any(isinstance(v, bool) or not isinstance(v, Real)
                                             for v in (start, end, prob))
                or not 0 <= start <= end < math.inf or not 0 <= prob <= 1):
            raise ValueError("Invalid recognized word")
        words.append(dict(text=text, start=start, end=end, prob=prob))
    return words


def validate_focus(meta):
    expected = dict(kind="requested_emphasis", available_ms=meta["audio_ms"])
    if meta.get("focus") != expected:
        raise ValueError("Word emphasis is available only after completing the utterance")


def softmax(logits):
    peak = max(logits)
    exp = [math.exp(v - peak) for v in logits]
    total = sum(exp)
    return [v / total for v in exp]


class NoteCodec:
    def __init__(self, tone_labels, event_labels, tone, events, burn_in, lag, context):
        if (len(tone_labels) != 8 or len(event_labels) != 5 or len(tone) != 256 or len(events) != 256
                or any(not isinstance(k, str) or not k for k in [*tone_labels, *event_labels])
                or len(set(tone_labels)) != 8 or len(set(event_labels)) != 5
                or any(type(n) is not int for n in (burn_in, lag, context))
                or not 0 <= burn_in <= 255 or lag not in (0, 1, 2) or not 1 <= context <= 256):
            raise ValueError("Unexpected voice vocabulary")
        if any(len(r) != 8 or not all(math.isfinite(v) for v in r) for r in tone):
            raise ValueError("Invalid tone table")
        if any(len(r) != 5 or not all(0 <= v <= 1 for v in r) for r in events):
            raise ValueError("Invalid event table")
        self.tone_labels = tuple(tone_labels)
        self.event_labels = tuple(event_labels)
        self.tone = tuple(map(tuple, tone))
        self.events = tuple(map(tuple, events))
        self.burn_in, self.lag, self.context = burn_in, lag, context
        self.identity = hashlib.sha256(self.serialize()).hexdigest()

    @classmethod
    def from_units(cls, units):
        from .acoustic_tokens import AFFECT_LABELS, LOCAL_EVENTS, TICK_MS

        if (TICK_MS != TICK or units.size != 256 or units.tone is None or units.tone.table is None
                or units.events is None or units.events.vocabulary is None):
            raise ValueError("This encoder requires trained tone and event vocabularies for note packing")
        return cls(AFFECT_LABELS, LOCAL_EVENTS, units.tone.table.tolist(), units.events.vocabulary.values.tolist(),
                   units.events.start, units.lag, units.tone.context)

    def serialize(self):
        columns = [*zip(*self.tone), *zip(*self.events)]
        return envelope(b"S2B1", dict(tone_labels=self.tone_labels, event_labels=self.event_labels,
                                      lag=self.lag, burn_in=self.burn_in, context=self.context),
                        b"".join(TABLE.pack(*v) for v in columns))

    @classmethod
    def load(cls, raw):
        header, data = split(b"S2B1", raw)
        if len(data) != 13 * TABLE.size or set(header) != {"tone_labels", "event_labels", "lag", "burn_in", "context"}:
            raise ValueError("Unexpected decoder dimensions")
        columns = list(TABLE.iter_unpack(data))
        return cls(tone=list(zip(*columns[:8])), events=list(zip(*columns[8:])), **header)

    def count(self, duration):
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid audio duration")
        return max(0, int(duration // TICK) - self.lag)

    def _alerts(self, encoded, matches):
        if not isinstance(encoded, list) or len(encoded) > 2 * len(matches):
            raise ValueError("Expected a list of alert ticks")
        previous = -1
        last = [-2, -2]
        result = []
        for item in encoded:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("Invalid alert record")
            tick, kind, score = item
            if (type(tick) is not int or type(kind) is not int or kind not in (0, 1)
                    or not 1 <= tick < len(matches) or tick < previous or tick - last[kind] < 3
                    or type(score) not in (float, int) or not 0 < score <= 1):
                raise ValueError("Invalid alert timing, event or score")
            previous = last[kind] = tick
            result.append({
                "event": self.event_labels[kind], "word_index": matches[tick],
                "start_ms": TICK * (tick - 1), "end_ms": TICK * (tick + 1),
                "available_ms": TICK * (tick + self.lag + 1), "score": score,
            })
        return result

    def pack(self, trace):
        if (trace.get("tick_ms") != TICK or trace.get("delay_ms") != self.lag * TICK
                or trace.get("codes_per_stream") != 256 or self.count(trace["audio_ms"]) != len(trace["tokens"])):
            raise ValueError("Inconsistent tick grid")
        words = [[r["text"], r["start"], r["end"], r.get("prob", 1.0)] for r in trace["words"]]
        parse_words(words)
        words = [[word, float(a), float(b), float(prob)] for word, a, b, prob in words]
        data = bytearray()
        for i, token in enumerate(trace["tokens"]):
            if (token["start_ms"] != TICK * i or token["end_ms"] != TICK * (i + 1)
                    or token["available_ms"] != TICK * (i + 1 + self.lag)
                    or ("event_id" in token) != (i >= self.burn_in)):
                raise ValueError("Invalid token alignment")
            for key in LABELS if i >= self.burn_in else LABELS[:3]:
                value = token.get(key)
                if type(value) is not int or not 0 <= value <= 255:
                    raise ValueError("Expected an unsigned byte per acoustic stream")
                data.append(value)
        meta = {"decoder": self.identity, "words": words, "text": trace["text"], "audio_ms": trace["audio_ms"]}
        if "alerts" in trace:
            records = trace["alerts"]
            if not isinstance(records, list) or any(
                not isinstance(r, dict) or type(r.get("end_ms")) is not int or r.get("event") not in self.event_labels[:2]
                for r in records
            ):
                raise ValueError("Expected event observations on completed ticks")
            encoded = [[r["end_ms"] // TICK - 1, self.event_labels.index(r["event"]), r.get("score")] for r in records]
            matches = align_intervals(((t["start_ms"], t["end_ms"]) for t in trace["tokens"]),
                                      [(a * 1000, b * 1000) for _, a, b, _ in words])
            if self._alerts(encoded, matches) != records:
                raise ValueError("Alert and word alignment disagree")
            meta["alert_ticks"] = encoded
        if "context" in trace:
            meta["context"] = trace["context"]
        if "focus" in trace:
            meta["focus"] = trace["focus"]
            validate_focus(meta)
            for row in trace["words"]:
                code = row.get("focus_id", 0)
                if type(code) is not int or not 0 <= code <= 255:
                    raise ValueError("Invalid word emphasis code")
                data.append(code)
            return envelope(b"S2N2", meta, data)
        if any("focus_id" in r for r in trace["words"]):
            raise ValueError("Missing emphasis metadata")
        return envelope(b"S2N1", meta, data)

    def unpack(self, raw):
        focus = raw[:4] == b"S2N2"
        meta, data = split(b"S2N2" if focus else b"S2N1", raw)
        if meta.get("decoder") != self.identity:
            raise ValueError("Wrong codebook for this note")
        count = self.count(meta["audio_ms"])
        size = 3 * count + max(0, count - self.burn_in)
        words = parse_words(meta["words"])
        if len(data) != size + focus * len(words) or focus != ("focus" in meta):
            raise ValueError("Incomplete ID stream")
        if focus:
            validate_focus(meta)
            for row, code in zip(words, data[size:], strict=True):
                if code:
                    row["focus_id"] = code
            data = data[:size]
        matches = align_intervals(((i * TICK, (i + 1) * TICK) for i in range(count)),
                                  [(r["start"] * 1000, r["end"] * 1000) for r in words])
        if "alerts" in meta:
            raise ValueError("Expected compact alert ticks")
        if "alert_ticks" in meta:
            meta["alerts"] = self._alerts(meta.pop("alert_ticks"), matches)
        requested = {}
        for row in words:
            tick = min(count, int((row["end"] * 1000 + 1e-6) // TICK) - self.lag)
            if tick > 0 and (tick + self.lag) * TICK > row["start"] * 1000 + 1e-6:
                requested.setdefault(tick, []).append(row)
        tokens = []
        past = deque(maxlen=self.context)
        codes = iter(data)
        for i, match in enumerate(matches):
            end = TICK * (i + 1)
            available = end + self.lag * TICK
            item = dict(start_ms=end - TICK, end_ms=end, available_ms=available, word_index=match,
                        speech_id=next(codes), delivery_id=next(codes), tone_id=next(codes))
            past.append(self.tone[item["tone_id"]])
            if i >= self.burn_in:
                key = next(codes)
                scores = dict(zip(self.event_labels, self.events[key], strict=True))
                item.update(event_id=key, event_scores=scores)
                if match is not None:
                    peaks = words[match].setdefault("event_peaks", {})
                    for label, value in scores.items():
                        peaks[label] = max(peaks.get(label, 0.), value)
                    words[match]["events_available_ms"] = available
            if i + 1 in requested:
                p = softmax([math.fsum(channel) / len(past) for channel in zip(*past)])
                for row in requested[i + 1]:
                    row["tone_prefix"] = dict(count=len(past), available_ms=available, target_end_ms=end,
                                              probs=dict(zip(self.tone_labels, p, strict=True)))
            tokens.append(item)
        return dict(meta, words=words, tokens=tokens, tick_ms=TICK, delay_ms=self.lag * TICK,
                    codes_per_stream=256, uncovered_tail_ms=meta["audio_ms"] - count * TICK)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("note", type=Path)
    cli.add_argument("--tables", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.resolve() in {args.tables.resolve(), args.note.resolve()}:
        cli.error("Keep the output separate from the packet and decoder tables")
    decoded = NoteCodec.load(args.tables.read_bytes()).unpack(args.note.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(decoded, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    print(len(decoded["words"]), "words", len(decoded["tokens"]), "ticks")
