from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from threading import Event
from time import perf_counter_ns

import numpy as np
from decode_opening_clock import RATE, TICK, time_blocks
from decode_opening_data import PANELS, SOURCE
from decode_wake_live import Session
from decode_word_audio import samples
from spoken_reasoning import digest

PERIOD = {"poll32": TICK, "wake32": TICK, "poll8": TICK // 4, "wake8": TICK // 4}
MS = RATE // 1000
NS = 10**9


def configuration(panel, case):
    seed = sha256(f"owner-1/{panel}/{case}".encode()).digest()
    phases = [int.from_bytes(seed[i : i + 2], "little") % TICK for i in (0, 2)]
    return *phases, sorted(PERIOD, key=lambda name: sha256(seed + name.encode()).digest())


def target_word(row):
    word = row.metrics["content_word_ms"]
    if word is None:
        return None
    index = row.index
    offset = round(word * MS) - time_blocks(row.blocks)[0][index]
    if 0 <= offset < row.blocks[index].samples:
        return index, offset
    return None


def clips(panel, row):
    folder = PANELS["held" if panel == "reuse" else panel]
    path = SOURCE / folder / row.observed["arm"] / (row.key + ".wav")
    if digest(path) != row.observed["pcm_sha256"]:
        raise ValueError("Voice archive changed")
    pcm = np.frombuffer(samples(path, sum(b.samples for b in row.blocks)), dtype="<f4")
    pcm.flags.writeable = False
    offset = 0
    result = []
    for b, phrase in zip(row.blocks, row.observed["schedule"], strict=True):
        audio = pcm[offset : offset + b.samples]
        if not np.any(audio):
            raise ValueError("Missing recorded speech")
        result.append((phrase["text"], audio))
        offset += b.samples
    return result


def positions(output, clips):
    cursor = 0
    starts = []
    for _, pcm in clips:
        raw = memoryview(pcm).cast("B")
        index = output.find(raw, cursor)
        if index < cursor or index % 4 or any(output[cursor:index]):
            raise ValueError("Non-identical, duplicated or missing speech")
        starts.append(index // 4)
        cursor = index + len(raw)
    if any(output[cursor:]):
        raise ValueError("Unexpected trailing audio")
    return starts, sha256(memoryview(output)[4 * starts[0] : cursor]).hexdigest()


def ns(sample):
    return (sample * NS + RATE - 1) // RATE


def grid(first, last, phase, period):
    start = phase - (phase - first) // period * period
    return range(start, last + 1, period)


def capture(panel, row):
    mic, speaker, order = configuration(panel, row.key)
    prepared = clips(panel, row)
    with ExitStack() as stack:
        lanes = {
            name: stack.enter_context(Session(row.tokens["pieces"], prepared, wake=name.startswith("wake")))
            for name in order
        }
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="offline-callbacks") as pool:
            cancel = Event()
            try:
                raw = pool.submit(pace, row, lanes, prepared, mic, speaker, cancel).result(timeout=10)
            finally:
                cancel.set()
    for session in lanes.values():
        report = session.result.result()
        if (
            [e["type"] for e in report["events"]] != ["endpoint"]
            or report["history"][-1]["text"] != " ".join(text for text, _ in prepared)
            or len(session.timestamps) != len(prepared)
        ):
            raise ValueError("Conversation deviated from confirmed text")
    return raw


def pace(row, lanes, prepared, mic, speaker, cancel):
    ready = [math.ceil(b.time * RATE) for b in row.blocks]
    first = ready[0] - 2 * TICK
    word = row.metrics["content_word_ms"] or row.metrics["content_phrase_ms"]
    stop = max(ready[-1], math.ceil(word * MS)) + 4 * TICK
    if first < 0 or stop - first > 8 * RATE:
        raise ValueError("Outside the bounded callback horizon")
    inputs = grid(first, stop, mic, TICK)
    outputs = {k: grid(first, stop, speaker, PERIOD[k]) for k in lanes}
    events = [(s, 0, i) for i, s in enumerate(inputs)]
    events.extend((s, 1, i) for i, s in enumerate(ready))
    events.extend((s, 2, i) for i, s in enumerate(sorted(set().union(*outputs.values()))))
    events.sort()
    timeline = {k: {"mic": [], "released": [], "callbacks": []} for k in lanes}
    audio = {k: bytearray() for k in lanes}
    order = list(lanes)
    epoch = perf_counter_ns() - ns(first)
    for sample, action, i in events:
        deadline = epoch + ns(sample)
        remaining = deadline - perf_counter_ns()
        if cancel.is_set() or remaining > 0 and cancel.wait(remaining / NS):
            raise InterruptedError("Callback replay stopped")
        for name in order:
            session = lanes[name]
            log = timeline[name]
            if action == 0:
                log["mic"].append(perf_counter_ns() - epoch)
                session.source.feed()
            elif action == 1:
                log["released"].append(perf_counter_ns() - epoch)
                session.release(i)
            elif sample in outputs[name]:
                log["callbacks"].append(perf_counter_ns() - epoch)
                audio[name].extend(memoryview(session.source.pull(PERIOD[name])).cast("B"))
        order.append(order.pop(0))
    for name, session in lanes.items():
        if len(session.timestamps) != len(prepared):
            raise TimeoutError("Unpublished speech past measured horizon")
        ticks = math.ceil(sum(b.samples for b in row.blocks) / PERIOD[name]) + 1
        for _ in range(ticks):
            if not session.player.active:
                break
            audio[name].extend(memoryview(session.source.pull(PERIOD[name])).cast("B"))
        starts, signature = positions(audio[name], prepared)
        offset = outputs[name].start
        timeline[name].update(
            starts=[s + offset for s in starts],
            entered=[t - epoch for t in session.timestamps],
            playback=signature,
        )
    return {"id": row.key, "first": first, "stop": stop, "lanes": timeline}


def observed(panel, row, raw):
    if raw["id"] != row.key or set(raw["lanes"]) != set(PERIOD):
        raise ValueError("Unpaired raw record")
    mic, speaker, _ = configuration(panel, row.key)
    prepared = clips(panel, row)
    word = target_word(row)
    onset = round(row.metrics["onset_ms"] * MS) - time_blocks(row.blocks)[0][0]
    result = {}
    for name, data in raw["lanes"].items():
        period = PERIOD[name]
        inputs = grid(raw["first"], raw["stop"], mic, TICK)
        outputs = grid(raw["first"], raw["stop"], speaker, period)
        calls = data["callbacks"]
        lag = [a - ns(s) for a, s in zip(calls, outputs, strict=True)]
        mic_lag = [a - ns(s) for a, s in zip(data["mic"], inputs, strict=True)]
        if min([*lag, *mic_lag]) < 0 or sorted(calls) != calls or sorted(data["mic"]) != data["mic"]:
            raise ValueError("Unexpected early or reversed callback")
        starts = data["starts"]
        if starts[0] not in outputs:
            raise ValueError("Unpaced first release")
        stream = sha256()
        gaps = []
        cursor = starts[0]
        for (text, pcm), b, begin, put, entered in zip(
            prepared, row.blocks, starts, data["released"], data["entered"], strict=True
        ):
            if not ns(math.ceil(b.time * RATE)) <= put <= entered or ns(begin) < ns(math.ceil(b.time * RATE)):
                raise ValueError("Unconfirmed or early publication")
            gap = begin - cursor
            if not 0 <= gap <= RATE or gap and (begin - outputs.start) % period:
                raise ValueError("Playback lost a block boundary")
            stream.update(bytes(4 * gap))
            stream.update(memoryview(pcm))
            cursor = begin + len(pcm)
            gaps.append(gap)
        if stream.hexdigest() != data["playback"]:
            raise ValueError("Unexpected post-start audio")
        item = {
            "handoff_us": round((data["entered"][0] - data["released"][0]) / 1000),
            "playback": stream.hexdigest(),
            "gaps": gaps[1:],
            "starts": starts,
            "calls": len(calls),
            "late": sum(t >= ns(period) for t in lag),
            "max_lag_us": round(max(lag) / 1000),
            "max_input_lag_us": round(max(mic_lag) / 1000),
            "onset_sample": starts[0] + onset,
        }
        if word is not None:
            block, offset = word
            sample = starts[block] + offset
            pos, within = divmod(sample - outputs.start, period)
            if pos < 0 or pos >= len(calls) or calls[pos] < data["released"][block]:
                raise ValueError("Content anchor was not served in the timed window")
            item.update(
                sample=sample,
                callback_us=round(calls[pos] / 1000),
                word_us=round((calls[pos] + ns(within)) / 1000),
            )
        result[name] = item
    return result
