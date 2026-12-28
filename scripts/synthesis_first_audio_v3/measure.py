from __future__ import annotations

import hashlib
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

import numpy as np

from adaptive_s2s.tts import _active_run
from inkling_duplex.speech import KokoroOnnxVoice
from inkling_duplex.synthesis_fourier import FourierKokoroTTS
from inkling_duplex.synthesis_head import trim_leading_quiet

from .protocol import BLOCK, BUNDLE, CASES, RATE, fingerprint, pairs
from .publication import Delivery, Owner, gap, parts, valid


def signal_hash(pcm):
    if not valid(pcm):
        raise ValueError("Invalid signal")
    return fingerprint(pcm.tobytes())


def onset(pcm):
    frame = RATE // 100
    blocks = np.pad(pcm, (0, -len(pcm) % frame)).reshape(-1, frame)
    active = np.flatnonzero(np.mean(blocks ** 2, axis=1) > 10 ** -4.5)
    if not active.size:
        raise ValueError("No speech above the frozen RMS threshold")
    return int(active[0]) * frame


def feed_hash(inputs, speed):
    if not np.array_equal(inputs["speed"], np.array([speed], dtype=inputs["speed"].dtype)):
        raise ValueError("Uncalibrated speed")
    digest = hashlib.sha256()
    for name, data in sorted(inputs.items()):
        digest.update(f"{name} {data.dtype} {data.shape}".encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


class Capture:
    def __init__(self, model):
        self.model = model
        self.create = model.create
        self.run = model.sess.run
        self.calls = []
        self.graph = []

    def invoke(self, sentence, **kwargs):
        audio, sr = self.create(sentence, **kwargs)
        self.calls.append((perf_counter_ns(), sentence, kwargs, audio, sr))
        return audio, sr

    def observe(self, outputs, inputs, *args, **kwargs):
        result = self.run(outputs, inputs, *args, **kwargs)
        self.graph.append((_active_run.get(), inputs, result[0]))
        return result

    def __enter__(self):
        self.model.create = self.invoke
        self.model.sess.run = self.observe
        return self

    def __exit__(self, *args):
        self.model.create = self.create
        self.model.sess.run = self.run


def cross(owner, key, expected, boundaries):
    output = np.empty_like(expected)
    cursor = 0
    for boundary in boundaries:
        if not cursor < boundary < len(expected):
            raise ValueError("Unordered boundary")
        until = boundary - 1
        while cursor < until:
            take = min(BLOCK, until - cursor)
            output[cursor:cursor + take] = owner.pull(key, take)
            cursor += take
        output[cursor:cursor + 2] = owner.pull(key, 2)
        cursor += 2
    while cursor < len(output):
        take = min(BLOCK, len(output) - cursor)
        output[cursor:cursor + take] = owner.pull(key, take)
        cursor += take
    extra = owner.pull(key, BLOCK)
    if owner.player.active or np.any(extra):
        raise ValueError("Playback continued after the last sample")
    return output


def audit(voice, delivery, trace, speed):
    texts = parts(delivery.phrase)
    owner = delivery.owner
    key = delivery.key
    signatures, created = [], []
    run = trace.graph[0][0]
    if run is None or run.terminate:
        raise ValueError("The synthesis run is missing or cancelled")
    for expected, call, event in zip(texts, trace.calls, trace.graph, strict=True):
        _, sentence, kwargs, samples, sr = call
        options, feed, raw = event
        if (options is not run or sentence != expected or sr != RATE
                or kwargs != dict(voice=voice.voice, speed=speed, lang="en-us")):
            raise ValueError("Changed synthesis inputs")
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        signatures.append(dict(input=feed_hash(feed, speed), raw=signal_hash(raw), raw_n=len(raw),
                               created=signal_hash(pcm), created_n=len(pcm)))
        created.append(pcm)
    pause = gap(voice) if len(texts) == 2 else np.empty(0, dtype=np.float32)
    raw = created[0] if len(texts) == 1 else np.concatenate((created[0], pause, created[1]))
    expected = trim_leading_quiet(delivery.phrase, raw) if delivery.trim else raw
    head_cut = len(raw) - len(expected)
    prefix = len(created[0]) - head_cut
    boundaries = [prefix, prefix + len(pause)] if len(pause) else []
    output = cross(owner, key, expected, boundaries)
    if not owner.done or owner.failed or any(e.wall < owner.allowed for e in owner.sent):
        raise ValueError("Unauthorized or incomplete publication")
    if [e.packet.sequence for e in owner.sent] != list(range(3 if delivery.early else 1)):
        raise ValueError("Out-of-order publication")
    if delivery.early and [len(e.packet.audio) for e in owner.sent] != [prefix, len(pause), len(created[1])]:
        raise ValueError("Changed prefix or pause")
    history = owner.player.spoken_text()
    first = onset(output)
    return dict(
        calls=signatures, engine_speed=speed, untrimmed=signal_hash(raw), expected=signal_hash(expected),
        played=signal_hash(output), prefix=signal_hash(output[:prefix]), onset_sample=first, samples=len(output),
        prefix_samples=prefix, pause_samples=len(pause), trimmed_samples=head_cut, crossings=len(boundaries),
        same_prefix=expected[:prefix].tobytes() == output[:prefix].tobytes(),
        same_pause=output[prefix:prefix + len(pause)].tobytes() == pause.tobytes(),
        same_history=history == delivery.phrase, same_pcm=expected.tobytes() == output.tobytes(),
    )


def measure(voice, pool, index, arm, pair, trim, launch=None):
    _, speaker, target, phrase, _ = CASES[index]
    voice.voice = speaker
    model = voice.tts._load()
    if voice.tts.backend != "fourier" or voice.tts.fallback_reason or voice.tts.cpu_threads != 4:
        raise RuntimeError("Only the installed Fourier path is permitted")
    owner = Owner((index, pair, phrase))
    delivery = Delivery(voice, pool, arm, phrase, SimpleNamespace(speed=target), trim, owner)
    with Capture(model) as trace:
        cpu = process_time_ns()
        owner.authorize(owner.key)
        begin = owner.allowed
        delivery.run()
        done = perf_counter_ns()
        used = process_time_ns() - cpu
    speed = voice.tts.engine_speed(target, speaker)
    audio = audit(voice, delivery, trace, speed)

    def elapsed(t):
        return (t - begin) / 1e6

    first, last = owner.sent[0], owner.sent[-1]
    onset_ms = audio["onset_sample"] * 1000 / RATE
    timing = dict(
        first_call_ms=elapsed(trace.calls[0][0]), both_calls_ms=elapsed(trace.calls[-1][0]),
        publish_ms=elapsed(first.wall), first_cpu_ms=(first.cpu - cpu) / 1e6,
        audible_proxy_ms=elapsed(first.wall) + onset_ms,
        complete_ms=elapsed(last.wall), full_ms=elapsed(done), cpu_ms=used / 1e6,
        suffix_ms=elapsed(trace.calls[-1][0]) - elapsed(trace.calls[0][0]),
        packets_ms=[elapsed(e.wall) for e in owner.sent],
    )
    if launch is not None:
        timing.update(launch_publish_ms=(first.wall - launch) / 1e6,
                      launch_audible_proxy_ms=(first.wall - launch) / 1e6 + onset_ms,
                      launch_complete_ms=(last.wall - launch) / 1e6,
                      launch_full_ms=(done - launch) / 1e6, launch_cpu_ms=(used + cpu) / 1e6)
    return dict(case=index, pair=pair, trim=trim, arm=arm, early=delivery.early, timing=timing, audio=audio,
                process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


def run(job):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    voice = KokoroOnnxVoice(cpu_bundle=BUNDLE, cpu_threads=4)
    if not isinstance(voice.tts, FourierKokoroTTS) or voice._contour:
        raise ValueError("Wrong synthesis bundle")
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = measure(voice, pool, job["case"], job["cold"], -1, False, launch)
        warm = [measure(voice, pool, job["case"], **row) for row in pairs()] if job["warm"] else []
    return dict(job=job, backend=voice.tts.backend, cold=cold, warm=warm)
