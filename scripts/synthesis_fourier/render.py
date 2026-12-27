from __future__ import annotations

import os
import resource
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from scripts.synthesis_margin import render
from scripts.synthesis_margin.cases import DEV
from scripts.synthesis_margin.graph import FEATURES

from .bundle import LIBRARY, Counters, clock, elapsed, threads
from .study import CLOCKS, NAMES, RULES, dispatch


def location(work, name):
    if name in ("direct", "candidate"):
        return work / name, "whole"
    if name not in ("accelerate", "fused", "whole"):
        raise ValueError("Unexpected synthesis condition")
    return work, name


def pack_stats(data):
    return dict(
        layers=len(data), packed_bytes=sum(x["bytes"] for x in data),
        **{key: sum(x["timing"]["preparation"][key] for x in data) for key in CLOCKS},
    )


def validate_pack(data, minimum):
    count = Counter(str(x["dilation"]) for x in data)
    size = RULES["hypothesis"]["additional_weight_bytes_including_direct_fallback"] // 12
    if count != RULES["hypothesis"]["dilations"] or any(
        row["bytes"] != (size if minimum[str(row["dilation"])] else 0) for row in data
    ):
        raise ValueError("Incorrect registered operator or setup coverage")


def block(work, output, job):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    directory, mode = location(work, job["arm"])
    initial = threads()
    begin = clock()
    voice = render.initialize(directory, mode)
    setup = elapsed(begin)
    loaded = threads()
    cases = DEV[job["group"]]
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = render.measure(voice, pool, cases[job["cold"]], launch=launch)
        warm = {}
        for index in job["positions"]:
            path = output / f"turn{index}.npz" if job["repeat"] == 0 else None
            warm[str(index)] = render.measure(voice, pool, cases[index], path)
        active = threads()
        pack = []
        if job["arm"] == "candidate":
            pack = Counters(directory / "bundles/margin" / LIBRARY).snapshot()
            validate_pack(pack, job["identity"]["thresholds"])
            if any(row["calls"] for row in pack):
                raise ValueError("Profiling contaminated a timed block")
    return dict(
        cold=cold, warm=warm, setup=setup, preparation=pack_stats(pack),
        threads=dict(before=initial, after_setup=loaded, with_pool=active),
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )


def measure_profile(work, job):
    os.environ["S2S_FOURIER_PROFILE"] = "1"
    directory, mode = location(work, job["arm"])
    begin = clock()
    voice = render.initialize(directory, mode)
    setup = elapsed(begin)
    counter = Counters(directory / "bundles/margin" / LIBRARY)
    initial = current = counter.snapshot()
    thresholds = job["thresholds"]
    validate_pack(initial, thresholds)
    calls = []
    player = voice.tts._load().sess.vocoder
    original = player.run

    def instrument(outputs, inputs, options):
        nonlocal current
        length = inputs[FEATURES].shape[-1] * 60 + 1
        begin = clock()
        result = original(outputs, inputs, options)
        runtime = elapsed(begin)
        after = counter.snapshot()
        rows = []
        for before, now in zip(current, after, strict=True):
            d = now["dilation"]
            fast = now["transformed"] - before["transformed"]
            if (now["calls"] - before["calls"] != 1 or now["samples"] - before["samples"] != length
                    or fast != int(dispatch(length, thresholds[str(d)]))):
                raise ValueError("Layer or fallback disagrees with forecast")
            rows.append(dict(
                layer=now["layer"], dilation=d, transformed=bool(fast),
                timing={name: {key: now["timing"][name][key] - before["timing"][name][key] for key in CLOCKS}
                        for name in NAMES[1:]},
            ))
        current = after
        calls.append(dict(length=length, layers=rows, runtime=runtime))
        return result

    hashes = {}
    player.run = instrument
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for group, trio in enumerate(DEV):
                for index, turn in enumerate(trio):
                    record = render.measure(voice, pool, turn)
                    hashes[f"{group}-{index}"] = record["audit"]["returned_sha256"]
    finally:
        player.run = original
    if len(calls) != 22 or len(current) != 12 or any(x["calls"] != 22 for x in current):
        raise ValueError("Incomplete real-layer profiling")
    return dict(setup=setup, packing=pack_stats(initial), kernels=current, calls=calls, hashes=hashes)


def interrupt(work, arm):
    directory, mode = location(work, arm)
    return render.cancel_probe(directory, mode)
