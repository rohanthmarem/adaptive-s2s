import json
from collections import Counter
from time import perf_counter_ns

import numpy as np
from reasoning_gap_adapter import GapAdapter
from reasoning_gap_callback import PACKETS, expected_hidden, stats
from reasoning_gap_data import (
    EXPERIMENT,
    checked,
    digest,
    require,
    script_hashes,
    write_json,
)
from reasoning_gap_features import read
from reasoning_gap_match import COSTS
from reasoning_gap_secondary import LOCK, frozen_rows
from reasoning_gap_study import frozen_output
from reasoning_gap_trigger import FIRST
from reasoning_gap_vad import audio, mono


def verify():
    rows, primary, _ = frozen_rows()
    totals = Counter()
    times = []
    for row, key in rows:
        meta = json.loads(row.file("inputs", ".json").read_bytes())["inputs"]
        checked(row.frames, meta["raw"])
        checked(row.file("vad", ".npy"), meta["vad"])
        raw = np.load(row.frames, mmap_mode="r", allow_pickle=False)
        p = np.load(row.file("vad", ".npy"), allow_pickle=False)
        states = expected_hidden(row, meta["gamma_int8"])
        with audio(row) as stream:
            pcm = mono(stream.readframes(PACKETS * 512), stream.getnchannels()).reshape(
                -1, 512
            )
        x = read(row, key, "stops", "limits")
        stops, limits = x["stops"], x["limits"]
        keep = stops + FIRST <= PACKETS
        decisions = frozen_output(row, key)
        for arm in ("gamma_int8", "gamma_int8_cue"):
            for target in COSTS:
                policy = GapAdapter(arm, target)
                waits = decisions[arm][:, primary[arm][target][1]]
                starts, delays, releases, cancel = [], [], [], []
                for i, packet in enumerate(pcm):
                    tick = policy.next_tick
                    hidden = None if tick is None else states[tick - 1]
                    frames = None if tick is None else raw[4 * tick - 4 : 4 * tick]
                    start = perf_counter_ns()
                    event = policy.push(
                        packet,
                        probability=float(p[i]),
                        frames=frames,
                        hidden=hidden,
                        tick=tick,
                    )
                    times.append(perf_counter_ns() - start)
                    if event.wait_ms is not None:
                        starts.append(event.voice_end_ms)
                        delays.append(event.wait_ms)
                    if event.release_ms is not None:
                        releases.append(event.release_ms)
                    if event.cancelled_ms is not None:
                        cancel.append(event.cancelled_ms)
                np.testing.assert_array_equal(starts, stops[keep] * 32)
                np.testing.assert_array_equal(delays, waits[keep] * 32)
                sent = (waits <= limits) & (stops + waits <= PACKETS)
                stopped = (waits > limits) & (stops + limits < PACKETS)
                np.testing.assert_array_equal(releases, (stops + waits)[sent] * 32)
                np.testing.assert_array_equal(cancel, (stops + waits)[stopped] * 32)
                totals.update(
                    decisions=len(starts),
                    releases=len(releases),
                    cancelled=len(cancel),
                    pending=int(policy.endpoint.pending is not None),
                )
    require(
        totals["decisions"]
        == sum(totals[key] for key in ("releases", "cancelled", "pending")),
        "Missing adapter outcome",
    )
    report = {
        "scripts": script_hashes("adapter", "adapter_check", "online"),
        "lock": digest(LOCK),
        "meetings": len(rows),
        "prefix_packets_per_meeting": PACKETS,
        "arms": ["gamma_int8", "gamma_int8_cue"],
        "targets": COSTS,
        "verified": dict(totals),
        "step_excluding_frontend_vad_and_encoder": stats(times),
    }
    write_json(EXPERIMENT / "gap_adapter.json", report)
    print(report, flush=True)
