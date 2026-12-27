import json
from collections import Counter
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from reasoning_gap_data import (
    CLOCK,
    CONTINUOUS,
    EXPERIMENT,
    ROOT,
    TICK,
    checked,
    digest,
    require,
    script_hashes,
    write_json,
)
from reasoning_gap_diagnostics import compact, indices
from reasoning_gap_features import DEPLOYED, read
from reasoning_gap_fit import MODELS
from reasoning_gap_match import BASELINE
from reasoning_gap_online import Endpoint
from reasoning_gap_secondary import (
    LOCK,
    SCORES,
    frozen_primary,
    frozen_rows,
    read_outputs,
    weights,
)
from reasoning_gap_study import committed
from reasoning_gap_trigger import FIRST
from reasoning_gap_vad import SIZE, Silero, audio, engine, mono

GRAPH = "out/encoder_v6/gamma232/ticks.onnx"
PACKETS = 2048
GATES = (
    "fixed",
    "vad",
    "raw",
    "gamma_int8",
    "gamma_int8_cue",
    "packed_gamma_int8",
    "packed_gamma_int8_cue",
)
COMPONENTS = ("vad_audio", "raw_tick", "graph", *GATES)


def load_graph():
    checked(ROOT / GRAPH, DEPLOYED["inputs"][GRAPH])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 4
    model = ort.InferenceSession(
        str(ROOT / GRAPH), sess_options=options, providers=["CPUExecutionProvider"]
    )
    require(
        model.get_providers() == ["CPUExecutionProvider"],
        "Unexpected execution provider",
    )
    return model


class Overlap:
    def __init__(self, model):
        self.model = model
        inputs = model.get_inputs()
        first = inputs[0]
        require(
            first.name == "frames" and first.shape == [1, 4, 42],
            "Expected one complete tick",
        )
        self.names = [item.name for item in inputs[1:]]
        self.initial = tuple(
            np.zeros(tuple(0 if k == "history" else k for k in item.shape), np.float32)
            for item in inputs[1:]
        )
        require(
            [x.name for x in model.get_outputs()]
            == ["hidden", *("new_" + key for key in self.names)],
            "Unexpected cache layout",
        )
        self.cold = self.initial
        self.warm = self.initial
        self.count = 0

    def encode(self, frames, state):
        feeds = dict(zip(self.names, state, strict=True), frames=frames)
        hidden, *update = self.model.run(None, feeds)
        return hidden, update

    def step(self, raw):
        require(raw.shape == (4, 42), "Incomplete acoustic tick")
        value = raw[None].astype(np.float32)
        hidden, self.cold = self.encode(value, self.cold)
        if self.count % 32 >= 16:
            _, self.warm = self.encode(value, self.warm)
        self.count += 1
        if self.count % 32 == 0:
            self.cold, self.warm = self.warm, self.initial
        return hidden.reshape(320)


def ticks_ready(packet):
    return packet * CLOCK // TICK


def expected_hidden(row, checksum):
    path = CONTINUOUS / "gamma_int8" / (row.meeting + ".npz")
    checked(path, checksum)
    with ZipFile(path) as source, source.open("hidden.npy") as data:
        require(np.lib.format.read_magic(data) == (1, 0), "Invalid state cache version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(data)
        require(
            shape == (row.ticks, 320) and not fortran and dtype == np.float32,
            "Invalid state cache",
        )
        return np.frombuffer(
            data.read(ticks_ready(PACKETS) * 320 * 4), np.float32
        ).reshape(-1, 320)


def agents(models, packed, index):
    return {
        name: Endpoint(
            name.removeprefix("packed_"),
            BASELINE if name == "fixed" else index,
            packed if name.startswith("packed_") else models,
        )
        for name in GATES
    }


def replay(row, vad, graph, gates, raw):
    stream = Silero(vad)
    encoder = Overlap(graph)
    traces = {name: ([], []) for name in gates}
    opportunities = np.zeros(PACKETS, bool)
    clocks = np.zeros((PACKETS, len(COMPONENTS)), np.int64)
    scores = np.empty(PACKETS, np.float32)
    states = np.empty((ticks_ready(PACKETS), 320), np.float32)
    with audio(row) as wav:
        channels = wav.getnchannels()
        for i in range(PACKETS):
            packet = wav.readframes(SIZE)
            started = perf_counter_ns()
            p = stream.push(mono(packet, channels)).item()
            clocks[i, 0] = perf_counter_ns() - started
            scores[i] = p
            tick = None
            for j, (name, gate) in enumerate(gates.items(), 3):
                if name == "raw":
                    began = perf_counter_ns()
                    n = ticks_ready(i + 1)
                    if n > encoder.count:
                        subset = raw[n * 4 - 4 : n * 4]
                        tick = (subset, None)
                    clocks[i, 1] = perf_counter_ns() - began
                if name == "gamma_int8" and tick is not None:
                    began = perf_counter_ns()
                    state = encoder.step(tick[0])
                    tick = (tick[0], state)
                    clocks[i, 2] = perf_counter_ns() - began
                    states[encoder.count - 1] = state
                began = perf_counter_ns()
                release = gate.step(p, tick)
                clocks[i, j] = perf_counter_ns() - began
                if gate.last_choice is not None:
                    opportunities[i] = True
                    traces[name][0].append(gate.last_choice)
                if release is not None:
                    traces[name][1].append(release)
    require(encoder.count == ticks_ready(PACKETS), "Missed graph tick")
    return clocks, scores, states, traces, opportunities


def compare_prefix(inputs, predictions, traces, index, events):
    first, more = predictions
    stops, limits = inputs["stops"], inputs["limits"]
    keep = stops + FIRST <= PACKETS
    np.testing.assert_array_equal(np.flatnonzero(events) + 1, stops[keep] + FIRST)
    emitted = {}
    for name, (chosen, releases) in traces.items():
        if name == "fixed":
            waits = first[name][:, BASELINE]
        elif name.startswith("packed_"):
            waits = more[name][:, 0]
        else:
            waits = first[name][:, index]
        np.testing.assert_array_equal(chosen, waits[keep])
        actual = (waits <= limits) & (stops + waits <= PACKETS)
        np.testing.assert_array_equal(releases, (stops[actual] + waits[actual]) * 32)
        emitted[name] = len(releases)
    return emitted


def stats(ns):
    ms = np.asarray(ns) / 1e6
    return {
        "n": len(ms),
        "mean_ms": float(ms.mean()),
        "p50_p95_p99_ms": np.quantile(ms, [0.5, 0.95, 0.99]).tolist(),
        "peak_ms": float(ms.max()),
        "over_32_ms": int((ms > 32).sum()),
    }


def costs(timing, triggers):
    columns = dict(zip(COMPONENTS, timing.T, strict=True))
    result = {}
    for name in GATES:
        series = columns["vad_audio"] + columns[name]
        if name not in ("vad", "fixed"):
            series += columns["raw_tick"]
        if "gamma" in name:
            series += columns["graph"]
        result[name] = {
            "sum_relevant": stats(series),
            "on_candidate": stats(series[triggers]),
            "gate_step": stats(columns[name]),
            "gate_candidate": stats(columns[name][triggers]),
        }
    separate = {key: stats(columns[key][columns[key] > 0]) for key in COMPONENTS[:3]}
    return {"components": separate, "policies": result}


def benchmark():
    require(committed(SCORES)["lock"] == digest(LOCK), "Missing held score")
    rows, primary, _ = frozen_rows()
    original = frozen_primary()
    models = weights(MODELS, original["training"]["weights"])
    packed, sizes = compact(models)
    column = indices(primary)[0]
    start = perf_counter_ns()
    detector = engine()
    middle = perf_counter_ns()
    graph = load_graph()
    finish = perf_counter_ns()
    timings, events = [], []
    counts = Counter()
    difference = 0.0
    for row, key in rows:
        meta = json.loads(row.file("inputs", ".json").read_bytes())["inputs"]
        checked(row.frames, meta["raw"])
        checked(row.file("vad", ".npy"), meta["vad"])
        frames = np.load(row.frames, mmap_mode="r", allow_pickle=False)
        probabilities = np.load(row.file("vad", ".npy"), allow_pickle=False)[:PACKETS]
        expected = expected_hidden(row, meta["gamma_int8"])
        stream = agents(models, packed, column)
        clocks, p, hidden, history, triggers = replay(
            row, detector, graph, stream, frames
        )
        np.testing.assert_array_equal(hidden, expected)
        np.testing.assert_allclose(p, probabilities, rtol=0, atol=1e-4)
        difference = max(difference, float(np.abs(p - probabilities).max()))
        inputs = read(row, key, "stops", "limits")
        counts.update(
            compare_prefix(inputs, read_outputs(row, key), history, column, triggers)
        )
        timings.append(clocks)
        events.append(triggers)
        if len(events) % 5 == 0:
            print(
                "callback",
                len(events),
                round((perf_counter_ns() - finish) / 1e9, 3),
                flush=True,
            )
    result = {
        "scripts": script_hashes("callback", "online", "vad", "diagnostics"),
        "lock": digest(LOCK),
        "graph": DEPLOYED["inputs"][GRAPH],
        "onnxruntime": ort.__version__,
        "cold_load_including_hash_ms": {
            "vad": (middle - start) / 1e6,
            "graph": (finish - middle) / 1e6,
        },
        "sessions": len(rows),
        "packets_per_session": PACKETS,
        "clock_ms": 32,
        "ticks_identical": ticks_ready(PACKETS) * len(rows),
        "vad_max_abs_error": difference,
        "primary_price_index": column,
        "identical_decisions_per_policy": int(np.sum(events)),
        "identical_releases": dict(counts),
        "packing_bytes": sizes,
        "excludes": [
            "PCM_read",
            "20ms_feature_extraction",
            "queueing",
            "decoder",
            "synthesis",
            "device_IO",
        ],
        "timing": "CPU_single_thread_instrumented_serial_per_packet_sum_no_warmup_exclusion",
        **costs(np.vstack(timings), np.concatenate(events)),
    }
    write_json(EXPERIMENT / "gap_callback.json", result)
    print(
        {k: v["sum_relevant"]["p50_p95_p99_ms"] for k, v in result["policies"].items()},
        flush=True,
    )
