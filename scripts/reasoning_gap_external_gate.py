import base64
import copy
import hashlib
from time import perf_counter_ns

import numpy as np
from reasoning_gap_adapter import GapAdapter
from reasoning_gap_callback import Overlap, load_graph
from reasoning_gap_data import ACTIONS, CACHE, checked, require
from reasoning_gap_external_audio import PACKET, TICK
from reasoning_gap_external_data import CONTROL, SPEC
from reasoning_gap_features import energy_errors, raw_features, vad_features
from reasoning_gap_model import WEIGHTS, blocks, choose, predict
from reasoning_gap_online import Endpoint
from reasoning_gap_trigger import FIRST, track
from reasoning_gap_vad import Silero, engine

PRICES = (18, 19)
ARMS = ("vad", "raw", "gamma")


def signal_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def decode_vad(value):
    return np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")


def schedule(stops, limits, waits):
    return [
        (stop + wait) * 32
        for stop, limit, wait in zip(stops, limits, waits, strict=True)
        if wait <= limit
    ]


def control_waits(events):
    result = {f"fixed_{ms}": [ms // 32] * len(events) for ms in CONTROL["fixed_ms"]}
    result["short"] = [31 if event.count < 32 else 19 for event in events]
    return result


def check_features(audio, raw, extract):
    full, _, _ = extract(audio[: len(raw) * 320])
    difference = np.abs(raw - full)
    maximum = float(difference.max(initial=0))
    half_diff = int((raw.astype(np.float16) != full.astype(np.float16)).sum())
    require(maximum < 2e-4, "Continuous and single-tick features disagree")
    positions = np.arange(2, len(raw) - 1)
    positions = positions[np.abs(raw[positions - 1, 32]) < 4]
    require(len(positions) > 0, "No valid acoustic frames")
    windows = np.lib.stride_tricks.sliding_window_view(audio, 1280)[::320]
    errors = energy_errors(
        windows[positions - 2],
        raw[positions - 1, 32].astype(float),
        raw[positions, 32].astype(float),
    )
    require(errors[:, 0].max() < 0.0001, "Raw frame energy shifted")
    return {
        "raw_frames": len(raw),
        "max_full_tick_difference": maximum,
        "fp16_full_tick_mismatches": half_diff,
        "compared_energy": len(positions),
        "aligned_energy_max": float(errors[:, 0].max()),
        "next_energy_errors_gt_0.004": int((errors[:, 1] > 0.004).sum()),
    }


def check_choices(events, activity, vad, raw, states, weights, waits):
    if not events:
        return
    ticks = np.array([event.tick for event in events])
    parts = {
        "vad": vad_features(vad, activity, events),
        "raw": raw_features(raw.astype(np.float16), ticks),
        "gamma_int8": states[ticks - 1],
    }
    for arm in ARMS:
        policy = "gamma_int8" if arm == "gamma" else arm
        name = "small" if arm == "gamma" else arm
        predictions = predict(blocks(parts, policy), weights[name])
        offline = choose(predictions, WEIGHTS[list(PRICES)])
        for j, price in enumerate(PRICES):
            np.testing.assert_array_equal(waits[f"{arm}_{price}"], offline[:, j])


class Gate:
    def __init__(self):
        import torch

        from adaptive_s2s.causal_prosody import extract_causal_frames

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.extract = extract_causal_frames
        self.vad = engine()
        self.graph = load_graph()
        self.templates = {}
        path = CACHE / "models.npz"
        checked(path, SPEC["pins"]["out/reasoning/gap/models.npz"])
        with np.load(path, allow_pickle=False) as models:
            self.weights = {k: models[k] for k in ("vad", "raw", "small")}
        for key, (target, price, weight) in CONTROL["prices"].items():
            gate = GapAdapter("gamma_int8", target)
            require(
                gate.endpoint.index == price
                and abs(float(WEIGHTS[price]) - weight) < 1e-10,
                "Changed AMI operating point",
            )
            self.templates[key] = gate
        require(
            tuple(a * 32 for a in ACTIONS) == tuple(CONTROL["fixed_ms"]),
            "Changed action grid",
        )

    def infer(self, audio, timing, audit=False):
        require(audio.ndim == 1 and len(audio) % PACKET == 0, "Partial audio frame")
        vad = Silero(self.vad)
        encoder = Overlap(self.graph)
        policies = copy.deepcopy(self.templates)
        controls = {
            f"{arm}_{price}": Endpoint(arm, price, self.weights)
            for arm in ("vad", "raw")
            for price in PRICES
        }
        controls["fixed_608"] = Endpoint("fixed", ACTIONS.index(19), {})
        packets = audio.reshape(-1, PACKET)
        ticks = len(audio) // TICK
        probabilities = np.empty(len(packets), "<f4")
        all_raw = np.empty((ticks * 4, 42), np.float32)
        states = np.empty((ticks, 320), np.float32)
        state = None
        waits = {k: [] for k in (*policies, *controls)}
        releases = {k: [] for k in waits}
        decisions = {k: [] for k in waits}

        for i, packet in enumerate(packets, start=1):
            at = perf_counter_ns()
            p = float(vad.push(packet)[0])
            vad_ns = perf_counter_ns() - at
            timing["silero"].append(vad_ns)
            probabilities[i - 1] = p
            raw = hidden = tick = None
            raw_ns = graph_ns = 0
            ready = i * PACKET // TICK
            if ready != encoder.count:
                tick = ready
                require(encoder.count + 1 == tick, "Missed acoustic tick")
                at = perf_counter_ns()
                features, _, state = self.extract(
                    audio[(tick - 1) * TICK : tick * TICK], state
                )
                raw = features.astype(np.float16)
                raw_ns = perf_counter_ns() - at
                timing["features"].append(raw_ns)
                at = perf_counter_ns()
                hidden = encoder.step(raw)
                graph_ns = perf_counter_ns() - at
                timing["encoder"].append(graph_ns)
                all_raw[4 * tick - 4 : 4 * tick] = features
                states[tick - 1] = hidden
            for name, adapter in policies.items():
                at = perf_counter_ns()
                update = adapter.push(
                    packet, probability=p, tick=tick, frames=raw, hidden=hidden
                )
                ns = perf_counter_ns() - at
                timing[name].append(ns)
                timing[name + "_total"].append(vad_ns + raw_ns + graph_ns + ns)
                require(update.time_ms == i * 32, "Gate timestamp drift")
                if update.wait_ms is not None:
                    decisions[name].append(i)
                    waits[name].append(update.wait_ms // 32)
                    timing[name + "_decision"].append(ns)
                if update.release_ms is not None:
                    releases[name].append(update.release_ms)
            for name, control in controls.items():
                packet_data = (raw, None) if tick and control.policy == "raw" else None
                at = perf_counter_ns()
                release = control.step(p, packet_data)
                ns = perf_counter_ns() - at
                timing[name + "_total"].append(
                    vad_ns + ns + (raw_ns if control.policy == "raw" else 0)
                )
                if control.last_choice is not None:
                    decisions[name].append(i)
                    waits[name].append(control.last_choice)
                if release is not None:
                    releases[name].append(release)

        events, limits, activity = track(probabilities.tolist())
        stops = [event.stop for event in events]
        require(ticks == encoder.count, "Wrong tick total")
        for name, choices in waits.items():
            require(
                decisions[name] == [s + FIRST for s in stops], f"Trigger drift {name}"
            )
            require(
                releases[name] == schedule(stops, limits, choices),
                f"Release drift {name}",
            )
        fixed = control_waits(events)
        require(waits["fixed_608"] == fixed["fixed_608"], "Fixed endpoint drift")
        waits.update(fixed)
        for name in waits.keys() - releases.keys():
            releases[name] = schedule(stops, limits, waits[name])
        check_choices(
            events, activity, probabilities, all_raw, states, self.weights, waits
        )
        trace = {
            "ticks": ticks,
            "packets": len(packets),
            "stops": stops,
            "limits": list(limits),
            "vad": base64.b64encode(probabilities.tobytes()).decode("ascii"),
            "waits": waits,
            "releases_ms": releases,
            "raw16": signal_hash(all_raw.astype(np.float16)),
            "states": signal_hash(states),
        }
        checks = {}
        if audit:
            checks = check_features(audio, all_raw, self.extract)
            batched = Silero(self.vad).push(audio)
            np.testing.assert_array_equal(batched, probabilities)
            checks["vad_matching_packets"] = len(probabilities)
        return trace, checks
