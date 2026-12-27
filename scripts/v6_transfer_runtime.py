import argparse
import json
import time
from pathlib import Path

import numpy as np


def changes(a, b):
    from scipy.special import softmax

    if (
        a.shape != b.shape
        or a.ndim != 2
        or not a.size
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incomplete matching predictions")
    drift = np.abs(
        softmax(a.astype(np.float64), axis=1) - softmax(b.astype(np.float64), axis=1)
    )
    changed = a.argmax(1) != b.argmax(1)
    return {
        "changed": int(changed.sum()),
        "argmax_agreement": float((~changed).mean()),
        "worst_probability_error": float(drift.max()),
        "mean_probability_error": float(drift.mean()),
    }


def quantiles(values):
    times = np.asarray(values)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or min(times) < 0
    ):
        raise ValueError("Invalid playback timing")
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(times, [50, 95, 99, 100]).tolist(),
            strict=True,
        )
    )


def tick_report(times, ends, lengths):
    if sum(lengths) != len(times) or len(ends) != len(lengths) or min(lengths) < 1:
        raise ValueError("Dropped ticks")
    return {
        "ticks": len(times),
        "files": len(ends),
        "misses_80ms": int(np.sum(np.asarray(times) > 80)),
        "tick_ms": quantiles(times),
        "readout_ms": quantiles(ends),
        "rtf": float((sum(times) + sum(ends)) / (80 * len(times))),
    }


def replay(model, rows):
    import torch
    from train_causal_v4 import _load_audio_16k

    times, ends, lengths = [], [], []
    actor, calibrated = [], []
    with torch.inference_mode():
        for k, row in enumerate(rows, 1):
            audio = _load_audio_16k(Path(row["path"]))
            n = row["n_ticks"]
            if len(audio) // 1280 != n:
                raise ValueError("Audio and feature clocks disagree")
            lengths.append(n)
            stream = model.stream()
            for piece in audio[: n * 1280].reshape(n, 1280):
                start = time.perf_counter_ns()
                stream.push(piece)
                times.append((time.perf_counter_ns() - start) / 1e6)
            start = time.perf_counter_ns()
            probability = list(stream.predict(n)["probs"].values())
            ends.append((time.perf_counter_ns() - start) / 1e6)
            hidden = torch.cat(stream.segments, dim=1)
            if hidden.shape[1] != n:
                raise ValueError("Hidden tick count drift")
            pool = model.model.pool(hidden, torch.ones((1, n), dtype=torch.bool))
            actor.append(model.model.head(pool)[0].numpy())
            values = np.asarray(probability, dtype=np.float64)
            if not np.isclose(sum(values), 1.0) or not np.all(values > 0):
                raise ValueError("Invalid runtime probabilities")
            calibrated.append(np.log(values))
            if k % 200 == 0:
                print(
                    "Streamed",
                    k,
                    len(times),
                    round(float(np.median(times)), 3),
                    flush=True,
                )
    return (np.stack(actor), np.stack(calibrated)), tick_report(times, ends, lengths)


def artifact_digests(root):
    from scripts.v6_cache import digest

    paths = [
        "graph/ticks.onnx",
        "graph/readout.pt",
        "graph/verification.json",
        "int8.npz",
        "test.json",
    ]
    return {path: digest(root / path) for path in paths}


def verify_identity(root, name, report, source, lengths):
    if (
        report["name"] != name
        or report["files"] != artifact_digests(root)
        or any(report[k] != source[k] for k in ("source", "rows"))
        or report["runtime"]["ticks"] != sum(lengths)
        or report["runtime"]["files"] != len(lengths)
    ):
        raise ValueError("Mismatched graph, predictions or audio clock")


def compile_report(expanded):
    from scripts import v6_transfer_score as score

    rows = score.cohort()[0]
    lengths = [row["n_ticks"] for row in rows]
    names = ["guided_medium232", "scale232", "joint"]
    contrasts = [("joint", "scale232"), ("joint", "guided_medium232")]
    if expanded:
        names.extend(("continued", "wide"))
        contrasts.extend(
            (("wide", "continued"), ("wide", "joint"), ("continued", "joint"))
        )
    outputs = {}
    reports = {}
    for name in names:
        root = score.WORK / name
        source, ref = score.observations(name, rows)
        report = json.loads((root / "runtime.json").read_bytes())
        verify_identity(root, name, report, source, lengths)
        if report["code"] != score.digest(Path(__file__)):
            raise ValueError("Different replay code")
        with np.load(root / "int8.npz", allow_pickle=False) as raw:
            predictions = raw["actor"], raw["live"]
        for k, a, b in zip(("actor", "listener"), ref, predictions, strict=True):
            if changes(a, b) != report["drift"][k]:
                raise ValueError("Changed accuracy drift")
        if (
            score.raw_and_live(rows, predictions) != report["absolute"]
            or score.raw_and_live(rows, predictions, ref)
            != report["stream_minus_cached_float"]
        ):
            raise ValueError("Changed waveform report")
        outputs[name] = predictions
        reports[name] = report
        print(
            name,
            report["runtime"]["tick_ms"],
            report["absolute"]["listener"]["mean"],
            report["drift"]["listener"]["argmax_agreement"],
            flush=True,
        )
    payload = {
        "scope": "repeated_actor_waveform_replay",
        "models": reports,
        "contrasts": {
            f"{a}_minus_{b}": score.raw_and_live(rows, outputs[a], outputs[b])
            for a, b in contrasts
        },
    }
    name = "runtime_wide" if expanded else "runtime_parent"
    (score.WORK / f"{name}.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


def run(name, test_count=None):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts import v6_transfer_score as score

    torch.set_num_threads(1)
    root = score.WORK / name
    graph = root / "graph"
    verification = graph / "verification.json"
    sizes = [(graph / file).stat().st_size for file in ("ticks.onnx", "readout.pt")]
    checked = json.loads(verification.read_bytes())
    if checked["bytes"] != sum(sizes) or checked["development_n"] != 32:
        raise ValueError("Missing development verification")
    rows = score.cohort()[0]
    original, ref = score.observations(name, rows)
    model = AffectRuntime.load(graph)
    if test_count is not None:
        rows = rows[:test_count]
        ref = tuple(x[:test_count] for x in ref)
    outputs, runtime = replay(model, rows)
    impact = {
        k: changes(a, b)
        for k, a, b in zip(("actor", "listener"), ref, outputs, strict=True)
    }
    print(name, runtime, impact, flush=True)
    if test_count is not None:
        return
    path = root / "int8.npz"
    np.savez(path, actor=outputs[0], live=outputs[1])
    summary = {
        "name": name,
        "source": original["source"],
        "rows": original["rows"],
        "code": score.digest(Path(__file__)),
        "files": artifact_digests(root),
        "development": checked,
        "bytes": sum(sizes),
        "runtime": runtime,
        "drift": impact,
        "absolute": score.raw_and_live(rows, outputs),
        "stream_minus_cached_float": score.raw_and_live(rows, outputs, ref),
    }
    (root / "runtime.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    if args.name in ("parents", "report"):
        compile_report(args.name == "report")
    else:
        run(args.name, args.smoke)
