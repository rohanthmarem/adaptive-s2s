import json
import platform
import subprocess
from collections import Counter, defaultdict
from importlib.metadata import version

from reasoning_gap_data import ROOT, digest, fingerprint, manifest, require, write_json
from reasoning_gap_external_clock import audit_clock
from reasoning_gap_external_data import (
    AUDIT,
    CACHE,
    COUNTS,
    LOCK,
    PIN,
    committed,
    inventory,
    verify,
    verify_fdb,
)

KINDS = ("gate", "smart")


def provenance():
    files = [
        ROOT / "scripts" / f"reasoning_gap_external_{name}.py"
        for name in ("audio", "clock", "data", "gate", "smart", "run", "store")
    ]
    return {
        "plan": PIN,
        "input": digest(AUDIT),
        "scripts": manifest(files),
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in (
                "numpy",
                "onnxruntime",
                "torch",
                "transformers",
                "pyarrow",
                "praat-parselmouth",
            )
        },
    }


def check_scripts(record):
    subprocess.run(
        ["git", "diff", "--exit-code", "--quiet", "HEAD", "--", *record["scripts"]],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=5,
    )
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", *record["scripts"]],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=5,
    )


def path(kind, clip, run_hash, pilot=False):
    return (
        CACHE
        / run_hash
        / ("pilot" if pilot else "replay")
        / kind
        / (clip.key + ".json")
    )


def read(kind, clip, run_hash, pilot=False):
    item = json.loads(path(kind, clip, run_hash, pilot).read_bytes())
    require(
        (item["key"], item["pcm"], item["run"], item["kind"])
        == (clip.key, clip.sha256, run_hash, kind)
        and fingerprint(item["trace"]) == item["hash"],
        f"Changed {kind} prediction {clip.key}",
    )
    return item


def histogram(values):
    freq = Counter(x // 1000 for x in values)
    return {"total_ns": sum(values), "peak_ns": max(values), "us": sorted(freq.items())}


class Timing:
    def __init__(self):
        self.hist = defaultdict(Counter)
        self.sums = Counter()
        self.maxima = Counter()

    def add(self, histograms):
        for name, bins in histograms.items():
            self.sums[name] += bins["total_ns"]
            self.maxima[name] = max(self.maxima[name], bins["peak_ns"])
            self.hist[name].update(dict(bins["us"]))

    def stats(self):
        result = {}
        for name, hist in self.hist.items():
            size = sum(hist.values())
            if not size:
                continue
            cutoffs = {}
            seen = 0
            for value, count in sorted(hist.items()):
                seen += count
                for p in (50, 95, 99):
                    if seen * 100 >= p * size:
                        cutoffs.setdefault("p" + str(p) + "_us_floor", value)
            result[name] = cutoffs | {
                "n": size,
                "seconds": self.sums[name] / 1e9,
                "mean_ms": self.sums[name] / (size * 1e6),
                "peak_ms": self.maxima[name] / 1e6,
            }
        return result


def lock():
    verify()
    inputs = committed(AUDIT)
    require(inputs["fdb_integrity"] == verify_fdb(), "Changed FDB payloads")
    record = provenance()
    check_scripts(record)
    run = fingerprint(record)
    clips = inventory()
    pilot_evidence = defaultdict(dict)
    unique_audio = {}
    traces = {}
    timing = Timing()
    original_timing = Timing()
    counts = Counter()
    for clip in clips:
        clip.audio()
        gate, smart = (read(k, clip, run) for k in KINDS)
        require(smart["parent"] == gate["hash"], "Mismatched VAD source")
        hashes = [gate["hash"], smart["hash"]]
        require(
            unique_audio.setdefault(clip.sha256, hashes) == hashes,
            "Non-repeatable duplicate",
        )
        traces[clip.key] = hashes
        counts["packets"] += gate["trace"]["packets"]
        counts["original_packets"] += clip.samples * 16000 // clip.rate // 512
        counts["original_ticks"] += (
            (clip.samples * 16000 // clip.rate // 512) * 512 // 1280
        )
        counts["ticks"] += gate["trace"]["ticks"]
        counts["candidates"] += len(gate["trace"]["stops"])
        counts.update(audit_clock(clip, gate["trace"], smart["trace"]))
        for item in (gate, smart):
            timing.add(item["timing"])
            original_timing.add(item["original_timing"])
            if clip.pilot:
                pilot = read(item["kind"], clip, run, pilot=True)
                require(item["hash"] == pilot["hash"], "Non-repeatable pilot")
                pilot_evidence[clip.key][item["kind"]] = pilot["checks"]
    lockfile = {
        "provenance": record,
        "pipeline_hash": run,
        "counts": COUNTS,
        "unique_pcm": len(unique_audio),
        "trace_manifest_sha256": fingerprint(traces),
        "clocks": dict(counts),
        "timing_including_postroll": timing.stats(),
        "timing_original_only": original_timing.stats(),
        "pilot_reproduced": dict(pilot_evidence),
    }
    write_json(LOCK, lockfile)
    print(json.dumps({"counts": COUNTS, "clocks": dict(counts), "lock": digest(LOCK)}))


if __name__ == "__main__":
    lock()
