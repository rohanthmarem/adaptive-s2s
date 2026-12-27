import argparse
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from scripts import v6_nv_archive as archive
else:
    import v6_nv_archive as archive


def fetch(base, path, expected, opener=urllib.request.urlopen):
    if path.exists():
        if (
            path.stat().st_size != expected["bytes"]
            or archive.sha(path) != expected["sha"]
        ):
            raise ValueError("Staged file checksum mismatch")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    total = expected["bytes"]
    last = 0
    for attempt in range(12):
        n = temp.stat().st_size if temp.exists() else 0
        if n > total:
            raise ValueError("Oversized partial response")
        if n == total:
            break
        headers = {"Accept-Encoding": "identity", "User-Agent": "adaptive-s2s/1.0"}
        if n:
            headers["Range"] = f"bytes={n}-"
        req = urllib.request.Request(
            base + "/" + path.name + "?download=true", headers=headers
        )
        try:
            with opener(req, timeout=30) as response:
                if response.status == 200:
                    n = 0
                elif (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {n}-{total - 1}/{total}"
                ):
                    raise ValueError("Bad range response")
                with temp.open("ab" if n else "wb") as output:
                    while block := response.read(2**21):
                        n += len(block)
                        if n > total:
                            raise ValueError("Too many archive bytes")
                        output.write(block)
                        if n - last >= 2**30:
                            print(path.name, n, total, flush=True)
                            last = n
        except (http.client.HTTPException, OSError) as exc:
            print(
                path.name,
                "retry",
                attempt + 1,
                n,
                type(exc).__name__,
                getattr(exc, "code", None),
                flush=True,
            )
            if attempt == 11:
                raise
            time.sleep(min(8, 2**attempt))
        if n == total and temp.is_file() and temp.stat().st_size == total:
            break
    if (
        not temp.is_file()
        or temp.stat().st_size != total
        or archive.sha(temp) != expected["sha"]
    ):
        raise ValueError("Incomplete or corrupt archive")
    temp.replace(path)


def validate(table, sizes):
    keys = archive.fields(table)
    if (
        len(keys) == 0
        or np.any(keys[1:] <= keys[:-1])
        or not np.isfinite(table["targets"]).all()
        or np.any(table["phase"] > 2)
        or table["targets"][table["phase"] == 2].any()
    ):
        raise ValueError("Invalid or unblinded samples")
    for i, name in enumerate(("train", "dev", "hold")):
        keep = table["phase"] == i
        if [int(keep.sum()), len(np.unique(table["show"][keep]))] != sizes[name]:
            raise ValueError("Unexpected split size")
    if np.any(
        (table["show"][1:] == table["show"][:-1])
        & (table["phase"][1:] != table["phase"][:-1])
    ):
        raise ValueError("Shared recording")


def audit_required(folder, cfg):
    plan = folder / "nv_width.json"
    if not plan.is_file():
        return False
    review = json.loads((folder / "nv_width_audio.json").read_bytes())
    if (
        review["base_sha256"] != archive.sha(plan)
        or review["expected_index_records"] != sum(n for n, _ in cfg["new"].values())
        or review["tolerance_s"] != archive.TOLERANCE
        or tuple(review["ledger"]) != archive.AUDITED.names
        or review["apply_to"] != json.loads(plan.read_bytes())["models"]
        or review["duration_action"]
        != "quarantine_full_show_before_duplicate_selection"
    ):
        raise ValueError("Changed duration audit protocol")
    return True


def missing_count(plan, config, counts):
    record = json.loads(plan.with_name("nv_width_inventory.json").read_bytes())
    if (
        record["base_sha256"] != archive.sha(plan)
        or record["index"] != config["blind_index"]
        or record["index_rows"] != sum(n for n, _ in config["new"].values())
        or record["action"]
        != "quarantine_all_recordings_with_absent_rows_before_duplicate_selection"
        or record["training_comparison"] != json.loads(plan.read_bytes())["models"]
        or counts != record["counts"]
        or counts.keys() != config["archives"].keys()
        or any(v["source"] != config["archives"][k]["sha"] for k, v in counts.items())
        or sum(r["kept"] for r in counts.values()) + record["missing_rows"]
        != record["index_rows"]
    ):
        raise ValueError("Archive coverage differs from the frozen inventory")
    return record["missing_rows"]


def convert_one(folder, name):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    cfg = json.loads((folder / "nv_extended.json").read_bytes())
    part = folder / "downloads" / name
    expected = cfg["archives"][name]
    index = folder / "expanded.npy"
    if archive.sha(index) != cfg["blind_index"]:
        raise ValueError("Unexpected data table")
    table = np.load(index, mmap_mode="r")
    fetch(cfg["source"], part, expected)
    store = folder / "packs"
    report = archive.convert(
        part,
        expected,
        table,
        store,
        extract_causal_frames,
        cfg["shard_clips"],
        audit_duration=audit_required(folder, cfg),
    )
    (store / (name + ".json")).write_text(json.dumps(report) + "\n")
    part.unlink()
    print(name, report["kept"], report["excluded"], flush=True)


def concurrency(free, sizes, cpus):
    reserve = 17 * 2**30
    for n in range(min(len(sizes), cpus), 0, -1):
        if free >= reserve + sum(sizes[:n]):
            return n
    raise ValueError("Not enough space to stage a single archive")


def run_worker(cmd, env, name):
    with subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as worker:
        for line in worker.stdout:
            print(name, line.rstrip(), flush=True)
        status = worker.wait()
    if status:
        raise subprocess.CalledProcessError(status, cmd)


def obtain(folder, config):
    paths = sorted(
        config["archives"],
        key=lambda name: config["archives"][name]["bytes"],
        reverse=True,
    )
    sizes = [config["archives"][key]["bytes"] for key in paths]
    free = shutil.disk_usage(folder).free
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    parallel = concurrency(free, sizes, cpus)
    print("Temporary storage", free, parallel, flush=True)
    env = os.environ | {
        k: "1"
        for k in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ]
    }
    env["CUDA_VISIBLE_DEVICES"] = ""

    def process(name):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--source",
            str(folder),
            "--archive",
            name,
        ]
        run_worker(cmd, env, name)
        result = json.loads((folder / "packs" / (name + ".json")).read_bytes())
        if (
            result["archive"] != name
            or result["source"] != config["archives"][name]["sha"]
        ):
            raise ValueError("Mismatched conversion receipt")
        return result

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        results = list(pool.map(process, paths))
    if audit_required(folder, config) and any(
        np.load(folder / "packs" / r["index"], mmap_mode="r", allow_pickle=False).dtype
        != archive.AUDITED
        for r in results
    ):
        raise ValueError("Missing checked sample counts")
    return results


def pack(
    folder,
    manifests,
    table,
    device,
    previous=None,
    ledger=None,
    *,
    cold_evaluation=False,
    expected_missing=0,
):
    import torch

    if __package__:
        from scripts.v6_nv_gpu import Clips
    else:
        from v6_nv_gpu import Clips

    view = archive.verify(
        folder, manifests, table, previous=previous, expected_missing=expected_missing
    )
    order = view["rows"]
    phase = table["phase"][order]
    if previous is not None:
        phase[~view["keep"]] = 3
        if ledger is not None:
            archive.publish(ledger, view["ledger"])
        print("PCM exclusions", view["audit"], flush=True)

    class PackedClips(Clips):
        def __init__(self, group):
            select = phase == group
            self.rows = order[select].copy()
            self.ticks = view["ticks"][select].astype(np.int64)
            self.groups = table["show"][self.rows].astype(np.int64)
            self.values = table["targets"][self.rows].copy()
            self.offsets = np.cumsum(np.r_[0, self.ticks[:-1]])
            location = "cpu" if cold_evaluation and group != 0 else device
            self.y = torch.from_numpy(self.values).to(location)
            self.labels = torch.from_numpy(self.groups).to(location)
            self.frames = torch.empty(
                (int(self.ticks.sum()), 4, 42), device=location, dtype=torch.float16
            )

        def batch(self, ids):
            tensors = super().batch(ids)
            if tensors[0].device.type == torch.device(device).type:
                return tensors
            return tuple(t.to(device) for t in tensors)

    parts = [PackedClips(k) for k in range(3)]
    pos = 0
    added = [0, 0, 0]
    for info in manifests:
        for shard in info["shards"]:
            stop = pos + shard["clips"]
            lanes = np.repeat(phase[pos:stop], view["ticks"][pos:stop])
            x = np.load(folder / shard["file"], mmap_mode="r")
            if not np.isfinite(x).all():
                raise ValueError("Invalid features in transfer")
            for group, part in enumerate(parts):
                block = torch.from_numpy(x[lanes == group])
                begin = added[group]
                part.frames[begin : begin + len(block)].copy_(block)
                added[group] += len(block)
            pos = stop
    if added != [len(p.frames) for p in parts] or pos != len(order):
        raise ValueError("Incomplete tensor transfer")
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    convert_one(args.source, args.archive)
