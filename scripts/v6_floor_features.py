import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_final import check

ROOT = Path("out/reasoning_floor")
FRAMES = Path("data/conversation/ami_scenario/causal")


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate windows")
    for r in rows:
        if set(r) != {
            "id",
            "split",
            "meeting",
            "start_frame",
            "end_frame",
        } or not re.fullmatch("[A-Za-z0-9_-]+", r["meeting"]):
            raise ValueError("Expected a label-free AMI window")
        start, end = r["start_frame"], r["end_frame"]
        if (
            type(start) != int
            or type(end) != int
            or start < 0
            or not 4 <= end - start <= 60
            or (end - start) % 4
        ):
            raise ValueError("Expected one through fifteen complete ticks")
    return rows


def blocks(directory, rows, batch):
    if batch < 1:
        raise ValueError("Bad batch size")
    last = None
    frames = None
    for offset in range(0, len(rows), batch):
        part = rows[offset : offset + batch]
        lengths = [(r["end_frame"] - r["start_frame"]) // 4 for r in part]
        x = np.zeros((len(part), 4 * max(lengths), 42), dtype=np.float32)
        for dst, r in zip(x, part, strict=True):
            if last != r["meeting"]:
                last = r["meeting"]
                frames = np.load(
                    directory / (last + ".npy"), allow_pickle=False, mmap_mode="r"
                )
                if (
                    frames.ndim != 2
                    or frames.shape[1] != 42
                    or frames.dtype != np.float16
                ):
                    raise ValueError("Invalid causal features")
            start, end = r["start_frame"], r["end_frame"]
            if end > len(frames):
                raise ValueError("Annotation beyond captured features")
            dst[: end - start] = frames[start:end]
        if not np.isfinite(x).all():
            raise ValueError("Invalid frame values")
        yield lengths, x


def export(manifest, prefix, expected, batch):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    if digest(manifest) != expected:
        raise ValueError("Unrecognized windows")
    rows = load(manifest)
    selected = check()
    checkpoint = selected["checkpoints"][selected["family"]]
    files = {r["meeting"] for r in rows}
    provenance = {m: digest(FRAMES / (m + ".npy")) for m in sorted(files)}
    torch.set_num_threads(1)
    runtime = AffectRuntime.load(Path(checkpoint["path"]))
    model = runtime.model.eval()
    width = model.cfg.width
    ticks = sum((r["end_frame"] - r["start_frame"]) // 4 for r in rows)
    temp = prefix.with_suffix(".partial.npy")
    target = prefix.with_suffix(".npy")
    written = 0
    started = 0
    with temp.open("wb") as fp, torch.inference_mode():
        np.lib.format.write_array_header_1_0(
            fp, {"descr": "<f2", "fortran_order": False, "shape": (ticks, width)}
        )
        for lengths, frames in blocks(FRAMES, rows, batch):
            inputs = torch.from_numpy(frames)
            z = model.encode(inputs)[0]
            if z.shape != (len(lengths), max(lengths), width):
                raise ValueError("Wrong encoder clock")
            pieces = [a[:k] for a, k in zip(z, lengths, strict=True)]
            values = torch.cat(pieces).numpy().astype("<f2")
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite tick")
            if started % 128 == 0:
                k = int(np.argmin(lengths))
                solo = model.encode(inputs[k : k + 1, : lengths[k] * 4])[0][0]
                torch.testing.assert_close(pieces[k], solo, rtol=2e-4, atol=2e-5)
            values.tofile(fp)
            written += len(values)
            started += 1
            if started % 100 == 0:
                print(written, ticks, flush=True)
    if written != ticks or np.load(temp, mmap_mode="r", allow_pickle=False).shape != (
        ticks,
        width,
    ):
        raise ValueError("Truncated feature export")
    info = {
        "windows_sha256": expected,
        "checkpoint_sha256": checkpoint["sha256"],
        "width": width,
        "ticks": ticks,
        "features_sha256": digest(temp),
        "rows": len(rows),
        "source_sha256": digest(Path(__file__)),
        "frame_archive_sha256": hashlib.sha256(
            json.dumps(provenance, sort_keys=True).encode()
        ).hexdigest(),
    }
    temp.replace(target)
    temp = prefix.with_suffix(".partial.json")
    temp.write_text(json.dumps(info, indent=2) + "\n")
    temp.replace(prefix.with_suffix(".json"))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sha256", required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "windows.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "guided")
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    export(args.manifest, args.out, args.sha256, args.batch)
