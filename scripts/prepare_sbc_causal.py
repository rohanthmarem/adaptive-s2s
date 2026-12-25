from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.causal_prosody import CausalAcousticState, extract_causal_frames
from adaptive_s2s.delivery_model import HOP, RATE, STEPS


def extract_sbc_causal(sbc_dir: Path = Path("data/conversation/sbc")) -> dict:
    manifest = json.loads((sbc_dir / "manifest.json").read_text())
    expected = {row["meeting"]: row for row in manifest}
    out_dir = sbc_dir / "causal"
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = {name for name in expected if not (out_dir / f"{name}.npy").is_file()}
    if not missing:
        print(f"All {len(expected)} SBC causal caches already exist in {out_dir}", flush=True)
        return {"cached": len(expected), "newly_extracted": 0}

    archive = sbc_dir / "SBCSAE.tar.gz"
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {archive}")

    extracted = 0
    started = time.perf_counter()
    with open_tar(archive, "r|gz", bufsize=524288) as files:
        for member in files:
            if not member.isfile():
                continue
            match = re.fullmatch(r"WAV/(SBC\d{3})\.wav", member.name, re.IGNORECASE)
            if not match:
                continue
            name = match[1].upper()
            if name not in missing:
                continue
            t0 = time.perf_counter()
            raw = files.extractfile(member).read()
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            mono = soxr.resample(audio.mean(axis=1), sr, RATE).astype(np.float32)

            state = CausalAcousticState()
            chunks = []
            block = RATE * 30
            rem = np.zeros(0, dtype=np.float32)
            for pos in range(0, len(mono), block):
                buf = np.concatenate([rem, mono[pos : pos + block]]) if len(rem) else mono[pos : pos + block]
                usable = (len(buf) // HOP) * HOP
                if usable:
                    feats, _, state = extract_causal_frames(buf[:usable], state)
                    chunks.append(feats.astype(np.float16))
                rem = buf[usable:]
            if len(rem):
                padded = np.pad(rem, (0, HOP - len(rem)))
                feats, _, state = extract_causal_frames(padded, state)
                chunks.append(feats.astype(np.float16))

            arr = np.concatenate(chunks, axis=0)
            target_frames = int(expected[name]["ticks"]) * STEPS
            if len(arr) < target_frames:
                arr = np.pad(arr, ((0, target_frames - len(arr)), (0, 0)), mode="edge")
            else:
                arr = arr[:target_frames]
            np.save(out_dir / f"{name}.npy", arr)
            extracted += 1
            missing.discard(name)
            print(f"cached causal {name} ({expected[name]['split']}): {arr.shape} in {time.perf_counter() - t0:.2f}s", flush=True)
            if not missing:
                break

    if missing:
        raise RuntimeError(f"Failed to find SBC audio for {sorted(missing)}")
    print(f"Done: extracted {extracted} SBC conversations in {time.perf_counter() - started:.1f}s", flush=True)
    return {"cached": len(expected), "newly_extracted": extracted}


if __name__ == "__main__":
    extract_sbc_causal()
