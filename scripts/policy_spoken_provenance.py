import argparse
import csv
import hashlib
import io
import json
import subprocess
import wave
from collections import defaultdict

from policy_spoken_data import (
    BASE, DATA, PANEL, PROTOCOL, REGIONS, SPLITS, acquire, read, recordings, write_new,
)

REVISION = "c49e9ebb5adb6a0afc560d31e2248fbcc7984a9d"
WAV = DATA / "original"
SOURCE = BASE / "sources.json"
TREES = {
    "dev-usa": "0682a5a418011ebff9625205790a2b19f86f21d1",
    "dev-kenya": "d92cd6866d2ebbbc7816c05914ce83f01f146732",
    "dev-ind_s": "944003c072883492fca76b8967ace4eb6c13d8f3",
    "test-usa": "8d5edc95a939a250ddd70cddbab36fe2ed549eb0",
    "test-kenya": "2c72a2ccff48d7f2288eb5ba8118aceb003c76eb",
    "test-ind_s": "80036e66605a9a8fe74deeada06a34282e531d0d",
}


def fetch(url, size):
    return subprocess.check_output(
        [
            "curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "4", "--max-time", "9", "--max-filesize", str(size),
            "--retry", "1", "--retry-max-time", "10", url,
        ],
        stdin=subprocess.DEVNULL,
    )


def original_files(panel):
    for split in SPLITS:
        for region in REGIONS:
            stem = f"{split}-{region}"
            sha = TREES[stem]
            cache = DATA / f"{stem}-tree.json"
            if not cache.exists():
                url = f"https://api.github.com/repos/ffaisal93/SD-QA/git/trees/{sha}"
                write_new(cache, json.loads(fetch(url, 750000)))
            tree = read(cache)
            if tree["truncated"] or tree["sha"] != sha:
                raise ValueError("Unexpected official SD-QA tree")
            blobs = {r["path"]: r for r in tree["tree"]}
            with (DATA / f"{stem}.csv").open() as handle:
                official = {r["example_id"]: r["audio_file"] for r in csv.DictReader(handle)}
            for q in panel:
                if q["split"] != split:
                    continue
                name = q["source_id"] + ".wav"
                path = f"{split}/eng/{region}/wav_eng/{name}"
                if official[q["source_id"]] != path:
                    raise ValueError("Speaker metadata points to a different WAV")
                yield f"{q['row']}/{region}", path, blobs[name]


def pcm_digest(payload):
    with wave.open(io.BytesIO(payload)) as stream:
        if stream.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        frames = stream.readframes(stream.getnframes())
        if not frames or len(frames) != stream.getnframes() * 2:
            raise ValueError("Truncated PCM")
        return hashlib.sha256(frames).hexdigest()


def original(panel, download):
    files = list(original_files(panel))
    if sum(row["size"] for _, _, row in files) != 21513006:
        raise ValueError("Unrecognized SD-QA waveform inventory")
    WAV.mkdir(exist_ok=True)
    manifest = {}
    for i, (key, path, row) in enumerate(files, 1):
        stored = WAV / (key.replace("/", "-") + ".wav")
        if not stored.exists() and download:
            url = f"https://raw.githubusercontent.com/ffaisal93/SD-QA/{REVISION}/{path}"
            payload = fetch(url, row["size"])
        else:
            payload = stored.read_bytes()
        blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if len(payload) != row["size"] or blob != row["sha"]:
            raise ValueError(f"Changed Git blob for {key}")
        manifest[key] = pcm_digest(payload)
        if not stored.exists():
            stored.write_bytes(payload)
        if download and i % 12 == 0:
            print("official WAVs", i, flush=True)
    return manifest


def compare(manifest, observed):
    if set(manifest) != set(observed):
        raise ValueError("Unmatched audio inventory")
    by_digest = defaultdict(list)
    for k, code in observed.items():
        by_digest[code].append(k)
    return {
        "same": sum(manifest[k] == observed[k] for k in manifest),
        "duplicates": [keys for keys in by_digest.values() if len(keys) > 1],
        "misassigned": {k: by_digest.get(v, []) for k, v in manifest.items() if observed[k] != v},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    acquire(DATA, read(PROTOCOL)["files"])
    panel = read(PANEL)["questions"]
    manifest = original(panel, args.download)
    evidence = {"revision": REVISION, "pcm16": manifest}
    if args.seal:
        if len(manifest) != 144 or len(set(manifest.values())) != 144:
            raise ValueError("Official recordings are missing or duplicated")
        write_new(SOURCE, evidence)
    if args.download or args.seal:
        return
    if read(SOURCE) != evidence:
        raise ValueError("Changed PCM identity")
    import pyarrow as pa

    pa.set_memory_pool(pa.system_memory_pool())
    observed = {k: pcm_digest(payload) for k, payload in recordings(panel)}
    comparison = compare(manifest, observed)
    print(comparison)
    if comparison["duplicates"] or comparison["misassigned"]:
        raise ValueError("The study waveform and reference mapping differ")


if __name__ == "__main__":
    main()
