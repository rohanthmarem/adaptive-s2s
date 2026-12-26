import argparse
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts.run_v6_colab import MAX_PART, notebook_entry, verify_download
from scripts.v6_cache import digest
from scripts.v6_nv_index import DESIGN, ROOT, WORK

GROWTH = DESIGN.with_name("nv_growth.json")
SPEC = json.loads(GROWTH.read_bytes())


def data_sources(base, specs, identity):
    if set(specs) != {"train", "dev"}:
        raise ValueError("Unexpected upload phase")
    indices, files = {}, {}
    for phase in ("train", "dev"):
        folder = base / phase
        p = folder / "index.json"
        index = json.loads(p.read_bytes())
        stamp = specs[phase]
        records = index["shards"]
        if (index["phase"] != phase or index["inputs"]["index"] != identity or digest(p) != stamp["sha"]
                or len(records) != stamp["shards"] or sum(r["clips"] for r in records) != stamp["clips"]
                or sum(r["ticks"] for r in records) != stamp["ticks"]):
            raise ValueError("Unexpected partition fingerprint")
        indices[phase] = index
        for i, item in enumerate(records):
            name = f"{phase}_{i:03}.npz"
            path = folder / name
            if (item["name"] != name or digest(path) != item["sha"] or path.stat().st_size > MAX_PART):
                raise ValueError(f"Unexpected input shard {name}")
            files[name] = path
    return indices, files


def sources(arms):
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(SPEC["arms"]):
        raise ValueError("Unknown growth arm")
    if digest(DESIGN) != SPEC["inputs"]:
        raise ValueError("Protocol changed")
    specs = json.loads(DESIGN.with_name("nv_packages.json").read_bytes())
    identity = digest(DESIGN.with_name(SPEC["source"]))
    data, shards = data_sources(WORK / "packs", specs, identity)
    sources = {
        "adaptive_s2s/streaming_affect.py": ROOT / "src/adaptive_s2s/streaming_affect.py",
        "v6_nv_metrics.py": ROOT / "scripts/v6_nv_metrics.py",
        "v6_nv_model.py": ROOT / "scripts/v6_nv_model.py",
        "v6_nv_gpu.py": ROOT / "scripts/v6_nv_gpu.py",
        "nv_growth.json": GROWTH,
    }
    for base in sorted({SPEC["arms"][arm]["encoder"] for arm in arms}):
        if base == "acoustic_frames":
            continue
        if base == "v5":
            path = ROOT / "out/causal_prosody_v5_rank/student.pt"
            for module in ("causal_prosody", "delivery_model"):
                name = f"adaptive_s2s/{module}.py"
                sources[name] = ROOT / "src" / name
        else:
            path = WORK.parent / base / "pretrained.pt"
        if digest(path) != SPEC["initial"][base] or path.stat().st_size > MAX_PART:
            raise ValueError(f"Wrong initial weights for {base}")
        sources[base + ".pt"] = path
    return data, shards, sources


def run(temp, arms, preview):
    data, shards, common = sources(arms)
    job = uuid.uuid4().hex
    receipt = {"job": job, "arms": arms, "data": data, "files": {k: digest(p) for k, p in common.items()}}
    if preview:
        print(arms, {k: len(index["shards"]) for k, index in data.items()},
              round(sum(path.stat().st_size for path in (common | shards).values()) / 1e6, 1), "MB")
        return
    target = WORK / "studies" / job
    target.mkdir(parents=True)
    request = target / "request.json"
    request.write_text(json.dumps(receipt, indent=2) + "\n")
    entry = notebook_entry(temp, common["v6_nv_gpu.py"])
    command = ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "nv-" + job[:8]]
    files = {**common, "request.json": request, **shards}
    if "v5.pt" in common:
        command.extend(["--pip", "praat-parselmouth==0.4.7"])
    uploaded = {}
    for name, local in files.items():
        if "/" in name:
            full = temp / name
            full.parent.mkdir(exist_ok=True)
            shutil.copyfile(local, full)
            local, name = full.parent, full.parent.name
        uploaded[name] = local
    for name, local in uploaded.items():
        command.extend(["--upload", f"{local}:/content/{name}"])
    command.extend(["--download", f"/content/results:{target}", "--download-on-fail", "--timeout", "1800",
                    str(entry), "--", "--job", job, "--arms", *arms])
    env = os.environ | {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "120", "PYTHONUNBUFFERED": "1"}
    print("study", job, flush=True)
    subprocess.run(command, env=env, check=True)
    verify_download(target, job)
    for arm in arms:
        report = json.loads((target / (arm + ".json")).read_bytes())
        if report["request"] != digest(request) or report["reload_error"] > 1e-5:
            raise RuntimeError("Mismatched checkpoint validation")
    print("verified", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(SPEC["arms"]), choices=list(SPEC["arms"]))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder), args.arms, args.preview)
