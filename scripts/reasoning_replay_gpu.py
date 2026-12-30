import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def watch(allocated, stop):
    now = time.time()
    if not (type(allocated) is type(stop) is int and allocated <= now < stop and stop - allocated <= 5311):
        raise ValueError("Outside P111 replay reservation")
    until = time.monotonic() + stop - now

    def alarm(*_):
        if time.time() >= stop or time.monotonic() >= until:
            raise TimeoutError("Replay deadline expired")
        if peak() > 5 * 1024**3:
            raise MemoryError("Replay CPU peak exceeded")

    alarm()
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)
    return alarm


def environment():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_OFFLINE="0")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)


def bind(root, source, job):
    def raw(path, sha):
        if path.resolve() != path or path.stat().st_size > 2**20:
            raise ValueError("Untrusted replay entry")
        packet = path.read_bytes()
        if hashlib.sha256(packet).hexdigest() != sha:
            raise ValueError("Changed replay entry")
        return packet

    packet = json.loads(raw(root / "source.json", source))
    if packet["job"] != job or packet["study"] != "replay":
        raise ValueError("Wrong replay job")
    alarm = watch(packet["allocated"], packet["stop"])
    for name in ("reasoning_replay_common.py", "reasoning_replay_gpu.py"):
        raw(root / name, packet["files"][name])
    sys.path.insert(0, str(root))
    import reasoning_replay_common as proof

    proof.require(Path(proof.__file__).resolve() == root / proof.COMMON
                  and Path(__file__).resolve() == root / proof.WORKER, "Unexpected replay modules")
    request = proof.read(root / "source.json", source)
    return proof, alarm, request


def configure(root, request, setup, cfg, proof, gpu):
    import transformers

    torch = gpu.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for module, name in (
        (gpu, "reasoning_softprefix_gpu.py"),
        (gpu.speech, "inkling_duplex/reasoning_softprefix.py"),
        (sys.modules[gpu.greedy_tokens.__module__], "inkling_duplex/acoustic_generation.py"),
        (gpu.audit, "v6_reply_reduction.py"),
    ):
        path = proof.checked(root / name, request["files"][name])
        proof.require(Path(module.__file__).resolve() == path, "Changed P97 import")
    device = torch.cuda.get_device_name()
    proof.require(gpu.FITS == proof.FITS and gpu.CONDITIONS == proof.ARMS and gpu.SOURCES == proof.CODE
                  and gpu.speech.PLAN_SHA == request["files"]["plan.json"] == setup["plan"]
                  and "T4" in device.split() and device == setup["device"] and torch.cuda.device_count() == 1
                  and torch.get_num_threads() == torch.get_num_interop_threads() == 1
                  and torch.are_deterministic_algorithms_enabled()
                  and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
                  and transformers.__version__ == cfg["model"]["transformers"] == setup["transformers"]
                  and str(torch.__version__) == setup["torch"], "Incompatible P97 replay runtime")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(proof.GPU / total)
    return {
        "torch": str(torch.__version__), "transformers": transformers.__version__, "device": device,
        "threads": torch.get_num_threads(), "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def reverse(gpu, proof, root, snapshot, cfg, request, setup, fits):
    out = root / "results"
    start = time.perf_counter()
    lm = gpu.frozen(snapshot, cfg["model"])
    test = gpu.load_data(root, "test", cfg)
    fixed = gpu.load_data(root, "fixed", cfg)
    reload_seconds = time.perf_counter() - start
    setup_seconds = time.time() - request["allocated"]
    workload = gpu.schedule(test, fixed)
    proof.require(workload == request["workload"], "Wrong replay workload")
    gpu.usage()
    proof.require(proof.forecast(workload, setup, False) < request["stop"] - time.time(),
                  "Insufficient time for the complete replay")
    details = gpu.evaluate(lm, test, fixed, fits["arms"], out, True)
    proof.require(tuple(details) == proof.ARMS[::-1], "Different condition schedule")
    body = gpu.audit.model_hash(lm)
    proof.require(body == setup["body"], "Replay changed language parameters")
    for arm, info in details.items():
        original = proof.checked(root / "p97" / f"{arm}_prediction.npz",
                                 request["files"][f"p97/{arm}_prediction.npz"])
        with gpu.np.load(original, allow_pickle=False) as a, gpu.np.load(
            out / f"{arm}_replay.npz", allow_pickle=False
        ) as b:
            left, right = dict(a), dict(b)
            proof.require(len(a.files) == len(left) and len(b.files) == len(right)
                          and gpu.parity(left, right) == info["score_max_abs"], "Replay archive differs")
            info.update(proof.exact_outputs(left, right))
    return {
        "setup_seconds": setup_seconds, "reload_seconds": reload_seconds,
        "body": setup["body"], "body_after": body, "workload": workload, "order": list(details),
        "operation": "reverse_only", "forward_calls": 0, "fit_calls": 0, "reverse_calls": 1, "replay": details,
    }


def worker(root, proof, request, source, alarm):
    cfg, setup, fits = proof.bundle(root, request)
    out = root / "results"
    proof.copy_evidence(root, out, request)
    import reasoning_softprefix_gpu as gpu
    from huggingface_hub import snapshot_download

    runtime = configure(root, request, setup, cfg, proof, gpu)
    model = cfg["model"]
    snapshot = Path(snapshot_download(model["repo"], revision=model["revision"], allow_patterns=list(model["files"]),
                                      token=False, max_workers=1))
    proof.checked(root / "source.json", source)
    proof.bundle(root, request)
    replay = reverse(gpu, proof, root, snapshot, cfg, request, setup, fits)
    proof.checked(root / "source.json", source)
    proof.bundle(root, request)
    receipts = proof.outputs(out, proof.RESULTS)
    proof.require(all(receipts[k] == request["files"]["p97/" + k] for k in proof.COPIES),
                  "Changed first-pass evidence")
    detail = runtime | replay | gpu.usage() | {
        "job": request["job"], "study": "P111", "source": source, "plan": proof.PLAN_SHA,
        "origin": request["origin"], "fresh_process": True, "wall_seconds": time.time() - request["allocated"],
        "outputs": receipts,
    }
    proof.validate_worker(detail, request, source, setup)
    alarm()
    proof.write(out / "worker.json", detail)
    alarm()


def isolated(command):
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    try:
        pid, status, resources = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if pid != child.pid or child.returncode != 0:
            raise RuntimeError("Fresh replay process did not complete")
        return resources.ru_maxrss * 1024
    finally:
        if child.returncode is None:
            child.kill()
            child.wait(timeout=5)


def supervise(root, proof, request, source, alarm):
    _, setup, _ = proof.bundle(root, request)
    out = root / "results"
    out.mkdir(exist_ok=True)
    proof.require(out.resolve() == out and not any(out.iterdir()), "Occupied replay return")
    command = [
        sys.executable, "-B", "-u", str(root / proof.WORKER), "--source", source,
        "--job", request["job"], "--study", proof.STUDY, "--parent", str(os.getpid()),
    ]
    child_peak = isolated(command)
    alarm()
    proof.checked(root / "source.json", source)
    proof.bundle(root, request)
    outputs = proof.outputs(out, proof.WORKER_OUTPUTS)
    child = proof.read(out / "worker.json", outputs["worker.json"])
    receipt = {
        "study": "P111", "job": request["job"], "source": source, "outputs": outputs,
        "child_exit": 0, "child_peak_cpu_bytes": child_peak, "controller_peak_cpu_bytes": peak(),
        "wall_seconds": time.time() - request["allocated"],
        "original_protocol_completed": False, "original_peak_verified": False,
    }
    proof.validate_completion(receipt, child, request, source, setup)
    alarm()
    proof.write(out / "complete.json", receipt)
    alarm()
    print("P111 reverse replay verified", request["job"], round(receipt["wall_seconds"], 3), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--source", required=True)
    cli.add_argument("--study", required=True, choices=("replay",))
    cli.add_argument("--parent", type=int)
    args = cli.parse_args()
    root = Path("/content")
    environment()
    proof, alarm, request = bind(root, args.source, args.job)
    try:
        if args.parent is None:
            supervise(root, proof, request, args.source, alarm)
        else:
            proof.require(args.parent == os.getppid() and args.parent != os.getpid(), "Missing replay supervisor")
            worker(root, proof, request, args.source, alarm)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
