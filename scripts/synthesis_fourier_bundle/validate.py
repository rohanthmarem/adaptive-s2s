from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = HERE / "validation.json"
SPEC = json.loads(PROTOCOL.read_text())
ARMS = SPEC["conditions"]
TEST = ROOT / "tests/test_synthesis_fourier_bundle.py"
HELD = ROOT / "experiments/synthesis/fourier/held.json"


def turns():
    from scripts.synthesis_margin.cases import Turn

    return [[Turn(voice, speed, tuple(phrases)) for voice, speed, phrases in trio] for trio in SPEC["input"]]


def schedule():
    for repeat in range(SPEC["design"]["repeats"]):
        pair, reverse = divmod(repeat, 2)
        groups = [(i + pair) % len(SPEC["input"]) for i in range(len(SPEC["input"]))]
        for group in groups[::-1] if reverse else groups:
            arms = [ARMS[(group + pair + j) % len(ARMS)] for j in (0, 1, 3, 2)]
            positions = [(group + pair + j) % 3 for j in range(3)]
            yield dict(group=group, repeat=repeat, arms=arms[::-1] if reverse else arms,
                       positions=positions[::-1] if reverse else positions, cold=(group + repeat + 1) % 3)


def jobs():
    for block in schedule():
        for arm in block["arms"]:
            yield f"{block['repeat']}-{block['group']}-{arm}", dict(kind="block", arm=arm, **block)
    for block in schedule():
        if block["repeat"] == 0:
            yield f"0-{block['group']}-fallback", dict(kind="block", arm="fallback", **block)
    for arm in SPEC["disruption"]["conditions"]:
        yield "interrupt-" + arm, dict(kind="interrupt", arm=arm)
    yield "outside", dict(kind="outside")


def outside(job):
    os.chdir(job.parent)
    sys.path.insert(0, str(ROOT / "src"))
    os.environ["INKLING_KOKORO_CPU"] = os.path.relpath(job.parents[2] / "moved package/fourier.json")
    from inkling_duplex.engine import synthesize_with_style
    from inkling_duplex.speech import KokoroOnnxVoice, PhraseSynthesis, Voice
    from inkling_duplex.synthesis_fourier import FourierKokoroTTS

    if Voice is not KokoroOnnxVoice:
        raise RuntimeError("The explicit CPU manifest did not select the ONNX voice")
    speaker, speed, phrases = SPEC["input"][0][0]
    voice = Voice(voice=speaker)
    if not isinstance(voice.tts, FourierKokoroTTS):
        raise RuntimeError("The explicit CPU manifest did not select Fourier")
    published = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = PhraseSynthesis(pool, lambda text: synthesize_with_style(voice, text, SimpleNamespace(speed=speed)),
                                 lambda text, samples: published.append((text, samples)), lambda: True, voice.cancel)
        stream.submit(phrases[0])
        stream.finish()
    (text, audio), = published
    if text != phrases[0] or voice.tts.backend != "fourier" or any(n.startswith("scripts.") for n in sys.modules):
        raise RuntimeError("The moved package depends on development files or used an unexpected backend")
    with (job.parent / "record.json").open("x") as stream:
        json.dump(dict(backend=voice.tts.backend, sha256=hashlib.sha256(audio.tobytes()).hexdigest()), stream)


def build_package(work):
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_fourier import FourierKokoroTTS
    from scripts.synthesis_fast.bundle import SOURCE, VOICE_PATH, digest
    from scripts.synthesis_margin.plan import STAGES

    from .__main__ import build

    if not isinstance(KokoroOnnxVoice(cpu_bundle=work / "fourier.json").tts, FourierKokoroTTS):
        raise RuntimeError("The production opt-in hook is missing")
    manifest = build(work / "assembled", stages=STAGES, accelerate=SOURCE, voices=VOICE_PATH)
    root = manifest.parent.rename(work / "moved package")
    reference = work / "bundles/margin"
    reference.mkdir(parents=True)
    for name in ("vocoder.onnx", "synthesis.dylib"):
        os.link(root / name, reference / name)
    return dict(manifest_sha256=digest(root / manifest.name), relocated=True)


@contextmanager
def inject_startup_failure(arm):
    if arm != "fallback":
        yield
        return
    from unittest.mock import patch

    import onnxruntime as ort

    original = ort.InferenceSession.__init__

    def fail_vocoder(session, path, *args, **kwargs):
        if Path(path).name == "vocoder.onnx":
            raise RuntimeError("Injected vocoder initialization failure")
        original(session, path, *args, **kwargs)

    with patch.object(ort.InferenceSession, "__init__", fail_vocoder):
        yield


def make_voice(work, arm):
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_fourier import MANIFEST, VOICES, FourierKokoroTTS
    from scripts.synthesis_margin.render import initialize

    package = work / "moved package"
    if arm == "accelerate":
        return KokoroOnnxVoice(cpu_threads=4, cpu_bundle=package / "accelerate", voices_path=package / VOICES)
    if arm == "reference":
        return initialize(work, "whole")
    if arm == "prepared":
        os.environ["INKLING_KOKORO_CPU"] = str(package / MANIFEST)
        voice = KokoroOnnxVoice(cpu_threads=4)
    else:
        voice = KokoroOnnxVoice(cpu_threads=4, cpu_bundle=package / MANIFEST)
    if not isinstance(voice.tts, FourierKokoroTTS):
        raise RuntimeError("Missing explicit bundle dispatch")
    return voice


def backend(voice, arm):
    if arm in ("accelerate", "reference"):
        return arm
    selected = voice.tts.backend
    if (selected != ("accelerate" if arm == "fallback" else "fourier")
            or bool(voice.tts.fallback_reason) != (arm == "fallback")):
        raise RuntimeError("Unexpected startup path")
    return selected


def measure(work, directory, job):
    from scripts.synthesis_margin.render import measure as render

    start = int(os.environ["SYNTHESIS_FAST_START_NS"])
    cases = turns()[job["group"]]
    arm = job["arm"]
    voice = make_voice(work, arm)
    before, cpu = perf_counter_ns(), process_time_ns()
    if arm == "prepared":
        voice.tts.prepare()
    ready, cpu_ready = perf_counter_ns(), process_time_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = render(voice, pool, cases[job["cold"]], launch=start)
        time = cold["timing"]
        time["interactive_ms"] = time["cold_ms"] - (ready - start) / 1e6
        time["interactive_cpu_ms"] = time["cold_cpu_ms"] - cpu_ready / 1e6
        warm = {}
        for position in job["positions"]:
            path = directory / f"turn{position}.npz" if job["repeat"] == 0 else None
            warm[str(position)] = render(voice, pool, cases[position], path)
    return dict(cold=cold, warm=warm, backend=backend(voice, arm),
                prepare_ms=(ready - before) / 1e6, prepare_cpu_ms=(cpu_ready - cpu) / 1e6)


def interrupt(work, arm):
    from contextlib import ExitStack
    from unittest.mock import patch

    from scripts.synthesis_fourier_holdout import render as probe
    from scripts.synthesis_margin import render

    spec = SPEC["disruption"]
    voice = make_voice(work, arm)
    fresh = voice.synthesize(spec["recovery"])
    if not fresh.size or spec["recovery"] != probe.RECOVERY:
        raise ValueError("Unusable recovery reference")
    expected = render.audio_hash(fresh)
    rows = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for mode in spec["modes"]:
            for delay, text in zip(spec["delays_ms"], spec["text_by_delay"], strict=True):
                trial = probe.Interruption(voice, expected, mode, delay)
                with ExitStack() as managed:
                    for module in (probe, render):
                        managed.enter_context(patch.object(module, "INTERRUPT", text))
                    for name in ("utterance", "vocoder"):
                        op = getattr(trial.backend, name, None)
                        if op is not None:
                            managed.enter_context(patch.object(op, "run", trial.observe_native(name, op.run)))
                    rows.append(trial.run(pool))
    return dict(backend=backend(voice, arm), events=rows, expected_sha256=expected)


def worker(path):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()):
        raise SystemExit("A supervised serial slot is required")
    job = json.loads(path.read_text())
    directory = path.parent
    kind = job["kind"]
    if kind == "outside":
        return outside(path)
    from scripts.synthesis_fast.study import persist

    if kind == "tests":
        import pytest

        status = pytest.main(["-p", "no:cacheprovider", "-q", str(TEST)])
        if status != 0:
            raise SystemExit("Runtime checks failed")
        record = dict(status="passed")
    elif kind == "build":
        record = build_package(directory.parent)
    elif kind == "score":
        from .readout import score

        record = score(directory.parent, job)
    elif kind in ("block", "interrupt"):
        work = directory.parent.parent
        with inject_startup_failure(job["arm"]):
            record = measure(work, directory, job) if kind == "block" else interrupt(work, job["arm"])
    else:
        raise ValueError("Unknown integration check")
    persist(directory / "record.json", record)


def sources():
    from scripts.synthesis_fast.bundle import digest

    if digest(HELD) != SPEC["held_receipt_sha256"]:
        raise ValueError("The prior result changed")
    prior = json.loads(HELD.read_text())
    files = [ROOT / name for name in prior["source_sha256"]]
    files.extend([*HERE.glob("*.py"), PROTOCOL, HELD, TEST, ROOT / "src/inkling_duplex/synthesis_fourier.py",
                  ROOT / "src/inkling_duplex/live.py", ROOT / "src/inkling_duplex/engine.py"])
    return {str(file.relative_to(ROOT)): digest(file) for file in files}


def seal(root, identity):
    from scripts.synthesis_fast.bundle import digest
    from scripts.synthesis_fast.study import checksum

    records = {}
    for name, job in jobs():
        path = root / name
        if json.loads((path / "job.json").read_text()) != job | dict(identity=identity):
            raise ValueError("Altered integration request")
        files = ["job.json", "record.json"]
        if job["kind"] == "block" and job["repeat"] == 0:
            files += [f"turn{i}.npz" for i in job["positions"]]
        records[name] = {file: digest(path / file) for file in files}
    return dict(count=len(records), sha256=checksum(records), identity=identity)


def evaluate(work, start, until):
    from scripts.synthesis_fast.__main__ import terminate
    from scripts.synthesis_fast.study import checksum, persist
    from scripts.synthesis_fourier.__main__ import run, verify_git
    from scripts.synthesis_fourier.guard import Guard

    class Slot(Guard):
        def supervise(self, path):
            if not self.ready:
                raise RuntimeError("Missing preflight")
            kind = json.loads(path.read_text())["kind"]
            program = ["-I", str(Path(__file__).resolve())] if kind == "outside" else [
                "-m", "scripts.synthesis_fourier_bundle.validate",
            ]
            self.command(kind, [sys.executable, "-B", *program, "worker", "--job", str(path)], env=self.env)

    if (work.is_relative_to(ROOT) or not work.is_dir() or work.stat().st_uid != os.getuid()
            or work.stat().st_mode & 0o077 or any(work.iterdir())):
        raise SystemExit("A fresh private directory outside the project is required")
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    slot = Slot(work, start, until)
    slot.env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    slot.env.pop("INKLING_KOKORO_CPU", None)
    slot.preflight()
    code = sources()
    commit = verify_git(slot, code)
    manifest = dict(source_commit=commit, source_sha256=code, split="external", promotion=False)
    for kind in ("tests", "build"):
        manifest[kind] = run(slot, work, dict(kind=kind))
    identity = checksum(manifest)
    persist(work / "manifest.json", manifest)
    root = work / "panel"
    root.mkdir()
    tasks = list(jobs())
    for index, (name, request) in enumerate(tasks, 1):
        run(slot, root, request | dict(identity=identity), name)
        if index % 16 == 0 or index == len(tasks):
            print("Integration", index, "/", len(tasks), flush=True)
    lock = seal(root, identity)
    persist(work / "locked.json", lock)
    print("Sealed", lock, flush=True)
    result = run(slot, work, dict(kind="score", locked=lock, identity=identity))
    if sources() != code or seal(root, identity) != lock:
        raise ValueError("The implementation or panel changed during readout")
    persist(work / "result.json", manifest | result | dict(locked=lock, guard=slot.summary()))
    print("Integration gates", result["gates"], "result", work / "result.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Serial CPU synthesis bundle validation")
    parser.add_argument("stage", choices=("validate", "worker"))
    parser.add_argument("--job", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--until", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.stage == "worker" and args.job is not None:
        worker(args.job)
    elif args.stage == "validate" and all((args.start, args.until, args.work)):
        evaluate(args.work.resolve(), args.start, args.until)
    else:
        parser.error("Missing supervised request or assigned local window")


if __name__ == "__main__":
    main()
