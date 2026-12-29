from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_synthetic as isolated
from scripts.decode_d18_launch import interrupt, locked, parse
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d19_synthetic import Synthetic

ENTRY = Path("scripts/decode_d20_synthetic.py")
ROOT = Path("experiments/decode/d20")
SLOT = ROOT / "synthetic.slot.json"
START = "2026-12-29T15:59:15Z"
END = "2026-12-29T16:01:15Z"
EXCLUDED = {
    "adaptive_s2s", "torch", "transformers", "mlx", "mlx_lm", "onnxruntime", "onnx",
    "kokoro_onnx", "phonemizer", "espeakng", "sounddevice", "ctranslate2",
}
run_checks = pilot.checks


def registered(record):
    require(record["stage"] == "synthetic" and record["release"] == START
            and record["grant_sha256"] is None and record["prior_sha256"] is None, "stage")
    spec = parse(locked(SLOT, record["registration_sha256"]))
    require(spec["start"] == START and spec["deadline"] == END and spec["explicit_go"] is True
            and spec["suites"] == {"tests.test_decode_d20": 24} and spec["floors"] == isolated.FLOORS
            and spec["attempts"] == 1 and spec["retries"] == 0 and spec["cap_mib"] == 512
            and spec["controllers_absent"] is True and spec["stable_s"] == 10
            and spec["pressure"] == 1 and spec["free_swap_mib"] == 800
            and spec["growth_mib"] == spec["new_swapouts"] == 0
            and spec["real_payload"] is False and spec["external_modules"] == ["numpy", "soxr"], "scope")
    pilot.verify(spec["files"])
    proposal = parse(locked(ROOT / "proposal.json", spec["files"][str(ROOT / "proposal.json")]))
    require(proposal["synthetic"]["required_tests"] == 24 and proposal["promotion"] is False, "plan")
    return spec, spec, None, None, None


def block_inference(event, args):
    if event == "import":
        require(args[0].partition(".")[0] not in EXCLUDED, "synthetic_import")


def checks(spec, emit):
    import tests

    require(list(tests.__path__) == [str(Path.cwd() / "tests")], "local_tests")
    sys.addaudithook(block_inference)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = Path(sys.executable).parent.parent / "lib" / version / "site-packages"
    require(site.is_dir(), "site")
    sys.path.append(str(site))
    counts = run_checks(spec, emit)
    require(not EXCLUDED.intersection(sys.modules), "excluded")
    for name in spec["external_modules"]:
        require(Path(sys.modules[name].__file__).is_relative_to(site), "external_module")
    return counts | {"external_modules": spec["external_modules"]}


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    require((option == "--worker" and len(args) == 5 and args[0] == "synthetic" and args[2] == "0")
            or (option == "--go-synthetic" and len(args) == 1), "arguments")
    pilot.Supervisor = isolated.SyntheticSupervisor
    pilot.Study = Synthetic
    pilot.LAUNCHER = ENTRY
    pilot.registered = registered
    pilot.path = lambda stage, name: ROOT / f"synthetic.{name}.json"
    if option == "--worker":
        pilot.checks = isolated.continuation.observed(checks)
        return pilot.child(*args)
    return pilot.run("synthetic", args[0], START)


if __name__ == "__main__":
    raise SystemExit(main())
