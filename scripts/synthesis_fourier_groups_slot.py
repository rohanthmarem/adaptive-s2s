import json
from datetime import datetime

from scripts.synthesis_fourier_groups import __main__ as pilot


def main():
    registration = json.loads(pilot.DESIGN.with_name("slot_0403.json").read_text())
    prior, slot = registration["prior"], registration["slot"]
    original = pilot.WORK
    if original.name != prior["directory"] or original.is_symlink():
        raise SystemExit("Unexpected initial reservation")
    if {p.name for p in original.iterdir()} != {"home", "guard.json", "halt.json"}:
        raise SystemExit("Expected a preflight stop before all pilot jobs")
    for name, receipt in prior["receipts"].items():
        if json.loads((original / name).read_text()) != receipt:
            raise SystemExit("Initial preflight receipt changed")
    if __spec__ is None or __spec__.name != slot["module"] or slot["retries"] != 0:
        raise SystemExit("Use the registered one-shot module")
    pilot.START = datetime.fromisoformat(slot["start"])
    pilot.END = datetime.fromisoformat(slot["until"])
    pilot.WORK = original.with_name(slot["directory"])
    pilot.MODULE = __spec__.name
    pilot.main()


if __name__ == "__main__":
    main()
