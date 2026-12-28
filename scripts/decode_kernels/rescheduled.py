from __future__ import annotations

import json

from . import readmission
from .analysis import valid

BASE = readmission.ROOT
ROOT = BASE.with_name("k1d")
REGISTRATION = "0829d5bf24a80bd4956aa2bdd729ad03b70d2d9690d27515c5856b19e28c28b9"
ATTEMPT = "29de83a8b0deeca97d4791a20c7f355ef5e991cb22edbab5b1461fafcbcc378d"
RECEIPT = "4f37976af0bfd9b034f9b86dcb0a870b6eb15f800f8d739de8f09043b1185e44"


def main():
    spec = json.loads((ROOT / "protocol.json").read_bytes())
    for name, expected in (("protocol", REGISTRATION), ("admission.attempt", ATTEMPT), ("admission", RECEIPT)):
        valid(spec["source_sha256"][str(BASE / (name + ".json"))] == expected, "K1c_pin_" + name)
    original = json.loads(readmission.PLAN.read_bytes())
    valid(original["source_sha256"].items() <= spec["source_sha256"].items(), "K1c_source_pins")
    for key, value in original["admission"].items():
        if key not in {"utc", "command", "attempt", "aggregate"}:
            valid(value == spec["admission"][key], "K1c_admission_" + key)
    readmission.ROOT = ROOT
    readmission.PLAN = ROOT / "protocol.json"
    readmission.main()


if __name__ == "__main__":
    main()
