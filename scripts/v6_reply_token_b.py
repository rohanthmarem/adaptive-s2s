from __future__ import annotations

import argparse
import fcntl
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")

from scripts import v6_reply_token_fit as fit
from scripts import v6_reply_token_run as base
from scripts import v6_reply_token_solver as repair
from scripts.reasoning_direct_store import ROOT, digest, encode, file_hash, read, save, timestamp
from scripts.v6_reply_token import check


PROTOCOL = "b9f18c7181b3889499812e355507cc738bb8392b40ebd82888a56b15614fd7f4"
PLAN = base.PLAN.with_name("reply_token_b_plan.json")
MANIFEST = base.PLAN.with_name("reply_token_b_sources.json")
REFUSAL = base.PLAN.with_name("reply_token_stop.json")
STOP = PLAN.with_name("reply_token_b_stop.json")
STAGES = base.STAGES[1:]


def prefix(folder, refusal, scope):
    chain = refusal["cpu_journal"]
    cpu, mlx = folder / "cpu", folder / "mlx"
    required = {f"{number:05d}.{event}.json" for number in range(2) for event in ("open", "close")}
    check(cpu.resolve(strict=True) == cpu and cpu.is_dir() and not cpu.stat().st_mode & 0o077
          and not mlx.is_symlink() and not mlx.exists()
          and {p.name for p in cpu.iterdir()} == set(chain) == required, "old_journal_members")

    def verified(name):
        target = cpu / name
        check(base.private(target)["sha256"] == chain[name], "old_journal_hash")
        item = read(target)
        check(digest(item) == chain[name], "old_journal_read")
        return item

    prior, spent = None, 0.0
    for index, stage in enumerate(("train", "fit")):
        opened = verified(f"{index:05d}.open.json")
        closed = verified(f"{index:05d}.close.json")
        check(opened["prior"] == prior and opened["binding"] == scope
              and 0 < opened["reserved_s"] <= base.BUDGET["cpu"] - spent
              and closed["open"] == digest(opened) and closed["stage"] == stage
              and closed["completed_call"] is (stage == "train") and 0 < closed["seconds"] < math.inf,
              "old_journal_sequence")
        prior = digest(closed)
        spent += closed["seconds"]
    check(closed == refusal["budget_close"] and spent < base.BUDGET["cpu"], "old_journal_stop")
    return {"tail": prior, "cpu_seconds": spent}


def verify_sources():
    check(base.pinned(PLAN) == PROTOCOL, "repair_protocol")
    spec = read(PLAN)
    stamp = base.pinned(MANIFEST)
    manifest = read(MANIFEST)
    check(spec["study"] == manifest["study"] == "P83B" and manifest["plan"] == PROTOCOL
          and set(spec["sources"]) == manifest["sources"].keys() and not spec["promotion"]
          and not spec["deployment"], "repair_manifest")
    for group in (spec["pins"], manifest["sources"]):
        for name, pin in group.items():
            file = ROOT / name
            check(file.is_relative_to(ROOT) and base.pinned(file) == pin, "repair_source")
    solver = spec["solver"]
    diff = solver["derivative"]
    ops = spec["operations"]
    check(solver["threshold"] == repair.THRESHOLD and solver["options"] == repair.OPTIONS
          and tuple(solver["stages"]) == repair.STEPS and diff["seed"] == repair.SEED
          and diff["central_step"] == repair.STEP and diff["atol"] == repair.ATOL and diff["rtol"] == repair.RTOL
          and tuple(ops["stages"]) == STAGES and ops["cpu_seconds"] == base.BUDGET["cpu"]
          and ops["mlx_seconds"] == base.BUDGET["mlx"], "repair_constants")
    return spec, stamp


def receipt(stage):
    check(stage in STAGES, "repair_stage")
    return PLAN.with_name("reply_token_b_" + stage + ".json")


class Continuation:
    def __init__(self):
        self.legacy = base.LOCAL
        self.folder = self.legacy.with_name("reply_token_b")
        self.train = base.bank("train")
        self.original_path = base.path
        self.original_registration = base.registration
        self.original_reserve = base.reserve
        self.original_bank = base.bank
        self.original_fit = fit.fit
        self.solver = repair.Solver()
        self.binding = None

    def path(self, stage):
        return self.original_path(stage) if stage == "train" else receipt(stage)

    def bank(self, stage):
        return self.train if stage == "train" else self.original_bank(stage)

    def history(self, binding):
        refusal = read(REFUSAL)
        check(refusal["study"] == "P83" and refusal["stage"] == "fit" and refusal["exit_code"] == 1
              and refusal["reason"] == "stationarity" and not refusal["held_panel_opened"]
              and not refusal["checkpoint_accepted"] and refusal["training_receipt"] == binding["receipts"]["train"]
              and file_hash(REFUSAL) == binding["solver"]["stop"], "parent_stop")
        scope = {"sources": binding["sources"], "plan": binding["plan"], "engine": "cpu"}
        return prefix(self.legacy / "budget", refusal, scope)

    def registration(self, stage):
        check(stage in STAGES and not STOP.exists() and not STOP.is_symlink(), "repair_closed")
        spec, stamp = verify_sources()
        binding, records = self.original_registration("fit")
        check(records["train"]["archive"] == spec["training"]["archive"]
              and not records["train"]["audit"]["held_read"]
              and not any(self.original_path(s).exists() for s in STAGES)
              and not (self.legacy / "fit.npz").exists(), "parent_training")
        binding["solver"] = {"study": "P83B", "plan": PROTOCOL, "sources": stamp,
                             "stop": spec["pins"][REFUSAL.relative_to(ROOT).as_posix()],
                             "train": binding["receipts"]["train"]}
        binding["solver"]["journal"] = self.history(binding)
        for earlier in STAGES[:STAGES.index(stage)]:
            target = receipt(earlier)
            pin = base.pinned(target)
            prior = read(target)
            check(prior["study"] == "P83" and prior["stage"] == earlier and prior["binding"] == binding
                  and prior["promotion"] is False and prior["deployment"] is False
                  and file_hash(target) == pin, "repair_receipt_chain")
            records[earlier] = prior
            binding["receipts"][earlier] = pin
        check(self.binding is None or self.binding == binding, "repair_binding")
        self.binding = binding
        return binding, records

    def reserve(self, folder, budget, scope, allowance):
        binding = self.binding
        engine = scope["engine"]
        check(binding is not None and folder == self.folder / "budget" / engine
              and budget == base.BUDGET[engine] and scope["sources"] == binding["sources"]
              and scope["plan"] == binding["plan"], "repair_budget")
        previous = self.history(binding)
        check(previous == binding["solver"]["journal"], "repair_anchor")
        debit = previous["cpu_seconds"] if engine == "cpu" else 0.0
        bound = scope | {"solver": binding["solver"]}
        close, stamp, spent, remaining = self.original_reserve(folder, budget - debit, bound, allowance)
        return close, stamp, spent + debit, remaining

    def certified(self, data):
        state, audit = self.original_fit(data)
        self.solver.verify()
        return state, audit

    @contextmanager
    def installed(self):
        lease = self.legacy / "lease"
        check(lease.resolve(strict=True) == lease and lease.is_file() and lease.stat().st_nlink == 1,
              "parent_lease")
        with lease.open("r+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            original = fit.optimize
            try:
                base.LOCAL, base.path, base.bank = self.folder, self.path, self.bank
                base.registration, base.reserve = self.registration, self.reserve
                fit.optimize, fit.fit = self.solver.optimize, self.certified
                yield
            finally:
                fit.optimize, fit.fit = original, self.original_fit
                base.registration, base.reserve = self.original_registration, self.original_reserve
                base.LOCAL, base.path, base.bank = self.legacy, self.original_path, self.original_bank

    def run(self, stage, limit=None, until=None):
        check(stage in ("preflight", *STAGES), "repair_stage")
        with self.installed():
            if stage == "preflight":
                return self.registration("fit")[0]
            try:
                return base.run(stage, limit, until)
            except Exception:
                if stage == "fit" and self.solver.reports and not self.solver.reports[-1]["accepted"]:
                    save(STOP, {"study": "P83B", "stage": stage, "binding": self.binding,
                                "checkpoint_accepted": False, "reports": self.solver.reports,
                                "utc": timestamp(), "promotion": False, "deployment": False})
                raise


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("preflight", *STAGES))
    parser.add_argument("--until", type=base.utc)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        result = Continuation().run(args.stage, args.limit, args.until)
    except Exception as exc:
        reason = str(exc) if type(exc) in (TimeoutError, MemoryError, ValueError) else ""
        code = reason if reason.isidentifier() and reason.isascii() and len(reason) <= 48 else type(exc).__name__
        raise SystemExit("P83B stopped at " + args.stage + " (" + code + ")") from None
    print(encode(result).decode(), end="")


if __name__ == "__main__":
    main()
