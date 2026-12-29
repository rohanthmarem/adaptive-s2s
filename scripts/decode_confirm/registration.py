from __future__ import annotations

import hashlib
import json
from pathlib import Path

from decode_confirm.design import BASE, IDS, ROLES, ROOT, STAGES
from decode_kernels.analysis import valid

FIELDS = (
    "colab_pool", "status_sha256", "machine", "torch_git", "transformers_source", "packages",
    "arm_source", "library", "disassemble", "isa_contract", "checks_result", "model", "revision",
    "shard", "snapshot_sha256", "vocab_dir", "vocab_sha256", "lora", "lora_sha256", "lora_plan",
    "pad", "audio_start_pad_end", "max_prompt", "stopping", "limit", "validation_files", "inputs",
    "parameters", "loader", "checks_sha256", "library_sha256", "dispatch_operator",
)


def read_pin(path, sha256):
    payload = Path(path).read_bytes()
    valid(hashlib.sha256(payload).hexdigest() == sha256, "digest_" + Path(path).name)
    return json.loads(payload)


def resolve(plan):
    shared = read_pin(ROOT / "registration.json", plan["registration_sha256"])
    phase = plan["phase"]
    valid(phase in STAGES and shared["id"] == "D17" and shared["state"] == "registered", "study")
    schedule = shared["guard"]["launch_windows_utc"][phase]
    valid(plan["roles"] == ROLES[phase] and plan["synthetic_only"] == (phase == "checks")
          and plan["utc"] == [schedule["opens"], schedule["closes"]] and schedule["stage"] == phase
          and plan["timeout_s"] == dict.fromkeys(plan["roles"], schedule["timeout"]), "phase_lock")
    valid(plan["journal_dir"] == "out/decode/qwen_conv/d17/" + phase
          and plan["worker"] == "scripts/decode_confirm/worker.py"
          and plan["probe_worker"] == "scripts/decode_confirm/probe.py", "paths")
    pins = shared["source_sha256"]
    previous = read_pin(BASE / "protocol.json", pins[str(BASE / "protocol.json")])
    expected_guard = previous["guard"] | {"combined_mib": schedule["combined_rss_mib"]}
    valid(expected_guard == plan["guard"] and plan["library"] == previous["library"]
          and previous["micro"]["shapes"] == shared["checks"]["all_matrix_shapes"]
          and shared["cohort"]["eligible_ids"] == list(IDS), "inherited_contract")
    spec = {key: previous[key] for key in FIELDS}
    spec.update(plan)
    spec.update(source_sha256=pins, controllers=shared["controllers"], schedule=schedule, selected=list(IDS),
                expected_shapes=shared["cohort"]["prior_geometry_by_id"],
                test_names=shared["test_names"], unit_tests=len(shared["test_names"]),
                audit={"raw_projections": 150}, previous_validation=previous["validation_order"],
                seed=shared["checks"]["fixture_seed"], parity_rows=shared["checks"]["all_real_lengths"],
                micro={"shapes": previous["micro"]["shapes"]})
    return spec
