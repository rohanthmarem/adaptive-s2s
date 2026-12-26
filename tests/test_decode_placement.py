import json
import struct
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_gguf import Header, Tensor, adapter_targets, directory, read_index
from profile_decode_placement import (
    BUDGET_MIB,
    CORE,
    MANIFEST,
    MIN_SLOTS,
    Layout,
    minimize_host_visits,
    placement,
    verify_server,
)


def fixture_file(path, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, shape, kind, raw in tensors:
        header.extend(struct.pack("<Q", len(name)) + name.encode())
        header.extend(struct.pack("<I" + "Q" * len(shape), len(shape), *shape))
        header.extend(struct.pack("<IQ", kind, len(data)))
        data.extend(raw + bytes(-len(raw) % 32))
    header.extend(bytes(-len(header) % 32))
    path.write_bytes(header + data)
    return Header(path.stat().st_size, 24, len(header), sha256(header).hexdigest())


def test_inspection_reads_only_the_pinned_directory_and_checks_structure(tmp_path):
    path = tmp_path / "weights"
    spec = fixture_file(path, [("a", (8,), 0, b"x" * 32), ("b", (16,), 0, b"y" * 64)])
    header, tensors = read_index(path, spec)
    assert len(header) + 96 == path.stat().st_size
    assert tensors["a"].offset == 0 and tensors["b"].offset == 32 and tensors["b"].size == 64
    modified = bytearray(header)
    struct.pack_into("<Q", modified, tensors["b"].field + 4, 0)
    with pytest.raises(ValueError, match="extent"):
        directory(modified, 24, spec.file_bytes)
    path.write_bytes(modified + bytes(96))
    with pytest.raises(ValueError, match="SHA-256"):
        read_index(path, spec)
    path.write_bytes(header)
    with pytest.raises(ValueError, match="size"):
        read_index(path, spec)


def test_adapter_requires_complete_pairs_and_compatible_base_shapes():
    base = {"q": Tensor((32, 16), 8, 0, 0, 544)}
    compact = {"q": Tensor((32, 16), 1, 0, 0, 1024)}
    adapter = {"q.lora_a": Tensor((32, 8), 1, 0, 0), "q.lora_b": Tensor((8, 16), 1, 0, 0)}
    assert adapter_targets(compact, base, adapter) == {"q"}
    with pytest.raises(ValueError, match="complete"):
        adapter_targets(compact, base, {"q.lora_a": adapter["q.lora_a"]})
    with pytest.raises(ValueError, match="rank-8"):
        adapter_targets(compact, base, {**adapter, "q.lora_b": replace(adapter["q.lora_b"], shape=(4, 16))})
    with pytest.raises(ValueError, match="Mismatched"):
        adapter_targets({"q": replace(compact["q"], shape=(16, 32))}, base, adapter)
    with pytest.raises(ValueError, match="Q8_0"):
        adapter_targets(compact, compact, adapter)


def test_seven_measured_cache_allocations_and_equal_budget_optimum_are_reproducible():
    report = json.loads(MANIFEST.read_text())
    plans = report["predicted_allocations"]
    q2, q4 = ([Layout(**layout) for layout in report[f"{model}_layouts"]] for model in ("q2", "q4"))
    assert plans["q4_cache"] == placement(q4, (), 4096)
    assert plans["q4_loop2"] == placement(q4, range(6, 8), 512)
    assert plans["q4_loop4"] == placement(q4, range(6, 10), 1024)
    assert plans["q4_loop6"] == placement(q4, range(6, 12), 1536)
    assert plans["q4_loop8"] == placement(q4, range(6, 14), 1024)
    assert plans["q2_loop8"] == placement(q2, range(6, 14), 512)
    assert plans["q2_loop12"] == placement(q2, CORE, 768)
    assert len(report["observed_allocations"]) == 7
    for name, recorded in report["observed_allocations"].items():
        for field, value in recorded.items():
            assert plans[name][field] == pytest.approx(value, abs=0.0051)
    before, after = plans["q2_equal_budget_loop"], plans["q2_equal_budget_optimized"]
    assert before == placement(q2, CORE, 1858)
    assert after == minimize_host_visits(q2, BUDGET_MIB, MIN_SLOTS)
    assert after["host_expert_layers"] == [0, 1, 2, 3, 4, 21, 22, 23]
    assert before["expert_allocation_mib"] == pytest.approx(after["expert_allocation_mib"], abs=0.3)
    for plan in (before, after):
        assert plan["expert_allocation_mib"] <= BUDGET_MIB
        assert min(plan["cache_slots"]) >= MIN_SLOTS
        assert set(plan["host_expert_layers"]).isdisjoint(CORE)
    assert after["host_mib_counting_revisits"] < before["host_mib_counting_revisits"] * 0.57
    with pytest.raises(ValueError, match="No placement"):
        minimize_host_visits(q2, 8, MIN_SLOTS)
    with pytest.raises(ValueError, match="eight"):
        placement(q2, CORE, 8)


def test_server_must_verify_unmodified_recurrence_experts_lora_and_placement():
    log = """
inkling2_loop.loop.count u32 = 3
inkling2_loop.loop.start u32 = 6
inkling2_loop.loop.end u32 = 18
inkling2_loop.loop.varying bool = false
print_info: n_layer = 48
print_info: n_expert = 128
print_info: n_expert_used = 8
loaded 288 tensors from lora file
direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)
MTL0 MoE cache size = 346.82 MiB for 1984.50 MiB of host experts
"""
    expected = json.loads(MANIFEST.read_text())["predicted_allocations"]["q2_equal_budget_optimized"]
    assert verify_server(log, expected) == {"cache_allocated_mib": 346.82, "host_expert_mib": 1984.5}
    for field in ("= 3", "= 48", "= 8", "288", "direct I/O on", "346.82", "1984.50"):
        with pytest.raises(ValueError):
            verify_server(log.replace(field, "0"), expected)
