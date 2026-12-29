from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from . import generation, paired, pilot_generation, slim_stage, slim_weights
from .common import require


@contextmanager
def bind(owner, name, value):
    previous = vars(owner)[name]
    setattr(owner, name, value)
    try:
        yield
        require(vars(owner).get(name) is value, "loader_replaced")
    finally:
        setattr(owner, name, previous)


@dataclass(frozen=True)
class Reference:
    inventory: dict
    report: dict

    def compare(self, actual):
        slim_stage.validate(slim_stage.PARITY, actual, self.inventory, self.report["reference_pin"])
        keys = ("checkpoint", "checkpoint_layout", "reference_pin", "tensors", "bytes")
        require(all(actual[name] == self.report[name] for name in keys), "changed_comparison")
        for key in ("reference_ns", "load_and_compare_ns", "metal_peak_bytes"):
            require(type(actual[key]) is int and actual[key] > 0, "comparison_clock")


def checked_factory(factory, decoder, mx, reference):
    require(isinstance(vars(decoder).get("load"), classmethod), "decoder_contract")
    started = False
    proof = None

    def checked(cls, folder, weights):
        nonlocal started, proof
        require(not started and cls is decoder, "loader_scope")
        started = True
        spec = generation.DECODER
        require(folder == generation.snapshot(spec) and weights == list(spec["weights"])
                and len(weights) == 1, "decoder_arguments")
        model, report = slim_weights.verify(reference.inventory, reference.report["reference_pin"])
        require(type(model) is decoder, "decoder_type")
        mx.synchronize()
        report["metal_peak_bytes"] = int(mx.get_peak_memory())
        reference.compare(report)
        proof = report
        return model

    with bind(decoder, "load", classmethod(checked)):
        generate = factory()
    require(proof is not None and callable(generate), "missing_load")
    return generate, proof


def runtime():
    import mlx.core as mx
    from inkling_duplex.apple_generation import AppleDecoder

    return AppleDecoder, mx


def validate(result, prompts, reference):
    require(set(result) == {"pilot", "comparison"}, "pilot_fields")
    report = result["pilot"]
    proof = result["comparison"]
    paired.validate_pilot(report, prompts)
    reference.compare(proof)
    require(report["requests"] == report["cost"]["timed"] == 24
            and report["metal_peak_bytes"] >= proof["metal_peak_bytes"]
            and report["load_ns"] >= proof["reference_ns"] + proof["load_and_compare_ns"], "pilot_clocks")


def run(values, prompts, reference):
    factory = generation.load_decoder
    attempted = False
    proof = None

    def load():
        nonlocal attempted, proof
        require(not attempted, "duplicate_factory")
        attempted = True
        decoder, mx = runtime()
        generate, proof = checked_factory(factory, decoder, mx, reference)
        return generate

    with bind(generation, "load_decoder", load):
        report = pilot_generation.run(*values, prompts["pin"])
    require(proof is not None, "missing_factory")
    result = {"pilot": report, "comparison": proof}
    validate(result, prompts, reference)
    return result
