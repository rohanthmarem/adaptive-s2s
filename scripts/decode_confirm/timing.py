from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

import decode_qwen_speech as speech
from decode_confirm.design import require_fallback
from decode_confirm.score import clock, row_evidence
from decode_kernels.analysis import valid
from decode_prefill.study import implementation
from decode_qwen_pair import now
from decode_qwen_pair_stats import check_ids, split_times
from inkling_duplex import qwen_cpu_prefill as route
from inkling_duplex.acoustic_generation import greedy_tokens


def elapsed(a, b):
    return clock([y - x for x, y in zip(a, b, strict=True)])


def signature(ids, stops, spec):
    check_ids(ids, stops, spec["limit"])
    terminal = spec["stopping"][stops.index(ids[-1])] if ids[-1] in stops else None
    return dict(ids_sha256=speech.prior.stamp(ids), steps=len(ids), stop=terminal, limited=terminal is None)


def measure(model, bridge, panel, stops, spec, arm, index, reference, emit, *, mirror=None, launch_ns=None):
    marks = []
    seen = 0

    def boundary(module, args):
        nonlocal seen
        if seen:
            marks.append(now())
        seen += 1

    start = now()
    prompt, slots = panel[index]
    ready = now()
    with ExitStack() as stack:
        stack.callback(model.get_input_embeddings().register_forward_pre_hook(boundary).remove)
        marks.append(now())
        with implementation(model, arm, spec) as api:
            output, lengths = greedy_tokens(api, prompt, spec["pad"], stops, spec["limit"], bridge, slots, False)
        marks.append(now())
    count = lengths.item()
    ids = output[0, :count].tolist()
    end = now()
    projections = getattr(api, "projections", 0)
    misses = (150 if arm == "sme" else 0) - projections
    record = dict(index=index, arm=arm, mirror=mirror, updates=api.updates, projections=projections,
                  misses=misses, full=elapsed(start, end), native_threads=speech.paired.conv.threads())
    if misses or api.updates != 18 * (count - 1) or seen != count + int(ids[-1] not in stops):
        emit("route_failure", record | dict(steps=count, embeddings=seen))
        raise ValueError("timed_route")
    record.update(signature(ids, stops, spec))
    if record["limited"]:
        del marks[-2]
    times = split_times(marks, count)
    record.update(trim=elapsed(start, ready), hook=elapsed(ready, marks[0]), generation_first=times["first"],
                  generation_full=times["full"], materialize=elapsed(marks[-1], end),
                  first=elapsed(start, marks[1]), later=times["later"])
    if launch_ns is not None:
        record.update(startup_ns=start[0] - launch_ns, launch_first_ns=marks[1][0] - launch_ns,
                      launch_full_ns=end[0] - launch_ns)
    emit("cold" if launch_ns is not None else "row", record)
    row_evidence(record, reference)


def decline(model, bridge, panel, stops, spec, ref, emit):
    kernel = route._Kernel.project
    attempts = 0

    def reject(self, x, wt):
        nonlocal attempts
        attempts += 1
        return None

    prompt, slots = panel[1]
    with patch.object(route._Kernel, "project", reject), implementation(model, "sme", spec) as api:
        output, lengths = greedy_tokens(api, prompt, spec["pad"], stops, spec["limit"], bridge, slots, False)
    ids = output[0, :lengths.item()].tolist()
    record = signature(ids, stops, spec) | dict(index=1, attempts=attempts, projections=api.projections,
                                                updates=api.updates, restored=route._Kernel.project is kernel)
    emit("declined", record)
    require_fallback(record, ref)
