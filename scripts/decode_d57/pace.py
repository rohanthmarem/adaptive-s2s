from __future__ import annotations

import os
import sys
from time import perf_counter_ns as now, process_time_ns as cpu, thread_time_ns

from scripts.decode_d51 import observe
from scripts.decode_d55 import delivery
from scripts.decode_d55.receipts import Journal

from . import CAPACITIES, ORDER, OUTPUT, ROOT, TICK, cohort, d51, pin, require, save, sha
from .replay import replay


def source(clip, data):
    return dict(id=clip["id"], pcm=clip["pcm"], input=sha(data), samples=len(data) // 4,
                chunks=[sha(memoryview(data)[i:i + 4 * TICK]) for i in range(0, len(data), 4 * TICK)])


def turn(session, streams, payload, slot, arm, key, mx, *, cap, root):
    from .capture import capture

    agent = session.agent
    before = agent.generator.released
    row = dict(slot=slot, arm=arm, samples=len(payload) // 4, identity={"input": sha(payload)}, memory={},
               draft=dict(streams=[]))
    mx.synchronize()
    start_cpu, thread = cpu(), thread_time_ns()
    row["start"] = now()
    try:
        text = capture(agent, streams, payload, row, mx.synchronize, cap)
        require(agent.generator.released == before, "unapproved early lease")
        mx.synchronize()
        result = None if row["outcome"] == "refused" else delivery.native(session, row, text, payload)
        mx.synchronize()
        row.update(end=now(), cpu=cpu() - start_cpu, foreground_cpu=thread_time_ns() - thread)
        row["leases"] = agent.generator.released - before
        require(row["leases"] == int(result is not None), "lease count")
        delivery.describe(agent, row, result, key)
        return row
    except BaseException as exc:
        save(root / "unfinished.json", dict(failure=type(exc).__name__, interrupted=now(), process_cpu=cpu() - start_cpu,
                                           foreground_cpu=thread_time_ns() - thread, row=row))
        raise


def run(stage, plan):
    from functools import partial

    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from scripts import decode_d47 as paced, decode_d48 as lane
    from scripts.local_gpu import acquire_gpu
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(paced.registration is lane.prior_contract and "mlx" not in sys.modules
            and os.environ["MLX_ENABLE_TF32"] == "0", "fresh D48")
    root, cap = OUTPUT / stage, CAPACITIES[stage]
    report = dict(memory={}, permits=cap, order=list(map(list, ORDER)), admitted=now(), start_cpu=cpu())
    rows, fixed = cohort(), d51()

    def inputs(assignment):
        require(assignment == rows, "clip order")
        data = {i: observe.payload(r, fixed["source"]["exclude_prior_float32_sha256"])
                for i, r in enumerate(assignment)}
        report["inputs"] = [source(r, data[i]) for i, r in enumerate(assignment)]
        return data

    def serve(agent, streams, payloads, contract, folder, evidence, admitted):
        require(folder == root and evidence is report and streams == dict(
            bundle=observe.BUNDLE, head_path=observe.HEAD, native_times=False), "recognizer")
        journal = Journal(root, stage, plan, pin(report["inputs"]))
        with bind(delivery, "turn", partial(turn, cap=cap, root=root)):
            delivery.serve(agent, streams, payloads, contract, journal, report, admitted)
        report["head"] = journal.head

    with acquire_gpu("D57 bounded service " + stage), bind(paced, "registration", lane.registration), \
            bind(paced, "input_bytes", inputs), bind(paced, "serve", serve):
        api = observe.select("wheel")
        paced.run(rows, root, report, report["admitted"])
        report["binary"] = observe.loaded(api, fixed, "wheel")
    report.update(ended=now(), cpu=cpu() - report["start_cpu"])
    replay(report, stage, root, plan)
    return report
