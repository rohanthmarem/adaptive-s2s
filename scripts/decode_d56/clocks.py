from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter_ns

from scripts.reasoning_audio_repair.common import require


HEAD = 34
TOTAL = 69
PROMPT = 44


class Tap:
    def __init__(self, mx, rows, now=perf_counter_ns):
        self.mx = mx
        self.rows = rows
        self.now = now

    def __getattr__(self, key):
        return getattr(self.mx, key)

    def array(self, values, *, dtype):
        require(not self.rows or len(self.rows[-1]) == 4, "unfinished_step")
        require(len(values) == 1 and dtype == self.mx.int32, "token_array")
        self.rows.append([len(values[0]), self.now()])
        return self.mx.array(values, dtype=dtype)

    def eval(self, choice, valid):
        require(self.rows and len(self.rows[-1]) == 2, "unexpected_eval")
        mark = self.rows[-1]
        mark.append(self.now())
        result = self.mx.eval(choice, valid)
        mark.append(self.now())
        return result

    def async_eval(self, *args, **kwargs):
        raise ValueError("async_forbidden")


def measured(original, rows):
    class Streams:
        @contextmanager
        def stream(self, prompt, code, stops, cap):
            require(not rows, "duplicate_stream")
            with original.stream(prompt, code, stops, cap) as stream:
                lease = stream._generator
                mx = lease._mx
                lease._mx = Tap(mx, rows)
                try:
                    yield stream
                finally:
                    lease._mx = mx

    return Streams()


def graph_cost(marks, steps, offer):
    require(type(marks) is list and type(steps) is list and len(marks) == len(steps) == TOTAL, "step_count")
    build, evaluation, edge = [], [], []
    previous = 0
    for i, (mark, step) in enumerate(zip(marks, steps, strict=True)):
        require(type(mark) is list and len(mark) == 4 and type(step) is list and len(step) == 2
                and all(type(t) is int for t in mark + step), "clock_record")
        width, entry, submit, complete = mark
        start, end = step
        require(width == (1 if i else PROMPT) and previous <= start <= entry < submit < complete <= end,
                "step_order")
        build.append(submit - entry)
        edge.append(min(build[-1], evaluation[-1]) if i else 0)
        evaluation.append(complete - submit)
        previous = end
    require(type(offer) is int and steps[HEAD - 1][1] <= offer <= steps[HEAD][0], "preview_boundary")
    return dict(marks_ns=marks, steps_ns=steps, build_ns=build, eval_ns=evaluation, edge_ns=edge,
                head_credit_ns=sum(edge[:HEAD]), decision_credit_ns=sum(edge))


def project(ns, graph):
    ready, eof = ns["request_to_ready"], ns["end_to_ready"]
    decision, voice = ns["request_to_decision"], ns["request_to_private_pcm"]
    head, total = graph["head_credit_ns"], graph["decision_credit_ns"]
    require(all(type(v) is int for v in (ready, eof, decision, voice, head, total))
            and 0 <= head <= total < decision and head < voice and max(decision, voice) <= ready <= eof,
            "release_timing")
    return eof + max(decision - total, voice - head) - max(decision, voice)
