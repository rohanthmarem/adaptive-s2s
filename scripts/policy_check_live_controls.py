from __future__ import annotations

import argparse
import queue
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from eval_policy import write_json
from policy_check_data import digest
from policy_check_hidden import cpu
from policy_check_live import equipment, replay
from policy_check_live_data import CROSS, OUT, inventory
from policy_check_outcomes import lines, scheduled
from threadpoolctl import threadpool_limits

from inkling_duplex.live import FileSource

RESULTS = Path("experiments/policy/policy_check_live_controls.json")


class WaitForPrompt(queue.Queue):
    def __init__(self, captured):
        super().__init__()
        self.captured = captured

    def get(self, *args, **kwargs):
        frame = super().get(*args, **kwargs)
        if frame is None and not self.captured.wait(timeout=3):
            raise RuntimeError("File playback ended without a request")
        return frame


class Capture:
    def __init__(self):
        self.prompts = []
        self.captured = Event()

    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        self.captured.set()
        return iter(())

    def source(self, path, **kwargs):
        source = FileSource(path, **kwargs)
        source.frames = WaitForPrompt(self.captured)
        return source


def verify(data, out):
    labels, jobs = scheduled(out)
    requests = {(job["id"], job["arm"]): job for job in jobs}
    original, locked = inventory()
    sources = {r["key"]: r for r in original}
    accepted = {r["key"]: r for r in lines(data / "accepted.jsonl")}
    config, components = equipment(data, locked)
    asr = components.recognizer.asr
    asr.read_only = True
    actions = {}
    ticks = Counter()
    with TemporaryDirectory(dir=data) as temp:
        for arm in ("text", "contour", "hidden"):
            settings = replace(
                config,
                reply_policy="check-" + arm,
                planner_checkpoint=config.planner_checkpoint if arm == "hidden" else None,
            )
            selected = Counter()
            for item in labels:
                key = item["key"]
                expected = requests[item["id"], arm]
                capture = Capture()
                components.llm = capture
                record = replay(
                    sources[key], locked, Path(temp), settings, components, make_source=capture.source
                )
                if capture.prompts != [expected["prompt"]] or expected["direct_reply"]:
                    raise ValueError("Continuation is not the actual live request")
                prior = accepted[key]
                for name in (
                    "text",
                    "encoded_ticks",
                    "endpoints",
                    "recognized",
                    "samples",
                    "words",
                    "utterance_sha256",
                    "signals_sha256",
                ):
                    if record[name] != prior[name]:
                        raise ValueError(f"Live {arm} comparison changed {name} on {item['id']}")
                if record["check"] != prior["check"] | {"action": expected["action"]}:
                    raise ValueError("Online action or evidence changed")
                selected[expected["action"]] += 1
                ticks[arm] += record["encoded_ticks"]
            actions[arm] = dict(selected)
    if asr.calls or asr._model is not None:
        raise ValueError("Control replay loaded Whisper")
    return {
        "protocol_sha256": digest(CROSS),
        "schedule_sha256": digest(out / "schedule.json"),
        "actions": actions,
        "v6_ticks": dict(ticks),
        "cases_per_arm": len(labels),
        "exact_live_requests": sum(sum(group.values()) for group in actions.values()),
        "new_recognitions": asr.calls,
        "generations": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--outcomes", type=Path, default=OUT / "outcomes")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        results = verify(args.data, args.outcomes)
        write_json(args.out, results)
        print(results)
