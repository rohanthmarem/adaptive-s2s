import json
from collections import deque
from dataclasses import replace

import numpy as np
from reasoning_gap_data import (
    ACTIONS,
    CACHE,
    CLOCK,
    EXPERIMENT,
    PLAN_HASH,
    TICK,
    checked,
    require,
)
from reasoning_gap_features import WIDTH, raw_features, vad_features
from reasoning_gap_match import COSTS
from reasoning_gap_model import TRAINING, WEIGHTS, blocks, choose, predict
from reasoning_gap_trigger import FIRST, Detector

HISTORY = 256
LAG_TICKS = (FIRST * CLOCK + TICK - 1) // TICK


class Endpoint:
    def __init__(self, policy, index, weights):
        require(
            policy
            in (
                "fixed",
                "vad",
                "raw",
                "small",
                "small_cue",
                "gamma_int8",
                "gamma_int8_cue",
                "v5",
                "large",
            ),
            "Unsupported online policy",
        )
        self.policy = policy
        self.model = policy.replace("gamma_int8", "small")
        self.index = index
        self.state_name = policy.removesuffix("_cue")
        self.weights = weights
        self.clock = Detector()
        self.recent = deque(maxlen=HISTORY + FIRST)
        self.activity = deque(maxlen=HISTORY + FIRST)
        self.ticks = deque(maxlen=6 + LAG_TICKS)
        self.pending = None
        self.last_choice = None

    @classmethod
    def from_dev(cls, target=COSTS[0], arm=TRAINING["primary"]):
        frozen = json.loads((EXPERIMENT / "gap_development.json").read_bytes())
        require(frozen["inputs"]["plan"] == PLAN_HASH, "Wrong endpoint experiment")
        name, index = frozen["validation"]["selected"][arm][target]
        if name == "fixed":
            return cls(name, index, {})
        path = CACHE / "models.npz"
        checked(path, frozen["training"]["weights"])
        model = name.replace("gamma_int8", "small")
        with np.load(path, allow_pickle=False) as data:
            weights = {model: data[model]}
            if name.endswith("_cue"):
                weights["cue"] = data["cue"]
        return cls(name, index, weights)

    def delay(self, event):
        if self.policy == "fixed":
            return ACTIONS[self.index]
        offset = len(self.recent) - self.clock.time
        local = replace(event, start=event.start + offset, stop=event.stop + offset)
        x = {"vad": vad_features(self.recent, self.activity, [local])}
        cue = None
        if self.policy != "vad":
            lag = self.clock.time * CLOCK // TICK - event.tick
            items = list(self.ticks)
            stop = len(items) - lag
            require(0 < stop <= len(items), "Missing pre-gap tick")
            prefix = items[max(0, stop - 6) : stop]
            x["raw"] = raw_features(
                np.vstack([v[0] for v in prefix]), np.array([len(prefix)])
            )
            if self.policy != "raw":
                hidden = np.asarray(prefix[-1][1], np.float32)
                require(
                    hidden.shape == (WIDTH[self.state_name],), "Unexpected hidden width"
                )
                x[self.state_name] = hidden[None]
                if self.policy.endswith("_cue"):
                    cue = predict((hidden[None],), self.weights["cue"])
        y = predict(blocks(x, self.policy, cue), self.weights[self.model])
        return int(choose(y, [WEIGHTS[self.index]])[0, 0])

    def step(self, probability, tick=None):
        previous = self.clock.time * CLOCK // TICK
        ready = (self.clock.time + 1) * CLOCK // TICK
        if self.policy not in ("vad", "fixed"):
            require(
                (tick is not None) == (ready > previous), "Wrong 20/80 ms feature clock"
            )
            if tick is not None:
                raw, state = tick
                require(raw.shape == (4, 42), "Expected four completed acoustic frames")
                self.ticks.append((raw.copy(), None if state is None else state.copy()))
        active, event = self.clock.step(probability)
        self.last_choice = None
        self.recent.append(probability)
        self.activity.append(active)
        if active:
            self.pending = None
        if event is not None:
            self.last_choice = self.delay(event)
            self.pending = event.stop + self.last_choice
        if self.pending == self.clock.time:
            self.pending = None
            return self.clock.time * 32
        return None
