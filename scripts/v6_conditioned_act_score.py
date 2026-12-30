from __future__ import annotations

import numpy as np

from scripts import v6_conditioned_act as reader
from scripts import v6_conditioned_act_data as language
from scripts import v6_reasoning_acts_score as prior
from scripts import v6_reasoning_acts_text as public
from scripts.v6_reasoning_acts_inputs import Recordings
from scripts.v6_reasoning_acts_panel import panel, protocol


FOCUS = ("marginal", "hard_route")
BLIND = (*FOCUS, "no_audio", "light_marginal", "opposite_query", *reader.READERS[1:])


class Joined:
    def __init__(self, key, ids):
        split = protocol()["split"]["held"]
        self.start, self.stop, self.count = split["start"], split["stop"], split["rows"]
        self.phrases = np.asarray(split["pairs"], np.int64).ravel()
        self.actor, self.phrase, self.valid = key["actor"], key["phrase"], key["valid"]
        self.bank = {"id": ids}
        self.keys = list(map(bytes, ids))
        if (
            not np.array_equal(key["bank_id"], ids) or ids.shape != (self.count, 32) or ids.dtype != np.uint8
            or len(set(self.keys)) != self.count or self.valid.dtype != np.bool_ or self.valid.shape != (self.count,)
        ):
            raise ValueError("Wrong joined membership")
        ordered = sorted(range(self.count), key=lambda i: (self.actor[i], self.phrase[i], self.keys[i]))
        self.rows = np.asarray(ordered, np.int64).reshape(-1, 3)
        actors = np.repeat(np.arange(self.start, self.stop), len(self.phrases))
        phrases = np.tile(self.phrases, self.stop - self.start)
        if (
            not (self.actor[self.rows] == actors[:, None]).all()
            or not (self.phrase[self.rows] == phrases[:, None]).all()
            or not (self.valid[self.rows] == self.valid[self.rows[:, :1]]).all()
        ):
            raise ValueError("Changed actor, phrase or completeness grid")
        self.acts = Recordings.join(self, {"id": key["id"], "act": key["act"]})
        rows = np.take_along_axis(self.rows, self.acts[self.rows].argsort(axis=1), axis=1)
        self.order = rows.reshape(self.stop - self.start, len(self.phrases), 3)
        self.selections = {
            "full": np.ones(self.order.shape[:2], bool),
            "complete": self.valid[self.order[..., 0]],
            "native_complete": self.native_complete(key["native"])[self.order[..., 0]],
        }

    donors = Recordings.donors
    native_complete = Recordings.native_complete


def align(grid, predicted):
    hashes = public.prompt_hashes()[grid.rows]
    texts, train_targets, _ = language.training_examples()
    train_rows = {bytes(k): i for i, k in enumerate(language.identities(texts))}
    train_index = np.asarray([[train_rows[bytes(k)] for k in row] for row in hashes[:6]])
    if not np.array_equal(train_targets[train_index], grid.targets[:6]):
        raise ValueError("Training targets disagree with P54C")
    ids = predicted["text_id"]
    if not np.array_equal(ids, language.identities(language.held_texts())):
        raise ValueError("Changed blind text order")
    lookup = {bytes(k): i for i, k in enumerate(ids)}
    columns = np.asarray([[lookup[bytes(k)] for k in row] for row in hashes[6:]])
    if set(train_rows) & set(lookup) or not np.array_equal(np.sort(columns.ravel()), np.arange(96)):
        raise ValueError("Overlapping or missing language examples")
    return columns


def new_decisions(data, predicted, grid):
    if not np.array_equal(predicted["id"], data.bank["id"]):
        raise ValueError("Changed prediction order")
    columns = align(grid, predicted)
    ix = columns[data.phrase.astype(np.int64) - 7]
    take = np.arange(data.count)[:, None]
    decisions = {}
    for name in BLIND:
        values = predicted[name]
        if (
            values.shape != (data.count, 96) or values.dtype != np.int8
            or (values < -2).any() or (values > 3).any()
            or not ((values == -2) == ~data.valid[:, None]).all()
        ):
            raise ValueError("Incomplete anonymous decisions")
        decisions[name] = values[take, ix]
    decisions["cyclic_posterior"] = decisions["marginal"][data.donors()]
    oracle = reader.choose(predicted["conditional.product"])[ix, data.acts[:, None]]
    decisions["true_act"] = np.where(data.valid[:, None], oracle, -2)
    tables = {k: predicted["conditional." + k][columns].reshape(96, 3, 4) for k in reader.READERS}
    text = language.diagnostics(tables, grid.targets[6:].reshape(96, 3))
    return decisions, text


def original_decisions(data, blind, grid):
    stacked = prior.validate_blind(data, blind)
    phrases = data.phrase.astype(np.int64) - 1
    truth = grid.targets[phrases[:, None], np.arange(24), data.acts[:, None]]
    old = {name: prior.winner(blind[name].mean(axis=0, dtype=np.float32)) for name in stacked}
    swap = np.empty(data.count, np.int64)
    swap[data.order] = data.order[:, :, [1, 0, 2]]
    old["question_statement_exchange"] = old["continuous"][swap]
    old["native_text"] = prior.winner(blind["native_text"])
    old["oracle_act"] = truth
    for name in ("light", "full"):
        old["parsed_" + name] = prior._policy(grid.parsed[phrases], blind[name])
    return {k: np.where(data.valid[:, None], values, -2) for k, values in old.items()}, truth


def paired(strict, selected):
    scores = {k: prior._measurement(bits, selected)[1] for k, bits in strict.items()}
    mask = selected[:, :, None, None]
    output = {}
    for focus in FOCUS:
        renamed = {"continuous": scores[focus], **{"vs." + k: v for k, v in scores.items() if k != focus}}
        effects = prior._effects(renamed)
        pairs = {}
        for other, bits in strict.items():
            if other == focus:
                continue
            wins = int((strict[focus] & ~bits & mask).sum())
            losses = int((~strict[focus] & bits & mask).sum())
            pairs[other] = {**effects["vs." + other], "wins": wins, "losses": losses, "n": int(mask.sum()) * 4}
        output[focus] = pairs
    return output


def score(data, blind, predicted, reference, plan):
    grid = panel()
    decisions, text = new_decisions(data, predicted, grid)
    original, truth = original_decisions(data, blind, grid)
    registered = plan["grading"]
    reports = {}
    for name, selected in data.selections.items():
        counts = [int(selected.any(1).sum()), int(selected.sum()), int(selected.sum()) * 4, int(selected.sum()) * 72]
        if (
            counts != registered["masks"][name]
            or counts != [reference[name][k] for k in registered["mask_fields"]]
            or set(original) != set(reference[name]["metrics"])
        ):
            raise ValueError("Changed P54C panel or reference arms")
        metrics, strict = {}, {}
        for arm, answers in {**decisions, **original}.items():
            cube = answers[data.order].reshape(*data.order.shape, 2, 2, 2, 3)
            hits = (answers == truth)[data.order].reshape(cube.shape)
            detail, strict[arm] = prior._detail(hits, cube, selected, data.phrases)
            if arm in original:
                if detail != reference[name]["metrics"][arm]:
                    raise ValueError(f"Reference drift for {arm} on {name}")
            else:
                metrics[arm] = detail
        reports[name] = {
            **dict(zip(registered["mask_fields"], counts, strict=True)),
            "metrics": metrics, "paired": paired(strict, selected),
            "reference_strict4": {k: reference[name]["metrics"][k]["strict4"] for k in original},
        }
    return {"text": text, "panels": reports}
