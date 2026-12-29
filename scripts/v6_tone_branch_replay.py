import numpy as np
import torch

from inkling_duplex.tone_branch import BOUND, RANK, RESERVED, VOCAB, WIDTH, ToneBranch
from scripts import v6_tone_branch_data as data


ARMS = ("branch", "rotated")
QUERIES = 73
CAP = 192
FREE = (QUERIES, 4)
FORCED = (*FREE, 4)
MEAN_LIMIT = 1e-4
DENSE_LIMIT = 1e-4
DELTA_LIMIT = 1e-4
FP64_LIMIT = 1e-12
BASE = data.FIELDS.keys() | {"anchor", "lengths", "slot"}
OUTPUTS = {"context", *ARMS, *(a + "_delta" for a in ARMS)}
PATH_OUTPUTS = OUTPUTS | {a + "_choices" for a in ARMS}


def _keys(name, table, expected):
    if (
        not isinstance(table, dict)
        or table.keys() != expected
        or any(type(k) is not str for k in table)
    ):
        raise ValueError(f"Unexpected {name} fields")


def _error(name, actual, expected, limit):
    error = float(np.abs(actual - expected).max(initial=0))
    if not np.isfinite(error) or error > limit:
        raise ValueError(f"{name} absolute error {error} exceeds {limit}")
    return error


def _models(models):
    _keys("controller", models, set(ARMS))
    shapes = {"state": (RANK, WIDTH), "token": (RANK, WIDTH), "code": (4, RANK)}
    for model in models.values():
        if type(model) is not ToneBranch or model.training:
            raise ValueError("Expected ToneBranch in evaluation mode")
        params = dict(model.named_parameters())
        if params.keys() != shapes.keys() or any(
            x.requires_grad
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.layout != torch.strided
            or x.shape != shapes[k]
            or not torch.isfinite(x).all()
            for k, x in params.items()
        ):
            raise ValueError("Expected finite frozen FP32 CPU controller weights")


def _shifts(table, arm):
    delta = table[arm + "_delta"]
    valid = table["valid"]
    data._array(arm + "_delta", delta, np.float64, valid.shape)
    if (np.abs(delta) > BOUND).any() or delta[..., 0].any() or delta[~valid].any():
        raise ValueError("Only real nonwinner shifts may be nonzero and bounded")
    return delta


def _shared_features(teacher, paths):
    embeddings = {}
    for table in (teacher, paths):
        real = table["valid"] & (table["step"][..., None] >= 0)
        for index in zip(*np.nonzero(real), strict=True):
            vector = table["embeddings"][index]
            stored = embeddings.setdefault(int(table["ids"][index]), vector)
            if not np.array_equal(stored, vector):
                raise ValueError("The same token has different frozen output embeddings")
    states = {}
    for q, c, r in zip(*np.nonzero(teacher["step"] >= 0), strict=True):
        key = (q, r, teacher["step"][q, c, r])
        vector = teacher["hidden"][q, c, r]
        if not np.array_equal(states.setdefault(key, vector), vector):
            raise ValueError("Teacher codes must share the same decoder state at the same position")


def _reference(teacher, reference, targets, active):
    token = reference["token_logp"]
    data._array("token_logp", token, np.float32, (*FORCED, CAP))
    if (token > 1e-5).any() or ((targets[:, None] == -1) & (token != 0)).any():
        raise ValueError("Expected original token log probabilities with exact zero padding")
    if not np.array_equal(teacher["context"], teacher["anchor"]):
        raise ValueError("Teacher context must copy the original FP32 anchor exactly")
    means = token.sum(-1, dtype=np.float64) / teacher["lengths"][:, None]
    mean_error = _error("Context mean", teacher["context"], means, MEAN_LIMIT)

    q, c, r = np.nonzero(active)
    step = teacher["step"][active]
    slot = teacher["slot"][active]
    gold = token[q, c, r, step].astype(np.float64)
    logp = teacher["logp"][active]
    valid = teacher["valid"][active]
    hit = slot >= 0
    candidate_error = _error(
        "Candidate log probability", logp[hit, slot[hit]], gold[hit], DENSE_LIMIT
    )
    last = valid.sum(-1) - 1
    lexical = targets[q, r, step] < RESERVED
    ceiling = logp[np.arange(len(q)), np.where(lexical | (last == 3), last, 0)]
    residual = 1 - (np.exp(logp) * valid).sum(-1)
    if (
        ((gold > ceiling + DENSE_LIMIT) & ~hit).any()
        or ((np.exp(gold - DENSE_LIMIT) > residual + FP64_LIMIT) & ~hit).any()
    ):
        raise ValueError("Outside target exceeds its available probability mass or rank")
    return {"mean_max_abs": mean_error, "candidate_max_abs": candidate_error}


def _teacher(teacher, reference, targets, stops, ordinary):
    _keys("teacher", teacher, BASE | OUTPUTS)
    data._array("targets", targets, np.int64, (*FREE, CAP))
    if ((targets >= RESERVED) & (targets != stops[0])).any():
        raise ValueError("Expected lexical targets ending in the canonical stop")
    active, _ = data._teacher({k: teacher[k] for k in BASE}, targets, stops, ordinary)
    for arm in ("context", *ARMS):
        data._array(arm, teacher[arm], np.float64, FORCED)
        if (teacher[arm] > 0).any():
            raise ValueError("A corrected mean cannot be positive")
    return data._routes(teacher, active) | _reference(teacher, reference, targets, active)


def _choices(paths, delta, arm):
    scores = np.where(paths["valid"], paths["logp"] + delta, -np.inf)
    tied = scores == scores.max(axis=-1, keepdims=True)
    selected = np.where(tied, paths["ids"], VOCAB).argmin(-1)
    if not np.array_equal(selected, paths[arm + "_choices"]):
        raise ValueError(f"{arm} did not select the highest adjusted score with ID tie break")
    return selected


def _paths(paths, reference, stops, ordinary):
    _keys("paths", paths, data.FIELDS.keys() | PATH_OUTPUTS)
    active = data._sites(paths, FREE, PATH_OUTPUTS, ordinary, CAP)
    data._array("generated", reference["generated"], np.int64, (*FREE, CAP))
    for name in ("context", *ARMS):
        data._array(name, paths[name], np.int64, (*FREE, CAP))
        data._content(paths[name], stops, VOCAB)
    anchor = paths["context"]
    if not np.array_equal(anchor, reference["generated"]):
        raise ValueError("Original context generation changed")
    q, c = np.nonzero(active)
    step = paths["step"][active]
    if not np.array_equal(anchor[q, c, step], paths["ids"][q, c, 0]):
        raise ValueError("Greedy anchor did not emit the recorded winner")
    prefix = np.arange(CAP) < paths["step"][..., None]
    for arm in ARMS:
        data._array(arm + "_choices", paths[arm + "_choices"], np.int64, FREE)
        selected = _choices(paths, _shifts(paths, arm), arm)
        emitted = paths[arm]
        if (
            ((emitted != anchor) & prefix).any()
            or not np.array_equal(emitted[q, c, step], paths["ids"][q, c, selected[active]])
            or not np.array_equal(emitted[selected == 0], anchor[selected == 0])
        ):
            raise ValueError(f"Changed {arm} prefix, pivot, or unchanged trajectory")
    same = paths["branch_choices"] == paths["rotated_choices"]
    if not np.array_equal(paths["branch"][same], paths["rotated"][same]):
        raise ValueError("Identical choices must give identical continuations")
    return data._routes(paths, active)


def _corrected(teacher, delta):
    mass = np.exp(teacher["logp"]) * teacher["valid"]
    normalizer = np.log1p((mass * np.expm1(delta)).sum(-1))
    slot = teacher["slot"]
    shift = np.take_along_axis(delta, slot.clip(min=0)[..., None], axis=-1)[..., 0]
    change = np.where(slot < 0, 0, shift) - normalizer
    if (np.abs(change) > 2 * BOUND + FP64_LIMIT).any():
        raise ValueError("Full sequence correction exceeds ln(4)")
    return teacher["context"] + change / teacher["lengths"][:, None]


def _predict(model, table):
    shape = table["step"].shape
    codes = torch.arange(4, device="cpu").view(1, 4, *([1] * (len(shape) - 2))).expand(shape)
    delta = model(
        data._tensor(table["hidden"]),
        data._tensor(table["embeddings"]),
        codes,
        data._tensor(table["valid"]),
    ).numpy()
    data._array("CPU shifts", delta, np.float64, table["valid"].shape)
    return delta


def _replay_arm(teacher, paths, arm, model):
    stored = _shifts(teacher, arm)
    identity = ~stored.any(-1)
    if not np.array_equal(teacher[arm][identity], teacher["context"][identity]):
        raise ValueError("A zero correction must preserve the exact teacher mean")
    stored_error = _error(
        "Stored correction", teacher[arm], _corrected(teacher, stored), FP64_LIMIT
    )
    forced = _predict(model, teacher)
    free = _predict(model, paths)
    _choices(paths, free, arm)
    return {
        "changed": int(np.count_nonzero(paths[arm + "_choices"])),
        "teacher_delta_max_abs": _error("Teacher shifts", stored, forced, DELTA_LIMIT),
        "path_delta_max_abs": _error("Path shifts", paths[arm + "_delta"], free, DELTA_LIMIT),
        "stored_mean_max_abs": stored_error,
        "cpu_mean_max_abs": _error(
            "CPU correction", teacher[arm], _corrected(teacher, forced), MEAN_LIMIT
        ),
    }


@torch.inference_mode()
def replay(teacher, paths, reference, targets, models, stops):
    if (
        not isinstance(stops, list)
        or any(type(x) is not int for x in stops)
        or stops != [248046, 248044]
    ):
        raise ValueError("Changed P37 stop IDs or order")
    _keys("reference", reference, {"token_logp", "generated"})
    _models(models)
    ordinary = np.arange(VOCAB) < RESERVED
    forced = _teacher(teacher, reference, targets, stops, ordinary)
    free = _paths(paths, reference, stops, ordinary)
    _shared_features(teacher, paths)
    return {
        "queries": QUERIES,
        "cap": CAP,
        "paths": free["rows"] * (len(ARMS) + 1),
        "teacher": forced,
        "rollout": free,
        "arms": {arm: _replay_arm(teacher, paths, arm, models[arm]) for arm in ARMS},
    }
