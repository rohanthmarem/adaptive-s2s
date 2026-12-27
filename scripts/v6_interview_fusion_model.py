from __future__ import annotations

import numpy as np

from scripts.v6_interview_fusion_data import AUDIO, CFG, SELECTED, groups, require

MODEL = CFG["model"]
BASE_GRID = MODEL["tune_text"]
AUX_GRID = MODEL["tune_aux"]
RANK_GRID = CFG["rank_sensitivity"]["penalty"]
SHIFTS = ("roll", "matched", "video")


def product(a, b):
    return np.einsum("ij,jk->ik", a, b, optimize=False)


def multiply_rows(x, vector):
    return np.einsum("ij,j->i", x, vector, optimize=False)


def solve_checked(system, target):
    upper = system.copy()
    solution = target.copy()
    for i in range(len(solution)):
        require(upper[i, i] > 0, "Nonpositive Hessian pivot")
        tail = slice(i + 1, None)
        factor = upper[tail, i] / upper[i, i]
        upper[tail, tail] -= factor[:, None] * upper[i, tail]
        solution[tail] -= factor * solution[i]
    for i in reversed(range(len(solution))):
        tail = slice(i + 1, None)
        solution[i] = (solution[i] - np.sum(upper[i, tail] * solution[tail])) / upper[
            i, i
        ]
    error = multiply_rows(system, solution) - target
    require(np.max(np.abs(error)) < 1e-10, "Unstable linear system")
    return solution


def masses(speakers):
    names, index, counts = np.unique(speakers, return_inverse=True, return_counts=True)
    return 1.0 / (len(names) * counts[index])


def normalize(x, w, clip=8):
    train = x[: len(w)]
    mean = np.einsum("i,i...->...", w, train, optimize=False)
    std = np.sqrt(np.einsum("i,i...->...", w, np.square(train - mean), optimize=False))
    return np.clip((x - mean) / np.where(std > 1e-10, std, 1.0), -clip, clip)


def design(clips, idx, w, duration):
    t = clips.words[idx]
    raw = [t, np.abs(t), np.maximum(t - 2, 0), np.maximum(-t - 2, 0)]
    if duration:
        log_duration = normalize(np.log(clips.seconds[idx]), w)
        raw += [log_duration, log_duration**2, log_duration * np.tanh(t / 2)]
    return np.column_stack((np.ones(len(t)), normalize(np.column_stack(raw), w)))


def orthonormal_basis(base, w):
    n = len(w)
    q = np.zeros_like(base)
    width = 0
    for column in base.T:
        v = column.copy()
        if width:
            for _ in range(2):
                coeff = multiply_rows(q[:n, :width].T, w * v[:n])
                v -= multiply_rows(q[:, :width], coeff)
        length = np.sqrt(np.sum(w * v[:n] ** 2))
        if length > np.finfo(float).eps * n:
            q[:, width] = v / length
            width += 1
    return q[:, :width]


def project(base, features, w, q=None):
    n = len(w)
    if q is None:
        q = orthonormal_basis(base, w)
    beta = product(q[:n].T, w[:, None] * features[:n])
    residual = features - product(q, beta)
    require(
        np.max(np.abs(product(base[:n].T, w[:, None] * residual[:n]))) < 1e-10,
        "Unstable projection",
    )
    return normalize(residual, w)


def conditional(v, t):
    a, b = np.triu_indices(v.shape[1])
    return np.column_stack((v, v * np.tanh(t[:, None] / 2), v[:, a] * v[:, b]))


def blocks(clips, idx, w, base, duration, substitutions):
    q = orthonormal_basis(base, w)

    def residuals(features):
        return project(base, features, w, q)

    t = clips.words[idx]
    voice = clips.voice[SELECTED][idx]
    if substitutions:
        size = (len(idx) - len(w)) // (1 + len(SHIFTS))
        for i, key in enumerate(SHIFTS):
            start = len(w) + (i + 1) * size
            voice[start : start + size] = clips.voice[key][idx[start : start + size]]
    v = normalize(voice, w, 5)
    full = conditional(v, t)
    if duration:
        yield "duration_fusion", residuals(full)
        return
    yield "fusion", residuals(full)
    yield "valence", residuals(conditional(v[:, :1], t))
    yield "linear", residuals(v)
    for name, key in (
        ("v5_fusion", "v5"),
        ("frames", "acoustic_frames"),
        ("roll_fit", "roll"),
        ("matched_fit", "matched"),
    ):
        shifted = normalize(clips.voice[key][idx], w, 5)
        yield name, residuals(conditional(shifted, t))
    centers = np.arange(-5.5, 6.0)
    yield "text_flexible", residuals(np.exp(-0.5 * (t[:, None] - centers) ** 2))
    extra = [normalize(clips.voice[k][idx], w, 5) for k in AUDIO if k != SELECTED]
    yield "bank", residuals(np.column_stack([full, *extra]))


def log_normalizer(logits):
    return np.logaddexp(0, np.logaddexp(logits[:, 0], logits[:, 1]))


def probabilities(logits):
    return np.exp(
        np.column_stack((logits[:, 0], np.zeros(len(logits)), logits[:, 1]))
        - log_normalizer(logits)[:, None]
    )


def targets(y):
    return np.column_stack((y == 0, y == 2)).astype(float)


def nll(logits, y, w):
    return float(
        np.sum(w * (log_normalizer(logits) - (logits * targets(y)).sum(axis=1)))
    )


def solve(x, y, w, ridge, offset=None):
    n, d = len(y), x.shape[1]
    require(len(w) == n and n and ridge > 0, "Invalid training design")
    train = x[:n]
    gold = targets(y)
    penalty = np.full(d, float(ridge))
    if offset is None:
        penalty[0] = 0.0
        offset = np.zeros((len(x), 2))
        require(len(np.unique(y)) == 3, "Three training classes required")
    coef = np.zeros((2, d))

    def objective(b):
        logits = offset[:n] + product(train, b.T)
        loss = log_normalizer(logits) - (gold * logits).sum(axis=1)
        return float(np.sum(w * loss) + 0.5 * (penalty * b**2).sum())

    for _ in range(60):
        logits = offset[:n] + product(train, coef.T)
        p = np.exp(logits - log_normalizer(logits)[:, None])
        gradient = product(((p - gold) * w[:, None]).T, train) + penalty * coef
        if np.max(np.abs(gradient)) < 1e-8:
            return offset + product(x, coef.T)

        def moment(weights):
            return product(train.T, (w * weights)[:, None] * train)

        left, right = p.T
        mixed = moment(-left * right)
        hessian = np.block(
            [[moment(left * (1 - left)), mixed], [mixed, moment(right * (1 - right))]]
        )
        hessian.flat[:: 2 * d + 1] += np.tile(penalty, 2)
        step = solve_checked(hessian, gradient.ravel()).reshape(coef.shape)
        old = objective(coef)
        rate = 1.0
        slope = float((gradient * step).sum())
        while objective(coef - rate * step) > old - 1e-4 * rate * slope + 1e-15:
            rate *= 0.5
            require(rate > 1e-10, "Softmax line search failed")
        coef -= rate * step
    raise ValueError("Softmax did not converge")


def pair_rows(speaker, y):
    rows = []
    for group in groups(speaker):
        i, j = np.where(y[group, None] < y[None, group])
        if len(i):
            rows.append((group[i], group[j]))
    require(rows, "No unequal within-speaker pairs")
    return rows


def rank_step(x, t, pairs):
    d = x.shape[1]
    hessian = np.zeros((d, d))
    gradient = np.zeros(d)
    for i, j in pairs:
        delta = x[j] - x[i]
        q = np.exp(-np.logaddexp(0, t[j] - t[i]))
        weight = 1 / (len(i) * len(pairs))
        gradient += weight * multiply_rows(delta.T, q)
        hessian += weight * product(delta.T, (q * (1 - q))[:, None] * delta)
    return np.column_stack(
        [
            t
            if ridge is None
            else t
            + multiply_rows(x, solve_checked(hessian + ridge * np.eye(d), gradient))
            for ridge in RANK_GRID
        ]
    )


def rank_value(forecasts, pairs):
    return np.mean(
        [
            (0.5 + 0.5 * np.sign(forecasts[j] - forecasts[i])).mean(axis=0)
            for i, j in pairs
        ],
        axis=0,
    )


def inner_splits(folds):
    for validation in np.unique(folds):
        yield np.flatnonzero(folds != validation), np.flatnonzero(folds == validation)


def tune_base(clips, y, splits, duration):
    losses = np.zeros(len(BASE_GRID))
    for train, valid in splits:
        idx = np.r_[train, valid]
        w = masses(clips.speaker[train])
        valid_w = masses(clips.speaker[valid])
        base = design(clips, idx, w, duration)
        for k, ridge in enumerate(BASE_GRID):
            scores = solve(base, y[train], w, ridge)[len(train) :]
            losses[k] += nll(scores, y[valid], valid_w)
    return losses / len(splits)


def train_fold(clips, y, duration):
    splits = list(inner_splits(clips.fold[: len(y)]))
    base_name = "duration_text" if duration else "text"
    base_loss = tune_base(clips, y, splits, duration)
    base_ridge = BASE_GRID[int(np.argmin(base_loss))]
    chosen = {base_name: base_ridge}
    forecasts = {}
    validation = {base_name: base_loss.tolist()}
    ranking = {}
    losses = {}
    for stage, (train, valid) in enumerate(
        [*splits, (np.arange(len(y)), np.arange(len(y), len(clips.words)))]
    ):
        final = stage == len(splits)
        shifts = final and not duration
        n = len(train)
        hold = slice(n, n + len(valid))
        idx = np.r_[train, np.tile(valid, 1 + len(SHIFTS) if shifts else 1)]
        w = masses(clips.speaker[train])
        base = design(clips, idx, w, duration)
        offset = solve(base, y[train], w, base_ridge)
        if final:
            forecasts[base_name] = probabilities(offset[hold])
            for name, values in losses.items():
                validation[name] = (values / len(splits)).tolist()
                chosen[name] = AUX_GRID[int(np.argmin(values))]
            for name, values in ranking.items():
                validation[name] = (values / len(splits)).tolist()
                chosen[name] = RANK_GRID[int(np.argmax(values))]
        else:
            valid_w = masses(clips.speaker[valid])
        rank_inputs = {} if duration else {"rank_text": base[:, 1:]}
        for name, x in blocks(clips, idx, w, base, duration, shifts):
            if name in ("fusion", "roll_fit"):
                key = "rank_fusion" if name == "fusion" else "rank_roll"
                rank_inputs[key] = np.column_stack((base[:, 1:], x))
            if not final:
                row = losses.setdefault(name, np.zeros(len(AUX_GRID)))
                for k, ridge in enumerate(AUX_GRID):
                    logits = (
                        offset
                        if ridge is None
                        else solve(x, y[train], w, ridge, offset)
                    )
                    row[k] += nll(logits[hold], y[valid], valid_w)
                continue
            ridge = chosen[name]
            logits = offset if ridge is None else solve(x, y[train], w, ridge, offset)
            forecasts[name] = probabilities(logits[hold])
            if name == "fusion":
                forced = solve(x, y[train], w, MODEL["forced_auxiliary"], offset)
                forecasts["forced"] = probabilities(forced[hold])
                for shift, part in zip(
                    SHIFTS, np.split(logits[hold.stop :], len(SHIFTS)), strict=True
                ):
                    forecasts[shift + "_test"] = probabilities(part)
        if not duration:
            train_pairs = pair_rows(clips.speaker[train], y[train])
            if not final:
                valid_pairs = pair_rows(clips.speaker[valid], y[valid])
            for key, x in rank_inputs.items():
                options = rank_step(x, clips.words[idx], train_pairs)[hold]
                if final:
                    forecasts[key] = options[:, RANK_GRID.index(chosen[key])]
                else:
                    ranking.setdefault(key, np.zeros(len(RANK_GRID)))[:] += rank_value(
                        options, valid_pairs
                    )
    return forecasts, chosen, validation


def held_out(clips, y, number):
    train = np.flatnonzero(clips.fold != number)
    valid = np.flatnonzero(clips.fold == number)
    require(len(train) and len(valid), "Empty split")
    ordered = clips.subset(np.r_[train, valid])
    for ids in (ordered.speaker, ordered.recording):
        require(
            all(len(set(ordered.fold[group])) == 1 for group in groups(ids)),
            "Fold overlap",
        )
    result = {}
    selected = {}
    validation = {}
    for duration in (False, True):
        pred, penalties, curves = train_fold(ordered, y[train], duration)
        result.update(pred)
        selected.update(penalties)
        validation.update(curves)
    return valid, result, selected, validation


def crossfit(clips, y):
    forecasts = {}
    choices = []
    curves = []
    seen = np.zeros(len(y), dtype=int)
    for fold in np.unique(clips.fold):
        valid, result, selected, validation = held_out(clips, y, fold)
        choices.append(selected)
        curves.append(validation)
        seen[valid] += 1
        for name, pred in result.items():
            if name not in forecasts:
                forecasts[name] = np.full((len(y), *pred.shape[1:]), np.nan)
            forecasts[name][valid] = pred
    require(
        (seen == 1).all() and all(np.isfinite(v).all() for v in forecasts.values()),
        "Incomplete OOF table",
    )
    return forecasts, choices, curves
