from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix

from scripts.reasoning_direct_store import digest, encode, parse, require, sha
from scripts.reasoning_styletalk_model import AXES, NAMES, features
from scripts.v6_style_keys_data import Queries, Training


ACOUSTIC = ("duration", "contour", "mean", "spread")
LAYOUT = dict(zip((*ACOUSTIC, "causal42"), (1, 14, 320, 320, 84), strict=True))
CUTS = np.cumsum([len(x) for x in AXES])[:-1]
ARMS = ("full", "soft", "emotion", "hard_emotion", "speed", "volume", "duration", "contour",
        "causal42", "low", "pooled", "additive", "shuffled", "no_audio", "text")
ORACLES = ("true_style", "true_full", "true_emotion", "true_speed")
BASE = {"full": "soft", "low": "soft", "pooled": "soft", "true_full": "true_style"}
EXTRA = {
    "full": ACOUSTIC, "low": ACOUSTIC[:2], "pooled": ACOUSTIC[2:],
    "additive": ACOUSTIC, "shuffled": ACOUSTIC, "true_full": ACOUSTIC,
}


def vocabulary(items, limit):
    counts = Counter(k for item in items for k in features(item))
    ordered = sorted((k for k, n in counts.items() if n >= 2), key=lambda k: (-counts[k], k))[:limit]
    require(bool(ordered), "empty_dictionary")
    idf = 1.0 + np.log((1.0 + len(items)) / (1.0 + np.array([counts[k] for k in ordered])))
    return np.frombuffer(encode(ordered), np.uint8), idf


def vectorize(items, terms, idf):
    index = {tuple(t): i for i, t in enumerate(parse(terms.tobytes()))}
    require(len(index) == len(idf), "dictionary_size")
    rows, cols, values = [0], [], []
    covered = total = 0
    for item in items:
        for key, count in features(item).items():
            total += count
            if key in index:
                covered += count
                cols.append(index[key])
                values.append(np.log1p(count))
        rows.append(len(cols))
    x = csr_matrix((values, cols, rows), shape=(len(items), len(index)), dtype=np.float64)
    x.data *= idf[x.indices]
    norm = np.sqrt(x.multiply(x).sum(axis=1).A1)
    x.data /= np.repeat(np.where(norm > 0, norm, 1), np.diff(x.indptr))
    return x, dict(total=total, covered=covered, empty=int((norm == 0).sum()))


def principal(x, width):
    if isinstance(x, csr_matrix):
        gram = (x @ x.T).toarray()
        offset = gram.mean(axis=0)
        gram -= offset
        gram -= offset[:, None]
        gram += offset.mean()
    else:
        centered = x - x.mean(axis=0)
        gram = centered.T @ centered
    start = max(len(gram) - width, 0)
    values, vectors = eigh(gram, subset_by_index=(start, len(gram) - 1), overwrite_a=True)
    keep = values > max(1e-10, values.max() * 1e-10)
    basis = vectors[:, keep][:, ::-1]
    if isinstance(x, csr_matrix):
        basis = x.T @ (basis - basis.mean(axis=0))
        basis /= np.sqrt(values[keep][::-1])
    if basis.shape[1]:
        pivots = np.abs(basis).argmax(axis=0)
        basis *= np.sign(basis[pivots, np.arange(len(pivots))])
    return np.pad(basis, ((0, 0), (0, width - basis.shape[1])))


def scale(x):
    sd = x.std(axis=0)
    active = sd > 1e-8
    return np.stack((x.mean(axis=0), np.divide(1.0, sd, where=active, out=np.zeros_like(sd))))


def normalized(x, stats):
    return np.clip((x - stats[0]) * stats[1], -6, 6) / np.sqrt(x.shape[1])


def stack(parts, fields):
    return np.column_stack([parts[name] for name in fields]) / np.sqrt(len(fields))


def ridge(x, y, penalty=16.0):
    mu = x.mean(axis=0)
    outcome = y.mean(axis=0)
    centered = x - mu
    gram = centered.T @ centered
    gram.flat[::1 + len(gram)] += penalty
    weights = solve(gram, centered.T @ (y - outcome), assume_a="pos", overwrite_a=True)
    return np.vstack((outcome - mu @ weights, weights))


def apply(x, weights):
    return x @ weights[1:] + weights[0]


def categorical(labels):
    return np.column_stack([np.eye(len(axis))[col] for axis, col in zip(AXES, labels.T, strict=True)])


def acoustic(audio, stats):
    blocks = np.split(audio, np.cumsum(list(LAYOUT.values()))[:-1], axis=1)
    result = {}
    offset = 0
    for (name, width), x in zip(LAYOUT.items(), blocks, strict=True):
        require(x.shape[1] == width, "block_width")
        result[name] = normalized(x, stats[:, offset:offset + width])
        offset += width
    return result


def profile(audio, targets):
    stats = scale(audio)
    x = stack(acoustic(audio, stats), ACOUSTIC)
    return stats, ridge(x, targets, 1.0)


def probabilities(blocks, weights):
    values = np.clip(apply(stack(blocks, ACOUSTIC), weights), 0.01, 1.0)
    return np.column_stack([x / x.sum(axis=1, keepdims=True) for x in np.split(values, CUTS, axis=1)])


def folds(roots):
    return np.array([int(digest(["P80_oof", root]), 16) % 5 for root in roots])


def crossfit(audio, roots, targets):
    which = folds(roots)
    out = np.zeros_like(targets)
    for fold in range(5):
        test = which == fold
        require(test.any() and (~test).any(), "missing_fold")
        stats, weights = profile(audio[~test], targets[~test])
        out[test] = probabilities(acoustic(audio[test], stats), weights)
    return out


def derangement(roots, groups, allowed):
    n = len(roots)
    order, ok = np.arange(n), np.zeros(n, bool)
    strata = defaultdict(list)
    for i, (key, keep) in enumerate(zip(groups, allowed, strict=True)):
        if keep:
            strata[key].append(i)
    for members in strata.values():
        ids = sorted(members, key=lambda i: (roots[i], i))
        shift = max(Counter(roots[i] for i in ids).values())
        if shift * 2 <= len(ids):
            order[ids] = np.roll(ids, shift)
            ok[ids] = True
    require(np.array_equal(np.sort(order), np.arange(n))
            and all(roots[i] != roots[order[i]] and groups[i] == groups[order[i]]
                    for i in np.flatnonzero(ok)), "donor_crossing")
    return order, ok


@dataclass(frozen=True)
class Keys:
    context: np.ndarray
    posterior: np.ndarray
    blocks: dict[str, np.ndarray]
    valid: np.ndarray


def scaled_blocks(state, raw, posterior, truth=None):
    fields = dict(zip(NAMES, np.split(posterior, CUTS, axis=1), strict=True))
    fields["hard_emotion"] = np.eye(len(AXES[0]))[fields["emotion"].argmax(axis=1)]
    if truth is not None:
        fields.update(zip(("true_" + k for k in NAMES), np.split(truth, CUTS, axis=1), strict=True))
    for key in ("mean", "spread"):
        fields[key] = raw[key] @ state["basis_" + key]
    return fields


def project(state, raw, posterior, truth=None):
    fields = scaled_blocks(state, raw, posterior, truth)
    return raw | {k: normalized(x, state["scale_" + k]) for k, x in fields.items()}


def keys(state, queries: Queries):
    x, _ = vectorize(queries.words, state["context_terms"], state["context_idf"])
    h = normalized(x @ state["context_basis"], state["context_scale"])
    raw = acoustic(queries.audio, state["audio_scale"])
    q = probabilities(raw, state["style_weights"])
    values = project(state, raw, q)
    for block in (q, *values.values()):
        block[~queries.valid] = 0.0
    return Keys(h, q, values, queries.valid)


def product(h, x, *, interaction=True):
    if not interaction:
        return x
    crossed = np.einsum("ij,ik->ijk", h, x).reshape(len(h), -1)
    return np.column_stack((x, 0.5 * crossed))


def design(arm, h, blocks):
    if arm in ("true_full", "true_style"):
        fields = tuple("true_" + k for k in NAMES)
    elif arm in ("soft", *EXTRA):
        fields = NAMES
    else:
        fields = (arm,)
    main = product(h, stack(blocks, fields), interaction=arm != "additive")
    if arm not in EXTRA:
        return main, None
    extra = product(h, stack(blocks, EXTRA[arm]), interaction=arm != "additive")
    return main, extra


def fit(training: Training):
    source = training.queries
    truth = categorical(training.styles)
    held_out = crossfit(source.audio, training.roots, truth)
    state = {}
    state["audio_scale"], state["style_weights"] = profile(source.audio, truth)
    raw = acoustic(source.audio, state["audio_scale"])
    for key in ("mean", "spread"):
        state["basis_" + key] = principal(raw[key], 12)
    for key, x in scaled_blocks(state, raw, held_out, truth).items():
        state["scale_" + key] = scale(x)
    blocks = project(state, raw, held_out, truth)
    state["context_terms"], state["context_idf"] = vocabulary(source.words, 8192)
    state["reply_terms"], state["reply_idf"] = vocabulary(training.replies, 2048)
    context, _ = vectorize(source.words, state["context_terms"], state["context_idf"])
    state["context_basis"] = principal(context, 8)
    scores = context @ state["context_basis"]
    state["context_scale"] = scale(scores)
    h = normalized(scores, state["context_scale"])
    replies, _ = vectorize(training.replies, state["reply_terms"], state["reply_idf"])
    y = replies.toarray()
    state["text"] = ridge(h, y)
    y -= apply(h, state["text"])
    fold = folds(training.roots)
    order, ok = derangement(training.roots, fold, source.valid)
    require(ok.all(), "unavailable_training_derangement")
    for arm in (*ARMS, *ORACLES):
        if arm in ("no_audio", "text"):
            continue
        inputs = {k: v[order] for k, v in blocks.items()} if arm == "shuffled" else blocks
        first, second = design(arm, h, inputs)
        name = BASE.get(arm, arm)
        if name not in state:
            state[name] = ridge(first, y)
        if second is not None:
            nuisance = np.column_stack((h, first))
            correction = state[arm + "_project"] = ridge(nuisance, second, 1e-5)
            residual = second - apply(nuisance, correction)
            state[arm + "_extra"] = ridge(residual, y - apply(first, state[name]))
    require(all(np.isfinite(x).all() for x in state.values()), "non_finite_fit")
    return state, {
        "training": len(y), "groups": len(set(training.roots)), "fold_rows": np.bincount(fold).tolist(),
        "fold_groups": [len(set(np.asarray(training.roots)[fold == k])) for k in range(5)],
        "oof_sha256": sha(held_out.tobytes()), "shuffle_sha256": sha(order.tobytes()),
        "context_words_and_bigrams": context.shape[1], "reply_words_and_bigrams": y.shape[1],
        "bytes": sum(v.nbytes for v in state.values()),
    }


def readout(state, keys: Keys, arm):
    require(arm in (*ARMS, *ORACLES), "unknown_arm")
    h = keys.context
    if arm == "no_audio":
        return np.zeros((len(h), len(state["reply_idf"])))
    if arm == "text":
        return apply(h, state["text"])
    main, extra = design(arm, h, keys.blocks)
    output = apply(main, state[BASE.get(arm, arm)])
    if extra is not None:
        residual = extra - apply(np.column_stack((h, main)), state[arm + "_project"])
        output += apply(residual, state[arm + "_extra"])
    output[~keys.valid] = 0.0
    require(np.isfinite(output).all(), "non_finite_prediction")
    return output


def predict(state, queries: Queries):
    x = keys(state, queries)
    return {"posterior": x.posterior, **{arm: readout(state, x, arm) for arm in ARMS}}
