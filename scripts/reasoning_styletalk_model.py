from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise, permutations

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax

from scripts.reasoning_direct_store import digest, file_hash, read, require, save, sha
from scripts.reasoning_styletalk import canonical

AXES = (
    ("neutral", "cheerful", "sad", "friendly", "unfriendly"),
    ("slow", "normal", "fast"),
    ("quiet", "normal", "loud"),
)
NAMES = ("emotion", "speed", "volume")
REVERSE = ((0, 2, 1, 4, 3), (2, 1, 0), (2, 1, 0))
BLOCKS = ("timing", "pitch_level_clock", "explicit_contour", "causal42", "static32", "small", "wide")
PRIORITY = tuple(f"{name}_{method}" for name in ("timing", "explicit_contour", "causal42")
                 for method in ("soft", "hard"))
SOLVER = dict(maxiter=300, maxcor=5, ftol=1e-9, gtol=1e-6)
EPS = 1e-10
MIX = .01
ROTATED = "circular_train_labels"
BREAKS = np.cumsum(list(map(len, AXES)))[:-1]
SPEAKER = re.compile(r"(?<!\S)([AB])\s*:\s*")
TAGGED = re.compile(r"(?<!\w)([AB])\s*(?:\([^()]*\)|\[[^\[\]]*\])\s*:\s*")
TOKEN = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class Words:
    history: str
    current: str


@dataclass(frozen=True)
class Choice:
    posterior: tuple
    lexical: float
    unigram: float


@dataclass(frozen=True)
class Listening:
    prior: tuple
    audio: dict


def turns(item):
    if isinstance(item, Words):
        history = TAGGED.sub(r"\1: ", canonical(item.history))
        markers = list(SPEAKER.finditer(history))
        if markers and markers[0].start() == 0:
            for i, marker in enumerate(markers):
                stop = markers[i + 1].start() if i + 1 < len(markers) else len(history)
                yield marker[1], history[marker.end():stop]
        else:
            yield "H", history
        yield "C", utterance(item.current)
    else:
        require(isinstance(item, str), "text")
        yield "R", utterance(item)


def utterance(text):
    clean = TAGGED.sub(r"\1: ", canonical(text))
    match = SPEAKER.match(clean)
    return clean[match.end():] if match else clean


def tokens(text):
    return TOKEN.findall(text.casefold())


def features(item):
    counts = Counter()
    for role, text in turns(item):
        sequence = tokens(text)
        counts.update((role, x) for x in sequence)
        counts.update((role, a, b) for a, b in pairwise(sequence))
    return counts


def unigrams(item):
    return Counter(word for _, text in turns(item) for word in tokens(text))


@dataclass
class TextBlock:
    vocab: dict
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, docs):
        df = Counter(key for doc in docs for key in doc)
        vocab = {key: j for j, key in enumerate(sorted(k for k, n in df.items() if n >= 2))}
        require(bool(vocab), "empty_block")
        block = cls(vocab, np.zeros(len(vocab)), np.ones(len(vocab)))
        matrix = block.matrix(docs)
        sums = np.asarray(matrix.sum(0)).ravel()
        squares = np.asarray(matrix.power(2).sum(0)).ravel()
        sd = np.sqrt(np.maximum(len(docs) * squares - sums * sums, 0)) / len(docs)
        block.scale = scale_for(sd)
        block.center = sums / len(docs) * block.scale
        return block

    def matrix(self, docs):
        offsets, values, indices = [0], [], []
        for doc in docs:
            for key, count in doc.items():
                idx = self.vocab.get(key)
                if idx is not None:
                    values.append(count * self.scale[idx])
                    indices.append(idx)
            offsets.append(len(values))
        return csr_matrix((values, indices, offsets), shape=(len(docs), len(self.vocab)), dtype=np.float64)

    def weights(self, doc):
        return self.matrix([doc]).toarray()[0] - self.center

    def project(self, doc, coeff):
        indices = []
        values = []
        for key, count in doc.items():
            idx = self.vocab.get(key)
            if idx is not None:
                indices.append(idx)
                values.append(count * self.scale[idx])
        if not indices:
            return np.zeros(coeff.shape[1])
        return np.asarray(values) @ coeff[indices]


def scale_for(sd):
    return np.divide(1, sd * math.sqrt(len(sd)), out=np.zeros_like(sd), where=sd > 0)


@dataclass
class Lexical:
    idf: dict
    counts: dict

    @classmethod
    def fit(cls, contexts, replies):
        left = [unigrams(x) for x in contexts]
        right = [unigrams(x) for x in replies]
        df = Counter(w for doc in left + right for w in doc)
        counts = Counter()
        for doc in right:
            counts.update(doc)
        return cls({w: 1 + math.log((len(left) + len(right) + 1) / (n + 1)) for w, n in df.items()}, dict(counts))

    def compare(self, words, reply):
        left, right = unigrams(words), unigrams(reply)
        def vector(counts):
            raw = {k: n * self.idf[k] for k, n in counts.items() if k in self.idf}
            return raw, math.sqrt(sum(x * x for x in raw.values()))
        x, nx = vector(left)
        y, ny = vector(right)
        cosine = sum(x.get(k, 0) * v for k, v in y.items()) / (nx * ny) if nx and ny else 0.0
        total = sum(self.counts.values()) + len(self.counts) + 1
        require(bool(right), "empty_reply")
        unigram = sum(n * math.log((1 + self.counts.get(k, 0)) / total) for k, n in right.items()) / sum(right.values())
        return cosine, unigram


def solve(blocks, center, labels):
    n = len(labels)
    cuts = np.cumsum([x.shape[1] for x in blocks])
    width = int(cuts[-1])
    require(center.shape == (width,) and all(len(labels) == x.shape[0] for x in blocks), "block_shape")
    coefficients, iterations = [], []
    bscale = math.sqrt(n)
    for axis, names in enumerate(AXES):
        y = np.eye(len(names))[labels[:, axis]]
        require(np.all(y.sum(0) > 0), "absent_class")
        initial = np.zeros((width + 1, len(names)))
        start = np.log(y.mean(0))
        initial[-1] = (start - start.mean()) * bscale

        def objective(flat):
            params = flat.reshape(initial.shape)
            weights, bias = params[:-1], params[-1]
            pieces = np.split(weights, cuts[:-1])
            scores = blocks[0] @ pieces[0]
            for block, part in zip(blocks[1:], pieces[1:], strict=True):
                scores += block @ part
            scores += bias / bscale - center @ weights
            log_probs = scores - logsumexp(scores, axis=1, keepdims=True)
            loss = .5 * np.vdot(weights, weights) - np.vdot(y, log_probs)
            residual = np.exp(log_probs) - y
            total = residual.sum(0)
            grad = np.empty_like(params)
            grad[:-1] = np.vstack([x.T @ residual for x in blocks])
            grad[:-1] += weights - center[:, None] * total
            grad[-1] = total / bscale
            return loss, grad.ravel()

        result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B", options=SOLVER)
        require(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun), "optimizer")
        value = result.x.reshape(initial.shape).copy()
        value[-1] = value[-1] / bscale - center @ value[:-1]
        coefficients.append(value)
        iterations.append(int(result.nit))
    return np.column_stack(coefficients), iterations


def smooth(values):
    return tuple((1 - MIX) * v + MIX / len(v) for v in values)


def posterior(logits):
    return smooth(tuple(softmax(v) for v in np.split(logits, BREAKS)))


def hard(values):
    return tuple(np.eye(len(v))[np.argmax(v)] for v in values)


def reverse(values):
    return tuple(v[list(order)] for v, order in zip(values, REVERSE, strict=True))


def fit_model(contexts, replies, audio, labels, donors):
    n = len(contexts)
    require(n == len(replies) and set(audio) == set(BLOCKS), "fit_inputs")
    require(labels.shape == (n, 3) and np.issubdtype(labels.dtype, np.integer), "styles")
    require(all(np.all((labels[:, i] >= 0) & (labels[:, i] < len(axis))) for i, axis in enumerate(AXES)), "style_range")
    require(np.array_equal(np.sort(donors), np.arange(n)) and np.all(donors != np.arange(n)), "donors")
    hc, r = [features(x) for x in contexts], [features(x) for x in replies]
    text, reply = TextBlock.fit(hc), TextBlock.fit(r)
    x, z = text.matrix(hc), reply.matrix(r)
    arrays = dict(hc_scale=text.scale, hc_center=text.center, r_scale=reply.scale, r_center=reply.center)
    stats = {}
    arrays["p"], stats["p"] = solve([x], text.center, labels)
    arrays["t"], stats["t"] = solve([x, z], np.r_[text.center, reply.center], labels)
    for name in BLOCKS:
        data = np.asarray(audio[name], dtype=np.float64)
        require(data.ndim == 2 and data.shape[0] == n and data.shape[1] and np.isfinite(data).all(), "acoustics")
        mu = arrays[name + "_mean"] = data.mean(0)
        sd = data.std(0)
        sd[np.ptp(data, axis=0) == 0] = 0
        scale = arrays[name + "_scale"] = scale_for(sd)
        acoustic = (data - mu) * scale
        center = np.r_[text.center, np.zeros(data.shape[1])]
        arrays[name], stats[name] = solve([x, acoustic], center, labels)
        if name == "small":
            arrays[ROTATED], stats[ROTATED] = solve([x, acoustic], center, labels[donors])
    return Predictor(text, reply, Lexical.fit(contexts, replies), arrays, stats)


@dataclass
class Predictor:
    text: TextBlock
    reply: TextBlock
    lexical: Lexical
    arrays: dict
    iterations: dict

    def logits(self, name, features_hc):
        coeff = self.arrays[name]
        return self.text.project(features_hc, coeff) + coeff[-1]

    def listen(self, words, signals):
        require(isinstance(words, Words) and set(signals) == set(BLOCKS), "input_shape")
        hc = features(words)
        prior = posterior(self.logits("p", hc))
        audio = {}
        for name in (*BLOCKS, ROTATED):
            block = "small" if name == ROTATED else name
            values = np.asarray(signals[block], dtype=np.float64)
            mu, scale = self.arrays[block + "_mean"], self.arrays[block + "_scale"]
            require(values.shape == mu.shape and np.isfinite(values).all(), "acoustic_shape")
            coef = self.arrays[name][len(self.text.vocab):-1]
            audio[name] = posterior(self.logits(name, hc) + ((values - mu) * scale) @ coef)
        return Listening(prior, audio)

    def candidate(self, words, reply):
        require(isinstance(words, Words) and isinstance(reply, str), "candidate_shape")
        logits = self.logits("t", features(words))
        logits += self.reply.project(features(reply), self.arrays["t"][len(self.text.vocab):-1])
        return Choice(posterior(logits), *self.lexical.compare(words, reply))

    def metadata(self):
        return dict(hc=list(self.text.vocab), r=list(self.reply.vocab), idf=self.lexical.idf,
                    counts=self.lexical.counts, classes=AXES, iterations=self.iterations)

    def fingerprint(self):
        return digest(dict(dictionary=digest(self.metadata()), matrices={
            k: [list(v.shape), v.dtype.str, sha(v.tobytes())] for k, v in self.arrays.items()
        }))

    def write(self, folder):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        save(folder / "dictionary.json", self.metadata())
        with (folder / "weights.npz").open("xb") as stream:
            np.savez(stream, **self.arrays)
        return {name: file_hash(folder / name) for name in ("weights.npz", "dictionary.json")}

    @classmethod
    def load(cls, folder, pins):
        require(set(pins) == {"weights.npz", "dictionary.json"}, "model_pins")
        for name, expected in pins.items():
            path = folder / name
            require(path.resolve() == path and path.is_file() and file_hash(path) == expected, "model_digest")
        meta = read(folder / "dictionary.json")
        require(meta["classes"] == [list(a) for a in AXES], "class_order")
        with np.load(folder / "weights.npz", allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        require(all(np.isfinite(a).all() for a in arrays.values()), "model_finite")

        def restore(name):
            vocab = {tuple(term): i for i, term in enumerate(meta[name])}
            return TextBlock(vocab, arrays[name + "_center"], arrays[name + "_scale"])

        return cls(restore("hc"), restore("r"), Lexical(meta["idf"], meta["counts"]), arrays, meta["iterations"])


def winner(values):
    require(np.isfinite(values).all(), "nonfinite_score")
    if len(values) < 2:
        return None
    first, second = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:2]
    return first if values[first] - values[second] > EPS else None


def evidence(prior, choices, queries):
    axes = []
    for j in range(3):
        q = np.stack([values[j] for values in queries])
        t = np.stack([choice.posterior[j] for choice in choices])
        likelihood = (q[:, None, :] * t[None, :, :] / prior[j]).sum(2)
        require(np.isfinite(likelihood).all() and np.all(likelihood > 0), "likelihood")
        axes.append(np.log(likelihood))
    return np.stack(axes, axis=2)


def score(heard, choices, diagnostics):
    q = heard.audio.copy()
    q["small_wide_mean"] = tuple(.5 * (a + b) for a, b in zip(q["small"], q["wide"], strict=True))
    q["reversed_style"] = reverse(q["small"])
    q["uniform"] = tuple(np.full(len(axis), 1 / len(axis)) for axis in AXES)
    require(diagnostics.keys() <= {"fixed_input", "reversed_audio_in_context", "circular_audio"}, "diagnostics")
    q.update(diagnostics)
    queries = {"prior_only": heard.prior}
    for name, values in q.items():
        queries[name + "_soft"] = values
        queries[name + "_hard"] = hard(values)
    result = {
        "lexical_only": [c.lexical for c in choices],
        "reply_only": [c.unigram for c in choices],
        "missing": [0.0] * len(choices),
    }
    evidence_values = evidence(heard.prior, choices, list(queries.values()))
    for name, per_axis in zip(queries, evidence_values, strict=True):
        result[name] = per_axis.sum(1).tolist()
        if name != "prior_only":
            for i, axis in enumerate(NAMES):
                result[name + "_" + axis] = per_axis[:, i].tolist()
    require(max(map(abs, result["prior_only"])) < EPS, "prior_bias")
    return result


def compare(heard, choices, diagnostics=None):
    require(len(choices) in (2, 3), "unsupported_choices")
    original, picks = None, None
    orders = 0
    for order in permutations(range(len(choices))):
        values = score(heard, [choices[j] for j in order], diagnostics or {})
        current = {k: None if (i := winner(v)) is None else order[i] for k, v in values.items()}
        mapped = {k: [v[order.index(i)] for i in range(len(order))] for k, v in values.items()}
        if original is None:
            original, picks = mapped, current
        require(mapped == original and current == picks, "option_order")
        orders += 1
    require(picks["prior_only"] is None and picks["missing"] is None, "missing_evidence")
    return original, picks, orders


def oracle(prior, choices, labels):
    true_values = tuple(np.eye(len(axis))[i] for axis, i in zip(AXES, labels, strict=True))
    choices_by_order = set()
    for order in permutations(range(len(choices))):
        scores = evidence(prior, [choices[i] for i in order], [true_values])[0].sum(1).tolist()
        pick = winner(scores)
        choices_by_order.add(None if pick is None else order[pick])
    require(len(choices_by_order) == 1, "oracle_order")
    return choices_by_order.pop()
