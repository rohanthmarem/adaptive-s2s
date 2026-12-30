from __future__ import annotations

from collections import defaultdict

import numpy as np

from scripts import v6_contrast_choice as model
from scripts import v6_local_choice_fit as local_fit


def idf(pairs):
    documents = {words for pair in pairs for words in (*pair.sentences, pair.request)}
    counts = np.zeros(model.BUCKETS)
    for document in documents:
        counts[list({model.local._bucket(w, model.BUCKETS) for w in document})] += 1
    return 1.0 - np.log1p(counts) / (1.0 + np.log1p(len(documents)))


def _differences(pairs, support, designs):
    groups = defaultdict(list)
    relevance, priors = [], []
    for row, selected, x in zip(pairs, support, designs, strict=True):
        n = len(row.sentences)
        if n < 2 or not 0 <= selected < n or x.prior.shape[0] != n or x.relevance.shape[0] != n:
            raise ValueError("Misaligned development support")
        groups[row.sentences].append((row.request, selected, x.relevance))
        rivals = np.arange(n) != selected
        relevance.append(x.relevance[selected] - x.relevance[rivals])
        priors.append(x.prior[selected] - x.prior[rivals])
    contrasts = []
    for group in groups.values():
        if len(group) != 2 or group[0][0] == group[1][0]:
            raise ValueError("Expected two distinct requests per development history")
        (_, i, left), (_, j, right) = group
        if i != j:
            contrasts.append(((left[i] - left[j]) - (right[i] - right[j])) / 2)
    if not contrasts or len(contrasts) == len(groups):
        raise ValueError("Missing switched or stable development support")
    return np.stack(contrasts), np.vstack(relevance), np.vstack(priors)


def learn(pairs, support, source, *, rows):
    inherited = model.inherit(source)
    frequency = idf(pairs)
    vocabulary = sorted({w for pair in pairs for s in (*pair.sentences, pair.request) for w in s})
    features, scores = model.project(inherited, vocabulary, rows)
    designs = (
        model.design(r.sentences, r.request, features, scores, frequency) for r in pairs
    )
    differences, relevance, priors = _differences(pairs, support, designs)
    contrast = local_fit._ridge(differences, np.ones(len(differences)))
    residual = local_fit._ridge(priors, 1.0 - relevance @ contrast)
    joint = local_fit._ridge(np.column_stack((relevance, priors)), np.ones(len(relevance)))
    learned = {"idf": frequency, "contrast": contrast, "residual": residual, "joint": joint}
    model.validate(inherited | learned)
    return learned, len(differences)


def train(primary, lexical, rows):
    pairs = local_fit.development()
    support = local_fit.supervise(pairs)[0]
    semantic, switched = learn(pairs, support, primary, rows=rows)
    words, baseline = learn(pairs, support, lexical, rows=None)
    if len(pairs) != 640 or switched != 256 or switched != baseline:
        raise ValueError("Incomplete development contrast coverage")
    return semantic, words
