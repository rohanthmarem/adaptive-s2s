import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def classify(texts, labels, speakers, sentences, folds=4, seed=0):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    speaker_parts = np.array_split(rng.permutation(np.unique(speakers)), min(folds, len(np.unique(speakers))))
    sentence_parts = np.array_split(rng.permutation(np.unique(sentences)), folds)
    hits = total = 0
    for held_speakers in speaker_parts:
        for held_sentences in sentence_parts:
            test = np.isin(speakers, held_speakers) & np.isin(sentences, held_sentences)
            train = ~np.isin(speakers, held_speakers) & ~np.isin(sentences, held_sentences)
            words = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit([texts[i] for i in np.flatnonzero(train)])
            chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2).fit([texts[i] for i in np.flatnonzero(train)])
            def features(index):
                chosen = [texts[i] for i in index]
                return hstack([words.transform(chosen), chars.transform(chosen)])
            model = LogisticRegression(C=1.0, max_iter=3000).fit(features(np.flatnonzero(train)), labels[train])
            hits += int((model.predict(features(np.flatnonzero(test))) == labels[test]).sum())
            total += int(test.sum())
    return hits / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--field", default="reply")
    args = parser.parse_args()
    clips = [c for c in json.loads(args.clips.read_text()) if c.get(args.field)]
    labels = np.array([c["emotion"] for c in clips])
    speakers = np.array([c["voice"] for c in clips])
    sentences = np.array([c["sentence"] for c in clips])
    texts = [c[args.field] for c in clips]
    report = {"clips": len(clips), "chance": 1 / len(set(labels)),
              "reply_text_classifier": classify(texts, labels, speakers, sentences),
              "permuted_labels": classify(texts, np.random.default_rng(1).permutation(labels), speakers, sentences)}
    print(json.dumps(report, indent=2))
    (args.clips.parent / f"reply_text_probe_{args.field}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
