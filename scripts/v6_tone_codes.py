import argparse
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import V5, digest
from sklearn.cluster import MiniBatchKMeans
from v6_data import aligned
from v6_discrete import statistics
from v6_lexical import WordPanel, classify, features, paired
from v6_local_events import WORK
from v6_local_events import aligned as align_panel
from v6_token_affect import classifier, compare, extract, reduce

from adaptive_s2s.affect_runtime import AffectRuntime

PROTOCOL = Path("experiments/encoder_v6/tone_code_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
DELAY = SPEC["delay_ticks"]


def directions(rows, means):
    if len(rows) != len(means) or any(row["split"] != "train" for row in rows):
        raise ValueError("Expected only training speakers")
    parts = []
    for corpus, classes in SPEC["classes"].items():
        selected = np.array([r["corpus"] == corpus for r in rows])
        labels = np.array([r["label_idx"] for r in rows if r["corpus"] == corpus])
        parts.append(classifier(means[selected], labels, classes, SPEC["ridge"]))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def fold(weight, bias, scale, centers):
    if not (np.isfinite(scale).all() and (scale > 0).all() and np.isfinite(centers).all()):
        raise ValueError("Invalid quantizer")
    axes = centers / scale
    return {"weight": torch.from_numpy(2 * axes @ weight),
            "bias": torch.from_numpy(2 * axes @ bias - np.square(centers).sum(1)),
            "values": torch.from_numpy(centers * scale)}


def histogram(ids, counts, size, delay):
    if ids.ndim != 2 or counts.shape != (len(ids),) or (counts <= delay).any() or (counts > ids.size(1)).any():
        raise ValueError("Invalid tone code lengths")
    valid = torch.arange(ids.size(1))[None, delay:] < counts[:, None]
    result = torch.zeros(len(ids), size).scatter_add_(1, ids[:, delay:].long(), valid.float())
    return result / valid.sum(1)[:, None]


def project_samples(weight, bias, samples):
    return np.concatenate([sample @ weight.T for sample in samples]) + bias


def learn(weight, bias, samples):
    data = project_samples(weight, bias, samples)
    scale = np.maximum(data.std(0), 1e-4)
    kmeans = MiniBatchKMeans(n_clusters=SPEC["centers"], batch_size=2048, max_iter=35,
                             n_init=3, random_state=SPEC["seed"])
    kmeans.fit(data / scale)
    return fold(weight, bias, scale, kmeans.cluster_centers_)


def encode(data, head):
    return torch.cat([torch.nn.functional.linear(x.float(), head["weight"], head["bias"]).argmax(-1).byte()
                      for x in data.split(48)])


def actor_means(hidden, lengths, indices):
    groups = (indices[i:i + 64] for i in range(0, len(indices), 64))
    return np.concatenate([reduce(hidden[g].float(), lengths[g])["hidden"] for g in groups])


def sample_ticks(ami, rng):
    flat = rng.choice(ami.size(0) * ami.size(1), SPEC["ticks_per_domain"], replace=False)
    return ami[flat // ami.size(1), flat % ami.size(1)].float().numpy()


def sample_actors(hidden, lengths, indices, rng):
    ticks = lengths[indices].numpy() - DELAY
    if not len(indices) or (ticks <= 0).any() or (ticks > hidden.size(1) - DELAY).any():
        raise ValueError("No valid actor samples")
    stops = ticks.cumsum()
    flat = rng.choice(stops[-1], SPEC["ticks_per_domain"], replace=False)
    rows = np.searchsorted(stops, flat, side="right")
    offsets = flat - (stops[rows] - ticks[rows])
    return hidden[indices[rows], offsets + DELAY].float().numpy()


def train_heads(rows, hidden, lengths, train, ami, words, remove):
    rng = np.random.default_rng(SPEC["seed"])
    train_rows = [rows[i] for i in train]
    means = actor_means(hidden, lengths, train)
    weight, bias = directions(train_rows, means)

    def domains():
        yield sample_ticks(ami, rng)
        for corpus in SPEC["classes"]:
            index = train[np.array([r["corpus"] == corpus for r in train_rows])]
            yield sample_actors(hidden, lengths, index, rng)

    if not remove:
        yield "", learn(weight, bias, domains())
        return
    samples = list(domains())
    from v6_lexical_removal import PROTOCOL as REMOVAL
    from v6_lexical_removal import ablate

    for label, w, b, rank in ablate(weight, bias, ami, words.y, words.spans):
        yield "_" + label, learn(w, b, samples) | {"removal": digest(REMOVAL), "rank": rank}


def actor_states(rows, frames, indices, path):
    encoder = AffectRuntime.load(path).model
    lengths = torch.tensor([row["n_ticks"] for row in rows])
    hidden = None
    for start in range(0, len(indices), 48):
        ix = indices[start:start + 48]
        n = int(lengths[start:start + 48].max())
        x = torch.from_numpy(frames[ix, :4*n]).float()
        h = encoder.encode(x)[0]
        if hidden is None:
            hidden = torch.zeros(len(rows), int(lengths.max()), h.size(2), dtype=torch.float16)
        hidden[start:start+len(h), :n] = h.half()
    return hidden, lengths


def panel_data(panel, path):
    return align_panel(panel.panel.encode(path, WORK, 48)[0], DELAY)


def words(train, held, source, target, size):
    x = features(source, train.spans, size)
    return [classify(train, held, x, features(target, held.spans, size, shift))
            for shift in (0, target.shape[1] // 2)]


@torch.inference_mode()
def run(args):
    if args.test and args.remove_lexical:
        raise ValueError("Lexical removal is a development experiment")
    rows, frames, _ = aligned()
    split = "test" if args.test else "validation"
    indices = np.flatnonzero([r["split"] in ("train", split) for r in rows])
    selected = [rows[i] for i in indices]
    training = np.flatnonzero([r["split"] == "train" for r in selected])
    train = WordPanel("train")
    held = WordPanel(split, train.vocab)
    if set(train.teams) & set(held.teams):
        raise ValueError("Word evaluation includes training teams")
    systems = {"v5": extract(V5, rows, frames, indices)["hidden"]}
    records = {"v5": words(train, held, panel_data(train, V5), panel_data(held, V5), None)[0]}
    result = {"protocol": digest(PROTOCOL), "split": split, "ami_train": train.panel.sha,
              "ami_held": held.panel.sha, "encoders": {}, "lexical": records}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in args.model:
        if not name.isidentifier() or name + "_hidden" in systems or name == "v5":
            raise ValueError("Expected unique model names")
        path = Path(path)
        source, target = panel_data(train, path), panel_data(held, path)
        hidden, counts = actor_states(selected, frames, indices, path)
        systems[name + "_hidden"] = reduce(hidden, counts)["hidden"]
        binding = {"encoder_sha": digest(path), "protocol": result["protocol"], "lag": DELAY, "ami_train": train.panel.sha}
        if args.test:
            frozen = torch.load(args.out / (name + ".pt"), map_location="cpu", weights_only=True)
            if any(frozen[k] != v for k, v in binding.items()) or "removal" in frozen:
                raise ValueError("Mismatched frozen tone vocabulary")
            candidates = [("", frozen)]
        else:
            candidates = train_heads(selected, hidden, counts, training, source, train, args.remove_lexical)
        for suffix, model in candidates:
            key = name + suffix
            saved = args.out / (key + ".pt")
            if not args.test:
                torch.save(model | binding, saved)
            ids = encode(hidden, model)
            width = len(model["values"])
            systems[key + "_tone"] = histogram(ids, counts, width, DELAY).numpy()
            systems[key + "_centers"] = systems[key + "_tone"] @ model["values"].numpy()
            a, b = encode(source, model), encode(target, model)
            records[key + "_tone"], records[key + "_shifted"] = words(train, held, a[..., None], b[..., None], width)
            result["encoders"][key] = {"encoder": binding["encoder_sha"], "head": digest(saved),
                                       "ami": statistics(b, width), "removed": model.get("rank", 0)}
            if "removal" in model:
                result["removal"] = model["removal"]
            print(key, "word macro", records[key + "_tone"]["macro"], flush=True)
        del hidden, source, target
    paired(records, held.y, held.teams)
    for key in SPEC["classes"]:
        result[key] = compare(selected, systems, key, split)
    (args.out / (split + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", nargs=2, action="append", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--test", action="store_true")
    cli.add_argument("--remove-lexical", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args())
