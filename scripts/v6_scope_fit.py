import time

import numpy as np
import torch

if __package__:
    from . import v6_grounded_extract as extract
    from . import v6_grounded_fit as grounded
    from . import v6_reply_reduction as audit
    from . import v6_rule_reader_fit as cheap
else:
    import v6_grounded_extract as extract
    import v6_grounded_fit as grounded
    import v6_reply_reduction as audit
    import v6_rule_reader_fit as cheap


SEEDS = (296311, 296312, 296313)
TOKENS = (10533, 27083)
PANELS = {"p48": 960, "p43": 512, "p44": 1152, "p45": 126}
CUES = {
    "train": (2048, 2048, 0),
    "p48": (320, 320, 320),
    "p43": (224, 224, 64),
    "p44": (384, 384, 384),
    "p45": (42, 42, 42),
}
ARMS = {
    "attention": 3, "mean": 3, "shuffled": 3, "reader": 3, "reader_shuffled": 3,
    "p43_attention": 3, "p43_mean": 3, "p43_shuffled": 3,
    "p44_reader": 3, "p44_reader_shuffled": 3, "base": 1,
}


def _contract(lm):
    if (
        grounded.SEEDS != SEEDS or cheap.SEEDS != SEEDS
        or grounded.ARMS != ("attention", "mean", "shuffled") or cheap.ARMS != ("reader", "shuffled")
        or (extract.TAP, extract.GROUP) != (20, 16)
        or any(
            (module.BATCH, module.EPOCHS, module.LR, module.WEIGHT_DECAY, module.CLIP) != (64, 12, lr, 0.01, 1.0)
            for module, lr in ((grounded, 0.002), (cheap, 0.001))
        )
    ):
        raise ValueError("Changed P43 extraction or P43/P44 training schedule")
    embedding = lm.get_input_embeddings().weight
    head = lm.get_output_embeddings()
    if (
        embedding.shape != (248320, 1024) or embedding.dtype != torch.float16
        or embedding.device.type not in ("cpu", "cuda") or head.weight.shape != embedding.shape
        or head.weight.data_ptr() != embedding.data_ptr() or getattr(head, "bias", None) is not None
    ):
        raise ValueError("Expected a frozen tied FP16 Qwen embedding and bias-free head")
    return embedding.detach()


def _stamp(modules):
    if any(m.training for net in modules for m in net.modules()):
        raise ValueError("Expected frozen evaluation mode")
    params = [p for net in modules for p in net.parameters()]
    if not params or any(p.requires_grad or p.grad is not None for p in params):
        raise ValueError("Expected frozen weights without gradients")
    return tuple((id(p), p._version) for p in params)


def _check_inputs(train, panels):
    if (
        not isinstance(panels, dict) or set(panels) != set(PANELS)
        or any(not isinstance(t, dict) or any(type(v) is not np.ndarray for v in t.values())
               for t in (train, *panels.values()))
    ):
        raise ValueError("Expected training arrays and all four original blind tables")
    features, target, control = extract.separate(train)
    if np.count_nonzero(target != control) != 1536:
        raise ValueError("Incorrect scope polarity intervention")
    tables = {}
    training_ids = set()
    for name in ("train", *PANELS):
        table = features if name == "train" else panels[name]
        lengths = extract.validate(table, 248320)
        rows = 4096 if name == "train" else PANELS[name]
        cues = np.bincount(table["cue"], minlength=3).tolist()
        if table["ids"].shape != (rows, 192) or tuple(cues) != CUES[name]:
            raise ValueError("Wrong population, delivery counts or prompt width")
        unique = {row.tobytes() for row in table["ids"]}
        if len(unique) != rows or not training_ids.isdisjoint(unique):
            raise ValueError("Duplicate prompts or training leakage")
        if name == "train":
            training_ids = unique
        sizes, counts = np.unique(lengths, return_counts=True)
        passes = 1 if name == "train" else 2
        tables[name] = {
            "rows": rows, "tokens": int(lengths.sum()), "longest": int(sizes[-1]), "cues": cues,
            "backbone_calls": passes * (1 + int(((counts + 15) // 16).sum())),
            "backbone_tokens": passes * int(lengths.sum() + sizes[0] * min(counts[0], 16)),
        }
    return features, target, control, tables


def _restore(large, small, device):
    return grounded.restore(large, device), cheap.restore(small, device)


def _predict(lm, embedding, table, learned, previous):
    nets = [net for pair in (learned, previous) for group in pair for arm in group.values() for net in arm]
    stamp = _stamp(nets)
    features, base = extract.collect(lm, table, TOKENS)
    fingerprint = audit.hash_tensors(sorted(features.items()))
    scores = {}
    for (readers, controls), prefix, cheap_prefix in ((learned, "", ""), (previous, "p43_", "p44_")):
        large = grounded.predict(readers, features)
        small = cheap.predict(controls, embedding, table)
        if set(large) != set(grounded.ARMS) or set(small) != set(cheap.ARMS):
            raise ValueError("Missing reader or shuffled control")
        scores.update({prefix + k: v.numpy() for k, v in large.items()})
        scores[cheap_prefix + "reader"] = small["reader"].numpy()
        scores[cheap_prefix + "reader_shuffled"] = small["shuffled"].numpy()
    scores["base"] = base
    if _stamp(nets) != stamp:
        raise ValueError("Reader changed during inference")
    if set(scores) != set(ARMS) or any(
        type(v) is not np.ndarray or v.dtype != np.float32 or v.shape != (ARMS[k], len(table["ids"]))
        or not np.isfinite(v).all()
        for k, v in scores.items()
    ):
        raise ValueError("Incomplete or invalid scope margins")
    return {k: v.copy() for k, v in scores.items()}, fingerprint


@torch.inference_mode(False)
def run(lm, train, panels, p43, p44, *, progress=None):
    if progress is not None and not callable(progress):
        raise ValueError("Expected a progress callback")
    identity = _stamp([lm])
    embedding = _contract(lm)
    device = embedding.device
    rows, target, control, tables = _check_inputs(train, panels)
    timings = {}
    start = time.perf_counter()

    def mark(stage):
        nonlocal start
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if _stamp([lm]) != identity:
            raise ValueError("Backbone changed during scope run")
        timings[stage] = time.perf_counter() - start
        if progress is not None:
            progress(stage, timings[stage])
        start = time.perf_counter()

    previous = _restore(p43, p44, device)
    features, _ = extract.collect(lm, rows, TOKENS)
    tables["train"]["features_sha256"] = audit.hash_tensors(sorted(features.items()))
    mark("train")
    large, large_report = grounded.fit(
        features, torch.from_numpy(target).to(device), torch.from_numpy(control).to(device)
    )
    del features
    mark("grounded")
    small, small_report = cheap.fit(embedding, rows, target, control)
    mark("cheap")
    learned = _restore(large, small, device)
    margins = {}
    for name in PANELS:
        scores, tap = _predict(lm, embedding, panels[name], learned, previous)
        mark(name)
        replay, check = _predict(
            lm, embedding, panels[name], _restore(large, small, device), _restore(p43, p44, device),
        )
        if tap != check or any(scores[k].tobytes() != replay[k].tobytes() for k in ARMS):
            raise ValueError("Scope hidden states or margins changed on exact replay")
        tables[name]["features_sha256"] = tap
        margins[name] = scores
        mark(name + "_replay")
    return {"grounded": large, "cheap": small}, margins, {
        "grounded": large_report, "cheap": small_report, "seeds": list(SEEDS), "action_tokens": list(TOKENS),
        "timing": timings, "tables": tables, "unchanged": True, "replay": True,
    }
