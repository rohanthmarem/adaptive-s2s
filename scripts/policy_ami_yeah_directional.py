from __future__ import annotations

from time import monotonic

import numpy as np

from scripts import policy_ami_yeah_blocks as blocks
from scripts import policy_ami_yeah_inventory as inventory
from scripts.policy_ami_yeah import floor, require


def unpad(views, lengths):
    require(set(views) == set(blocks.VIEWS), "incomplete frame evidence")
    return {tag: np.concatenate([x[:4 * n] for x, n in zip(batch, lengths, strict=True)])
            for tag, batch in views.items()}


def boundaries(lengths):
    return tuple(max(1, n // 2) for n in lengths)


def difference(reference, candidate):
    absolute = norm = 0.0
    require(set(reference) == set(candidate) == set(blocks.VIEWS), "incomplete parity comparison")
    for tag, expected in reference.items():
        trial = candidate[tag]
        require(trial.shape == expected.shape and np.isfinite(trial).all() and np.isfinite(expected).all(),
                "invalid parity inputs")
        delta = trial.astype(np.float64) - expected
        absolute = max(absolute, float(np.abs(delta).max()))
        if tag in blocks.HIGH:
            norm = max(norm, float(np.linalg.norm(delta, axis=-1).max()))
    require(max(absolute, norm) <= 0.003, "batch and single reset differ")
    return {"absolute": absolute, "direction_l2": norm}


def exact(reference, candidate):
    require(set(reference) == set(candidate) == set(blocks.VIEWS), "incomplete exact comparison")
    for tag, expected in reference.items():
        trial = candidate[tag]
        require(expected.shape == trial.shape and expected.dtype == trial.dtype and np.isfinite(expected).all()
                and expected.tobytes() == trial.tobytes(), "deterministic replay mismatch")


def select_stem(x, shard, group):
    blocks.check_array(x, (shard.ticks * 4, 512), np.float16)
    offsets = list(blocks.slices(shard))
    return [x[4 * offsets[i].start:4 * offsets[i].stop] for i in group.indices]


def compare_saved(shard, group, views, arrays):
    packed = unpad(views, group.lengths)
    actual = {tag: arrays[group.key + "_" + tag] for tag in blocks.VIEWS}
    exact(actual, packed)
    offsets = list(blocks.slices(shard))
    for arm in blocks.ARMS:
        saved = arrays[arm]
        ordered = np.vstack([saved[offsets[i]] for i in group.indices])
        ticks = packed[arm + "24"].reshape(-1, 4, blocks.WIDTH).mean(1)
        require(ticks.tobytes() == ordered.tobytes(), "replay differs from sealed means")


def accepted():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from scripts import v6_deep_voice_fidelity as check

    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "CPU thread budget")
    proof = check.accepted()
    require(tuple(check.job.gpu.ARMS) == blocks.ARMS and all(
        proof["reports"][arm]["raw_pass"] is False for arm in blocks.ARMS
    ), "original raw disposition changed")
    folder = check.job.frozen()
    prior = check.job.data.prior.frozen()
    prefix = floor.digest(prior)
    checkpoint = floor.digest(check.proof.ASSET)
    require(prefix == proof["prefix"] and checkpoint == check.proof.protocol()["base"]["sha"],
            "unverified base or prefix")
    return {
        "torch": str(torch.__version__), "numpy": np.__version__, "job": folder.name,
        "raw_fp32_pass": False, "double": floor.digest(check.MATH), "directional": floor.digest(check.CHECK),
        "prefix": prefix, "checkpoint": checkpoint, "fit": proof["fit"],
        "adapters": {arm: floor.digest(folder / f"{arm}.pt") for arm in blocks.ARMS},
    }


def parameter_hash(module):
    from hashlib import sha256

    digest = sha256()
    for name, value in sorted(module.state_dict().items()):
        arr = value.detach().cpu().numpy()
        digest.update(floor.line([name, arr.shape, arr.dtype.str]).encode())
        digest.update(memoryview(np.ascontiguousarray(arr)))
    return digest.hexdigest()


def backend(stage):
    import torch

    from scripts import v6_deep_voice_fidelity as check

    if stage == "stem":
        frontend = check.proof.stem(check.proof.pretrained())
        require(not frontend.training and all(p.device.type == "cpu" and p.dtype == torch.float32
                and not p.requires_grad for p in frontend.parameters()), "unverified causal stem")
        return frontend
    require(stage == "context", "unknown speech stage")
    from scripts import v6_deep_voice_pool as pool

    frontend, low, tails = pool.network()
    del frontend
    require(low.causal and tuple(low.shape.taps) == (8, 16) and set(tails) == set(blocks.ARMS)
            and all(tuple(tail.taps) == (4, 8) for tail in tails.values()), "wrong acoustic taps")
    for module in (low, *tails.values()):
        require(not module.training and all(p.device.type == "cpu" and p.dtype == torch.float32
                and not p.requires_grad for p in module.parameters()), "unfrozen or non-CPU model")
    return low, tails


def convolve(frontend, signals):
    from scripts import v6_chunk_features as chunks

    lengths = np.array([len(x) // 1280 for x in signals], np.int64)
    require((lengths <= 16).all() and blocks.BATCH == chunks.BATCH, "changed convolution batching")
    x = chunks.convolve(signals, lengths, frontend, "cpu", batch=blocks.BATCH)
    x = np.ascontiguousarray(x)
    blocks.check_array(x, (4 * int(lengths.sum()), 512), np.float16)
    return x


def run_views(encoder, inputs):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from adaptive_s2s import deep_voice as deep
    from adaptive_s2s import voice_directions as vectors

    low, tails = encoder
    require(1 <= len(inputs) <= blocks.BATCH and all(0 < len(row) <= 64 and not len(row) % 4 for row in inputs),
            "invalid batch")
    for row in inputs:
        blocks.check_array(row, (len(row), 512), np.float16)
    with torch.inference_mode():
        x = pad_sequence([torch.from_numpy(row).float() for row in inputs], batch_first=True)
        lengths = torch.tensor([len(row) for row in inputs], dtype=torch.int64)
        first, last = low(x, lengths)
        layout = deep.attention(low, last, lengths)
        raw = {"low8": first.numpy().copy(), "low16": last.numpy().copy()}
        for arm in blocks.ARMS:
            outputs = tails[arm](last, layout)
            for tap, state in zip((20, 24), outputs, strict=True):
                require(torch.isfinite(state).all().item(), "nonfinite upper state")
                raw[f"{arm}{tap}"] = vectors.direction(state).numpy().copy()
            require(first.numpy().tobytes() == raw["low8"].tobytes() and last.numpy().tobytes() == raw["low16"].tobytes(),
                    "branch modified shared prefix")
    return raw


def stem(frontend, rows, shard, digests):
    signals = inventory.fetch(rows, shard.rows, digests)
    x = convolve(frontend, signals)
    return {"stem": x}, {"stem": blocks.checksum(x)}


def context(encoder, directory, shard, chosen):
    with np.load(directory / shard.name / "arrays.npz", allow_pickle=False) as source:
        frozen = source["stem"]
    collector = blocks.Collector(shard, chosen)
    for group in shard.groups():
        collector.add(group, run_views(encoder, select_stem(frozen, shard, group)))
    return collector.finish()


def pieces(x, lengths):
    blocks.check_array(x, (sum(lengths) * 4, 512), np.float16)
    return np.split(x, np.cumsum(lengths)[:-1] * 4)


def single_stem(frontend, x):
    import torch

    with torch.inference_mode():
        y, _ = frontend.features(torch.from_numpy(x[None, :]))
        return y[0].half().numpy().copy()


def single_views(encoder, x):
    import torch

    from adaptive_s2s import deep_voice
    from adaptive_s2s.voice_directions import direction

    low, tails = encoder
    with torch.inference_mode():
        first, last = low(torch.from_numpy(x[None, :]).float())
        attention = deep_voice.attention(low, last, torch.tensor([len(x)]))
        result = {"low8": first.numpy().copy(), "low16": last.numpy().copy()}
        for arm in blocks.ARMS:
            penultimate, final = tails[arm](last, attention)
            result[arm + "20"] = direction(penultimate).numpy().copy()
            result[arm + "24"] = direction(final).numpy().copy()
    return dict(blocks.packed([len(x) // 4], result))


def wave_probes(frontend, signals, lengths):
    boundary = boundaries(lengths)
    altered = []
    for x, n in zip(signals, boundary, strict=True):
        changed = x.copy()
        changed[1280 * n:] *= -1
        altered.append(changed)
    batch = convolve(frontend, signals)
    reset = convolve(frontend, signals)
    require(batch.tobytes() == reset.tobytes(), "nonrepeatable stem")
    reference = pieces(batch, lengths)
    future = pieces(convolve(frontend, altered), lengths)
    single = [single_stem(frontend, x) for x in signals]
    gap = 0.0
    for x, y, z, n in zip(reference, future, single, boundary, strict=True):
        require(x[:4 * n].tobytes() == y[:4 * n].tobytes(), "stem changed before causal boundary")
        require(z.shape == x.shape and np.isfinite(z).all(), "invalid single stem")
        gap = max(gap, float(np.abs(x.astype(np.float32) - z).max()))
    require(gap <= 0.003, "single stem mismatch")
    return (reference, future, single), gap


def trajectory(encoder, lengths, inputs):
    reference, future, single = inputs
    expected = run_views(encoder, reference)
    packed = dict(blocks.packed(lengths, expected))
    exact(packed, dict(blocks.packed(lengths, run_views(encoder, reference))))
    ends = boundaries(lengths)
    shifted = run_views(encoder, future)
    prefix = unpad(shifted, ends)
    require({name for name, _ in blocks.packed(lengths, shifted)} == set(blocks.VIEWS), "missing suffix taps")
    exact(unpad(expected, ends), prefix)
    isolated = [single_views(encoder, x) for x in single]
    independent = {tag: np.vstack([values[tag] for values in isolated]) for tag in blocks.VIEWS}
    gaps = difference(packed, independent)
    gaps.update(reset=0, future=0, suffix_changes=sum(n > 1 for n in lengths), rows=len(lengths))
    return expected, gaps


def synthetic_signals():
    lengths = (1, 2, 3, 4, 7, 9, 12, 16)
    generator = np.random.default_rng(20261229031)
    waves = [generator.standard_normal(n * 1280, dtype=np.float32) * np.float32((0.003, 0.075)[i % 2])
             for i, n in enumerate(lengths)]
    return waves, lengths


def probe(monitor):
    waves, lengths = synthetic_signals()
    start = monotonic()
    frontend = backend("stem")
    stem_hash = parameter_hash(frontend)
    inputs, stem_gap = wave_probes(frontend, waves, lengths)
    require(stem_hash == parameter_hash(frontend), "changed stem")
    del frontend
    middle = monotonic()
    monitor.check()
    encoder = backend("context")
    prefix_hash = parameter_hash(encoder[0])
    loaded = monotonic()
    monitor.check()
    _, result = trajectory(encoder, lengths, inputs)
    require(prefix_hash == parameter_hash(encoder[0]), "changed prefix")
    return {**result, "stem": stem_hash, "context": prefix_hash,
            "stem_gap": stem_gap, "stem_seconds": middle - start,
            "load_seconds": loaded - middle, "trajectory_seconds": monotonic() - loaded}


def oracle(directory, rows, shards, digests, chosen, monitor, probe_hashes):
    notes = {}
    frontend = backend("stem")
    require(parameter_hash(frontend) == probe_hashes["stem"], "different replay stem")
    for shard in shards:
        for group in shard.groups():
            if group.key not in chosen:
                continue
            monitor.check()
            windows = [shard.rows[i] for i in group.indices]
            signals = inventory.fetch(rows, windows, digests)
            inputs, stem_gap = wave_probes(frontend, signals, group.lengths)
            with np.load(directory / "stem" / shard.name / "arrays.npz", allow_pickle=False) as stored:
                expected = select_stem(stored["stem"], shard, group)
            require(all(x.tobytes() == y.tobytes() for x, y in zip(inputs[0], expected, strict=True)),
                    "fresh stem differs from sealed source")
            require(group.key not in notes, "repeated replay group")
            notes[group.key] = shard, group, inputs, stem_gap
    require(parameter_hash(frontend) == probe_hashes["stem"], "changed replay stem")
    del frontend
    require(set(notes) == chosen and notes, "missing registered replay sample")
    encoder = backend("context")
    require(parameter_hash(encoder[0]) == probe_hashes["context"], "different replay prefix")
    results = {}
    for key, (shard, group, inputs, stem_gap) in notes.items():
        monitor.check()
        views, gaps = trajectory(encoder, group.lengths, inputs)
        with np.load(directory / "context" / shard.name / "arrays.npz", allow_pickle=False) as stored:
            compare_saved(shard, group, views, stored)
        results[key] = {**gaps, "stem_gap": stem_gap, "part": shard.part, "identical_layout": True}
    require(parameter_hash(encoder[0]) == probe_hashes["context"], "changed replay prefix")
    return results
