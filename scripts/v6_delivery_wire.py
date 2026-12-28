import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import v6_delivery_call as live
from scripts import v6_delivery_data as data
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_turn as turn
from scripts import v6_prosem as ps
from scripts import v6_reply as reply
from scripts import v6_reply_corpus as corpus

DESIGN = ps.RESULTS / "delivery_wire_plan.json"


class Boundary:
    def begin(self):
        self.count = 0
        return self

    def push(self, samples):
        self.count += len(samples)

    def finish_text(self):
        return str(self.count)

    def finish(self):
        return SimpleNamespace(status="ok", speech=SimpleNamespace(text=self.finish_text()))

    def cancel(self):
        pass

    def close(self):
        pass


def recordings(cfg):
    panel = corpus.panels()["val"]
    inputs = corpus.read("inputs")["inputs"]["val"]
    waves = [reply.recording(Path(row["audio_path"])) for row in panel["clips"]]
    valid = [len(wave) // 1280 for wave in waves]
    hashes = [
        hashlib.sha256(wave[: n * 1280]).hexdigest() for wave, n in zip(waves, valid, strict=True)
    ]
    if (
        cfg["split"] != "reply_inputs.val"
        or len(waves) != cfg["clips"]
        or sum(valid) != cfg["valid_ticks"]
        or sum(valid) != inputs["total_ticks"]
        or corpus.fingerprint(panel) != inputs["order"]
        or corpus.fingerprint(hashes) != inputs["pcm_order"]
    ):
        raise ValueError("Changed development panel")
    return waves


def project(name, waves, block):
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from inkling_duplex.turn_encoder import TurnEncoder

    classifier, (net, calibration) = turn.acoustic_models(name)
    source = TurnEncoder(AffectRuntime(net))
    reader = source.attach(Boundary())
    expected = []
    obtained = []
    origins = []
    try:
        for wave in waves:
            frames = turn.features.batch_frames(wave, extract_causal_frames)
            batch = {"frames": frames, "ticks": np.array([len(wave) // 1280], np.int32)}
            feat = probe.features(name, batch, (net, calibration))
            expected.append(probe.probabilities(classifier, feat)[0])
            active = reader.begin()
            try:
                for offset in range(0, len(wave), block):
                    active.push(wave[offset : offset + block])
                result = active.finish()
            finally:
                active.cancel()
            stream, origin = source.take(wave, result.speech.text)
            if stream.samples != len(wave) // 1280 * 1280:
                raise ValueError("Incomplete delivery stream")
            origins.append(origin)
            obtained.append(live.posterior(stream, calibration, classifier))
    finally:
        reader.close()
    return np.array(expected), np.array(obtained), origins


def compare(reference, streamed, origins, threshold):
    if (
        reference.shape != streamed.shape
        or reference.shape != (len(origins), probe.K)
        or not origins
        or set(origins) - {"stream", "replay"}
        or any(
            not np.isfinite(x).all()
            or (x < 0).any()
            or not np.allclose(x.sum(1), 1.0, atol=1e-8, rtol=0)
            for x in (reference, streamed)
        )
    ):
        raise ValueError("Expected complete paired posterior matrices")
    changes = int((reference.argmax(1) != streamed.argmax(1)).sum())
    delta = np.abs(reference - streamed).max(axis=1)
    hits = origins.count("stream")
    return {
        "stream_hits": hits,
        "argmax_changes": changes,
        "max_absolute_error": float(delta.max()),
        "mean_max_absolute_error": float(delta.mean()),
        "pass": hits == len(origins) and changes == 0 and float(delta.max()) <= threshold,
    }


def run():
    import torch

    torch.set_num_threads(1)
    spec = ps.checked(DESIGN, ps.committed(DESIGN))
    files = data.pins(spec["files"])
    if spec["encoders"] != live.ENCODERS or spec["speech"]["block_samples"] != 512:
        raise ValueError("Changed delivery clocks or encoders")
    waves = recordings(spec["speech"])
    counts = {
        "clips": len(waves),
        "ticks": sum(len(w) // 1280 for w in waves),
        "tail_samples": sum(len(w) % 1280 for w in waves),
    }
    results = {}
    for name in spec["encoders"]:
        results[name] = compare(
            *project(name, waves, spec["speech"]["block_samples"]), spec["pass"]["max_abs"]
        )
        print(name, results[name], flush=True)
    if data.pins(spec["files"]) != files:
        raise ValueError("Sources changed during replay")
    data.seal(
        "wire",
        {
            "protocol": ps.committed(DESIGN),
            "inputs": ps.committed(corpus.receipt("inputs")),
            "classifiers": ps.committed(data.receipt("probes")),
            "files": files,
            "counts": counts,
            "results": results,
            "all_pass": all(x["pass"] for x in results.values()),
        },
    )


if __name__ == "__main__":
    run()
