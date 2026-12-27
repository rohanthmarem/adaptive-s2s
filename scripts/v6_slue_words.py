import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import v6_slue_data as data
from scripts.v6_cache import cached, digest, save

TEXT = data.ROOT / "text"
ASR = data.ROOT / "whisper"
PARTS = data.ROOT / "transcripts"
SENTIMENT = data.ROOT / "scores" / "words.npz"


def verify(path, stage):
    spec = data.CFG[stage]
    for name, sha in spec["artifacts"].items():
        if digest(path / name) != sha:
            raise ValueError(f"Changed {stage} model")
    return spec


def stamp(meta, values):
    return hashlib.sha256(
        json.dumps([meta, values], sort_keys=True).encode()
    ).hexdigest()


def read(path, meta):
    outputs = json.loads(path.read_bytes())
    texts = outputs["words"]
    if (
        outputs["source"] != meta
        or not isinstance(texts, list)
        or not all(isinstance(t, str) for t in texts)
        or len(texts) > meta["length"]
        or outputs["digest"] != stamp(meta, texts)
    ):
        raise ValueError("Corrupt ASR checkpoint or mismatched model")
    return texts


def transcribe_part(path, meta, audio, predict):
    texts = read(path, meta) if path.exists() else []
    if len(texts) == meta["length"]:
        return texts
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    for i, x in enumerate(audio):
        if i >= meta["length"]:
            raise ValueError("Unexpected extra clip")
        if i < len(texts):
            continue
        text = predict(x)
        texts.append(text)
        tmp.write_text(
            json.dumps(
                {"source": meta, "words": texts, "digest": stamp(meta, texts)},
                sort_keys=True,
            )
            + "\n"
        )
        tmp.replace(path)
    if len(texts) != meta["length"]:
        raise RuntimeError("Incomplete acoustic shard")
    return texts


def shards():
    doc = data.load_index()
    stamp = digest(data.INDEX)
    for s in doc["shards"]:
        path = PARTS / Path(s["file"]).with_suffix(".json").name
        yield (
            path,
            {
                "design": doc["design"],
                "script": digest(Path(__file__)),
                "index": stamp,
                "input": s["sha"],
                "length": s["clips"],
            },
            s,
        )


def decode(engine, wave, cfg):
    tokens, _ = engine.transcribe(
        wave,
        language=cfg["language"],
        beam_size=cfg["beam"],
        temperature=cfg["temperature"],
        condition_on_previous_text=cfg["prior"],
        vad_filter=cfg["vad"],
    )
    return "".join(t.text for t in tokens).strip()


def whisper(device):
    from faster_whisper import WhisperModel

    cfg = verify(ASR, "asr")
    return WhisperModel(
        str(ASR),
        device=device,
        compute_type=cfg["compute"],
        cpu_threads=1,
        num_workers=1,
        local_files_only=True,
    )


def recognize(limit=None):
    engine = None

    def predict(wave):
        nonlocal engine
        if engine is None:
            engine = whisper("cpu")
        return decode(engine, wave, data.CFG["asr"])

    completed = 0
    pending = 0
    for path, meta, s in shards():
        if path.exists() and len(read(path, meta)) == s["clips"]:
            completed += s["clips"]
            continue
        if limit is not None and pending >= limit:
            break
        with np.load(data.PACKS / s["file"]) as z:
            texts = transcribe_part(path, meta, data.audio(z), predict)
        completed += len(texts)
        pending += 1
        print(s["file"], completed, flush=True)
    print("Completed", completed, flush=True)


def load_text():
    texts = []
    for path, meta, s in shards():
        row = read(path, meta)
        if len(row) != s["clips"]:
            raise ValueError("Missing ASR output")
        texts.extend(row)
    return texts


def sentiment(net, tokenizer, raw):
    text = raw.strip()
    if not text:
        return data.CFG["text"]["empty"]
    ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
    (logits,) = net.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})
    if logits.shape != (1, 3) or not np.all(np.isfinite(logits)):
        raise ValueError("Invalid text logits")
    return float(logits[0, 2] - logits[0, 0])


def identity(texts):
    return {
        "design": digest(data.DESIGN),
        "script": digest(Path(__file__)),
        "index": digest(data.INDEX),
        "words": stamp({}, texts),
    }


def classify_texts(texts):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    cfg = verify(TEXT, "text")
    classes = json.loads((TEXT / "config.json").read_text())["id2label"]
    if classes != {"0": "negative", "1": "neutral", "2": "positive"}:
        raise ValueError("Unexpected sentiment classifier")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    net = ort.InferenceSession(
        str(TEXT / "model_quantized.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_file(str(TEXT / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=cfg["max_pieces"])
    values = np.array([sentiment(net, tokenizer, t) for t in texts])
    print(
        "clips",
        len(values),
        "empty",
        sum(not t.strip() for t in texts),
        "std",
        float(values.std()),
        flush=True,
    )
    if len(values) != data.CFG["clips"] or not values.std() > 0:
        raise ValueError("Empty or incomplete sentiment outputs")
    return values


def classify():
    texts = load_text()
    meta = identity(texts)
    if not cached(SENTIMENT, meta):
        save(SENTIMENT, meta, {"values": classify_texts(texts)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["recognize", "classify"])
    cli.add_argument("--shards", type=int)
    args = cli.parse_args()
    if args.mode == "recognize":
        recognize(args.shards)
    else:
        classify()
