import argparse
import json
import time
from pathlib import Path

import torch

from inkling_duplex.acoustic_generation import greedy_tokens
from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
from inkling_duplex.turn_language import TurnPrefix, reply_tokens
from inkling_duplex.utterance_bridge import UtteranceBridge
from scripts import run_v6_prosem_qwen as intent
from scripts import run_v6_translate as translation
from scripts import v6_prosem as ps
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_qwen_gpu as qa
from scripts import v6_translate_corpus as cut
from scripts import v6_turn_codes as wire

WEIGHTS = {
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}
CONTROLS = ("audio", "zero", "text")


def verify(folder, expected):
    if folder.name != qd.CFG["revision"] or any(
        ps.digest(folder / name) != expected_sha for name, expected_sha in expected.items()
    ):
        raise ValueError("Language model snapshot mismatch")


def snapshot(fetch=False):
    from huggingface_hub import snapshot_download

    expected = {**WEIGHTS, "config.json": qd.vocabulary_pins()["config.json"]}
    path = Path(
        snapshot_download(
            qd.CFG["model"],
            revision=qd.CFG["revision"],
            allow_patterns=list(expected),
            local_files_only=not fetch,
            token=False,
        )
    )
    verify(path, expected)
    return path


def language(folder):
    from transformers import Qwen3_5ForCausalLM

    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float16,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete language weights")
    return lm.eval().requires_grad_(False)


def artifact(source, expected, folder, receipt):
    key = source + "_pq"
    name = key + ".pt"
    chosen = receipt["studies"][key]
    if (
        receipt["inputs"] != expected
        or chosen["source"] != source
        or chosen["target"] != ps.other(source)
        or chosen["arm"] != "pq"
        or ps.digest(folder / name) != receipt["outputs"][name]
    ):
        raise ValueError("Wrong acoustic bridge or vocabulary")
    return folder / name


def projector(task, source):
    stamp = ps.read("qwen_inputs")
    version = ps.committed(ps.receipt("qwen_inputs"))
    codec = wire.reader(source, stamp)
    if task == "intent":
        saved = ps.read("qwen_predictions")
        path = artifact(source, version, intent.study(saved["job"]), saved["training"])
    elif task == "translate":
        manifest = cut.sealed("inputs")
        if (
            manifest["parent_inputs"] != version
            or manifest["vocabularies"] != stamp["vocabularies"]
        ):
            raise ValueError("The translation bridge uses another language input")
        saved = cut.sealed("bytes_predictions")
        path = artifact(
            source,
            ps.committed(cut.receipt("inputs")),
            translation.result("bytes", saved["job"]),
            saved,
        )
    else:
        raise ValueError("Unsupported language task")
    bridge = UtteranceBridge.restore(torch.load(path, map_location="cpu", weights_only=True))
    if bridge.cfg.pad != qd.CFG["audio_start_pad_end"][1]:
        raise ValueError("Unexpected acoustic slot token")
    return TurnPrefix(codec, bridge)


def classify(lm, tokens, features):
    scores, native = qa.decide(
        lm, tokens, qd.CFG, features["bridge"], features["slots"], features["zero"], native=True
    )
    labels = dict(zip(qd.CFG["choices"], ps.LABELS, strict=True))
    return {
        "native_id": native.item(),
        "native": labels.get(native.item()),
        "constrained": ps.LABELS[scores[0].argmax().item()],
    }


def translate(lm, tokens, features, vocab, stops):
    output, lengths = greedy_tokens(
        lm, tokens, qd.CFG["pad"], stops, cut.PLAN["decoding"]["max_new_tokens"], **features
    )
    used = lengths.item()
    ids = output[0, :used].tolist()
    limited = ids[-1] not in stops
    text = vocab.decode(
        ids if limited else ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return {"text": text, "limited": limited, "generated_count": used}


def prepare(vocab, prefix, packet, text, task, control):
    audio_ids = resolve_audio_token_ids(vocab)
    cfg = qd.CFG if task == "intent" else cut.PLAN["frozen"]
    if list(audio_ids) != cfg["audio_start_pad_end"] or vocab.pad_token_id != cfg["pad"]:
        raise ValueError("Incompatible prompt tokenizer")
    features = prefix.inputs(packet, control)
    count = prefix.codec.slots if features["bridge"] is not None else 0
    tokens = reply_tokens(
        vocab, cfg["prompt"], text, audio_ids, count, cut.PLAN["training"]["prompt_tokens_max"]
    )
    return tokens, features


@torch.inference_mode()
def answer(lm, vocab, task, tokens, features):
    if task == "intent":
        return classify(lm, tokens, features)
    stops = [vocab.convert_tokens_to_ids(s) for s in cut.PLAN["decoding"]["stopping"]]
    if len(set(stops)) != len(stops) or not set(stops).issubset(vocab.all_special_ids):
        raise ValueError("Unsupported end markers")
    return translate(lm, tokens, features, vocab, stops)


def main():
    parser = argparse.ArgumentParser(description="Run a trained Korean acoustic prefix on CPU")
    actions = parser.add_subparsers(dest="task", required=True)
    actions.add_parser("fetch", help="Cache and verify the pinned public language weights")
    for task in ("intent", "translate"):
        run = actions.add_parser(task)
        run.add_argument("packet", type=Path)
        run.add_argument(
            "--source",
            choices=ps.SPEAKERS,
            required=True,
            help="Reader used for training the acoustic vocabulary",
        )
        run.add_argument("--text", required=True, help="Shared Korean transcript")
        run.add_argument("--control", choices=CONTROLS + ("all",), default="audio")
        run.add_argument("--threads", choices=(1, 2, 4), type=int, default=2)
    args = parser.parse_args()
    if args.task == "fetch":
        print(snapshot(fetch=True))
        return
    from transformers import AutoTokenizer

    torch.set_num_threads(args.threads)
    prefix = projector(args.task, args.source)
    with args.packet.open("rb") as file:
        packet = file.read(prefix.codec.bytes_per_turn + 1)
    prefix.codec.unpack(packet)
    folder = snapshot()
    vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    controls = CONTROLS if args.control == "all" else [args.control]
    inputs = {key: prepare(vocab, prefix, packet, args.text, args.task, key) for key in controls}
    model = language(folder)
    for key, (tokens, features) in inputs.items():
        start = time.monotonic()
        result = answer(model, vocab, args.task, tokens, features)
        print(
            json.dumps(
                {
                    "task": args.task,
                    "control": key,
                    "source": args.source,
                    "prefix": prefix.codec.identity.hex(),
                    "tokens": tokens.size(1),
                    "forward_ms": 1000 * (time.monotonic() - start),
                    **result,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
