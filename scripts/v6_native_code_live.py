from dataclasses import dataclass

from scripts import v6_prosem as ps

NATIVE = ("native-wide", "native-gated")
ARM = "direct"


@dataclass(frozen=True)
class Span:
    embedding: int = 1024
    pad: int = 248076


@dataclass(frozen=True)
class Table:
    codes: object
    cfg: Span = Span()

    def inject(self, ids, embeddings, slots, zero=False):
        return self.codes.inject(ids, embeddings, slots, zero=zero)


@dataclass(frozen=True)
class Weights:
    name: str
    digest: str
    bridge: Table

    def prepare(self, render, text, previous, output, control):
        import torch

        from inkling_duplex.affect_tokens import SLOTS, native_span
        from scripts import v6_native_code_map as mapping
        from scripts import v6_reply as reply

        if self.name not in NATIVE or control not in ("audio", "zero", "text"):
            raise ValueError("Unrecognized native-token mode")
        if control == "text":
            if output is not None:
                raise ValueError("Unexpected audio in text comparison")
            ids, options = reply.prepare(render, text, previous, None, None, control)
            return ids, options, None
        if output is None:
            raise ValueError("Missing current speech")
        scores = output.scores()
        if scores.shape != (3, 8) or scores.dtype != torch.float32:
            raise ValueError("Expected three calibrated listener estimates")
        code = torch.from_numpy(mapping.classify(scores.detach().cpu().numpy()[:, None, :]))
        history = [] if previous is None else [{"role": "assistant", "text": reply.plain(previous)}]
        tokens = render(
            system_prompt=reply.SYSTEM,
            history=history,
            user_text=reply.plain(text),
            num_audio_tokens=SLOTS,
        )
        if not tokens or len(tokens) > reply.PLAN["training"]["max_prompt"]:
            raise reply.InvalidTurn("Empty prompt or maximum context exceeded")
        ids = torch.tensor([tokens], dtype=torch.long)
        native_span(ids)
        zero = control == "zero"
        values = self.bridge.codes(code, zero=zero)
        return ids, {"bridge": self.bridge, "slots": code, "zero": zero}, values


def check(path, record, design, inputs):
    from scripts import run_v6_native_code as job

    if (
        path.name != ARM + ".pt"
        or path.is_symlink()
        or record["study"] != job.STUDY
        or record["plan"] != design
        or record["inputs"] != inputs
        or ps.digest(path) != record["outputs"][path.name]
    ):
        raise ValueError("Native delivery checkpoint changed")
    meta = record["arms"][ARM]
    if (
        meta["parameters"] != job.data.PLAN["training"]["parameters"]
        or meta["greedy_identical"] is not True
        or not 0 <= meta["replay_error"] <= 1e-5
    ):
        raise ValueError("Unverified delivery checkpoint")
    return record["outputs"][path.name]


def frontend(name):
    if name == "native-wide":
        from scripts import v6_speaker_stream as reader

        return reader, "wide"
    if name == "native-gated":
        from scripts import v6_gated_stream as reader

        return reader, "gated"
    raise ValueError("Unknown native listener")


def load(name, stamp, audio):
    import torch

    from inkling_duplex.affect_tokens import AffectTokens
    from scripts import run_v6_native_code as job

    if name not in NATIVE or stamp != job.data.corpus.read("inputs"):
        raise ValueError("Mismatched reply inventory")
    job.data.protocol()
    record = job.data.read(job.PREDICTIONS)
    path = job.folder(record["job"]) / (ARM + ".pt")
    sha = check(path, record, ps.committed(job.data.DESIGN), ps.committed(job.data.INPUTS))
    tokens = AffectTokens.restore(
        torch.load(path, weights_only=True, map_location="cpu")
    ).requires_grad_(False)
    if (
        tokens.trainable != record["arms"][ARM]["parameters"]
        or tokens.rms != record["arms"][ARM]["rms"]
        or tokens.codes.shape[-1] != Span.embedding
    ):
        raise ValueError("Wrong delivery table size or RMS")
    runtime = None
    if audio:
        reader, arm = frontend(name)
        runtime = reader.build(arm, reader.reader(arm))
    return Weights(name, sha, Table(tokens)), runtime
