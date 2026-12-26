import json
from pathlib import Path

import pretrain_v6
import torch
import train_v6
from pretrain_v6 import pretrain
from torch import nn
from torch.nn import functional as F

from adaptive_s2s import streaming_affect
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def encode_depths(model, frames, depths):
    if (
        not depths
        or sorted(set(depths)) != list(depths)
        or depths[0] < 1
        or depths[-1] > len(model.layers)
    ):
        raise ValueError("Require distinct increasing layer numbers")
    states = []

    def capture(module, args, result):
        states.append(result[0])

    handles = [model.layers[i - 1].register_forward_hook(capture) for i in depths]
    try:
        encoded, _ = model.encode(frames)
        return encoded, states
    finally:
        for item in handles:
            item.remove()


def normalized(hidden):
    return F.layer_norm(hidden.float(), (hidden.size(-1),))


@torch.no_grad()
def projection(source, target, ridge):
    x, y = [normalized(h).flatten(0, 1) for h in (source, target)]
    if ridge <= 0 or len(x) != len(y):
        raise ValueError("Positive ridge and tick-matched states required")
    layer = nn.Linear(x.size(1), y.size(1), bias=False, device=x.device)
    covariance = x.T @ x
    covariance.diagonal().add_(ridge * len(x))
    solution = torch.linalg.solve(covariance, x.T @ y)
    layer.weight.copy_(solution.T)
    return layer


def match_path(head, source, target):
    x = head(normalized(source)).float()
    y = normalized(target)
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("Student and teacher ticks must coincide")

    def distance(a, b):
        return 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-5).mean()

    level = distance(x, y)
    change = (
        distance(x.diff(dim=1), y.diff(dim=1)) if x.size(1) > 1 else level.new_zeros(())
    )
    return level, change


class TeacherAlignment:
    def __init__(self, teacher, spec, identity):
        self.teacher = teacher.requires_grad_(False).eval()
        self.spec = spec
        self.metadata = {"recipe": spec, "teacher": identity}
        self.heads = nn.ModuleList()

    @torch.no_grad()
    def initialize(self, student, frames):
        init = self.spec["initialization"]
        if len(self.heads) or self.teacher is student:
            raise ValueError("Use distinct encoders and initialize once")
        self.teacher.to(frames.device)
        fitting = student.training
        frames = frames[: init["sample_windows"]]
        try:
            student.eval()
            _, x = encode_depths(student, frames, self.spec["student_layers"])
            _, y = encode_depths(self.teacher, frames, self.spec["teacher_layers"])
            with torch.random.fork_rng(
                devices=[frames.device] if frames.is_cuda else []
            ):
                self.heads.extend(
                    projection(a, b, init["ridge"]) for a, b in zip(x, y, strict=True)
                )
        finally:
            student.train(fitting)
        return list(self.heads.parameters())

    def __call__(self, student, corrupted, original):
        with torch.no_grad():
            _, target = encode_depths(
                self.teacher, original, self.spec["teacher_layers"]
            )
        hidden, source = encode_depths(student, corrupted, self.spec["student_layers"])
        parts = torch.stack(
            [
                torch.stack(match_path(head, x, y))
                for head, x, y in zip(self.heads, source, target, strict=True)
            ]
        ).mean(0)
        weights = self.spec["objective"]
        extra = weights["weight"] * (
            weights["absolute"] * parts[0] + weights["change"] * parts[1]
        )
        return hidden, extra, parts


def validate(args, config, teacher_path):
    run = config["continuation"]
    expected = {
        "width": args.width,
        "layers": args.layers,
        "batch": args.batch,
        "codes": args.codes,
        "seed": args.seeds[0],
        "epochs": args.pretrain_epochs,
        "learning_rate": args.pretrain_lr,
        "unit_weight": args.unit_weight,
        "dropout": args.dropout,
        "masked_fraction": args.masked_fraction,
    }
    if (
        not args.pretrain_only
        or args.seeds != [run["seed"]]
        or args.relation_weight
        or args.name != run["runs"][int(teacher_path is not None)]
        or args.lag != config["other_shift_ticks"]
        or config["teacher_shift_ticks"] != 0
        or any(run[k] != v for k, v in expected.items())
    ):
        raise ValueError("Mismatched continuation settings")
    if (
        train_v6.digest(args.init) != config["initial"]
        or train_v6.digest(args.index) != config["index_sha"]
        or teacher_path
        and train_v6.digest(teacher_path) != config["target"]
    ):
        raise ValueError("Mismatched pretraining artifacts")


def run(args, design, teacher_path):
    spec = json.loads(design.read_bytes())
    validate(args, spec, teacher_path)
    alignment = None
    if teacher_path:
        target = torch.load(teacher_path, map_location="cpu", weights_only=True)
        if (
            target["pretraining"]["index_sha"] != spec["index_sha"]
            or "training" in target
        ):
            raise ValueError("Require the matching unsupervised teacher")
        model = StreamingAffect(EncoderConfig(**target["config"]))
        model.load_state_dict(target["weights"])
        alignment = TeacherAlignment(model, spec, train_v6.digest(teacher_path))
        del target
    pretrain(args, alignment)
    stamp = {
        "design": train_v6.digest(design),
        "run": args.name,
        "files": {
            source.name: train_v6.digest(source)
            for source in map(
                Path,
                (
                    __file__,
                    pretrain_v6.__file__,
                    train_v6.__file__,
                    streaming_affect.__file__,
                ),
            )
        },
    }
    (args.out / "continuation.json").write_text(json.dumps(stamp, indent=2) + "\n")
    train_v6.finish(args)


if __name__ == "__main__":
    options = train_v6.parse(pretraining=True)
    teacher = Path("teacher.pt")
    run(options, Path("distill_protocol.json"), teacher if teacher.is_file() else None)
