from copy import deepcopy
from dataclasses import asdict

import torch
from torch import nn

from adaptive_s2s.streaming_affect import EncoderConfig

POOLS = ("uniform", "activation", "valence")


def pooled(source, reader):
    if hasattr(source, "pool") and reader in ("uniform", "original"):
        pool = deepcopy(source.pool)
    elif hasattr(source, "valence") and reader in POOLS:
        pool = deepcopy(source.activation if reader == "activation" else source.valence)
    else:
        raise ValueError("Unknown readout")
    if pool.adapter is not None and not hasattr(source, "pool"):
        raise ValueError("Expected a frozen attentive pool")
    if reader == "uniform":
        pool.adapter = None
        with torch.no_grad():
            pool.score[-1].weight.zero_()
            pool.score[-1].bias.zero_()
            pool.output.reset_parameters()
    return pool.requires_grad_(False).eval()


def repack(source, reader, actor, listener, calibration):
    if not hasattr(source, "architecture"):
        return from_original(source, reader, actor, listener, calibration)
    if source.architecture != "joint":
        raise ValueError("Only a shared joint body has one cache per tick")
    width = source.norm.weight.numel()
    frame = source.frame[0].out_features
    layer = source.blocks[0]
    if width not in (2 * frame, 4 * frame) or source.down[0].in_features != 4 * frame:
        raise ValueError("Unexpected input projection")
    if any(
        not isinstance(head, nn.Linear)
        or head.weight.shape != (8, 2 * width)
        or head.bias is None
        for head in (actor, listener)
    ):
        raise ValueError("Expected two trained eight-class linear heads")
    cfg = EncoderConfig(
        features=source.center.numel(),
        width=width,
        layers=len(source.blocks),
        heads=layer.heads,
        expansion=layer.ff[1].out_features // width,
        kernel=layer.context + 1,
        dropout=layer.drop.p,
    )
    weights = {"center": source.center.detach(), "scale": source.scale.detach()}
    for name, part in [
        ("frame", source.frame),
        ("down", source.down),
        ("layers", source.blocks),
        ("norm", source.norm),
        ("pool", pooled(source, reader)),
        ("head.1", actor),
        ("listener.1", listener),
    ]:
        weights.update({f"{name}.{k}": v for k, v in part.state_dict().items()})
    if width == 4 * frame:
        for k in ("frame.0.weight", "frame.0.bias", "frame.1.weight", "frame.1.bias"):
            weights[k] = torch.cat((weights[k], weights[k]))
        steps = weights["down.0.weight"].reshape(width, 4, frame)
        weights["down.0.weight"] = (
            torch.cat((steps, steps), dim=2).reshape(width, -1) * 0.5
        )
    return {"config": asdict(cfg), "weights": weights, "calibration": dict(calibration)}


def from_original(source, reader, actor, listener, calibration):
    if reader not in ("original", "uniform"):
        raise ValueError("Unexpected original pool")
    weights = source.state_dict()
    for name, head in (("head", actor), ("listener", listener)):
        if head.out_features != 8 or head.in_features != source.cfg.width * 2:
            raise ValueError("Unexpected classifier size")
        weights.update({f"{name}.1.{k}": v for k, v in head.state_dict().items()})
    values = {key: v for key, v in weights.items() if not key.startswith("pool.")}
    values.update(
        {f"pool.{k}": v for k, v in pooled(source, reader).state_dict().items()}
    )
    config = asdict(source.cfg)
    if reader == "uniform":
        config["pool_width"] = 0
    return {"config": config, "weights": values, "calibration": dict(calibration)}
