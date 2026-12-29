import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VOCAB = 248320
RESERVED = 248044
WIDTH = 1024
RANK = 8
WINDOW = 8
BOUND = math.log(2)
SEED = 291947
STEPS = 48


class Selection(NamedTuple):
    step: Tensor
    ids: Tensor
    logp: Tensor
    valid: Tensor


class Sites(NamedTuple):
    hidden: Tensor
    embeddings: Tensor
    logp: Tensor
    valid: Tensor


class TrainBatch(NamedTuple):
    teacher: Sites
    anchor: Tensor
    lengths: Tensor
    slot: Tensor
    rollout: Sites
    chrf: Tensor


def _check(x, shape, dtype=None):
    if not isinstance(x, Tensor) or x.shape != shape:
        raise ValueError(f"Expected a tensor of shape {shape}")
    if dtype is None:
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("Expected finite floating point values")
    elif x.dtype != dtype:
        raise ValueError(f"Expected tensor dtype {dtype}")


def ordinary_mask(special_ids, stops, *, size=VOCAB, device=None):
    stops = tuple(stops)
    excluded = (*special_ids, *stops)
    if (
        type(size) is not int or not 4 <= size <= VOCAB
        or any(type(v) is not int or not 0 <= v < size for v in excluded)
        or len(stops) != 2 or stops[0] == stops[1]
    ):
        raise ValueError("Expected in-vocabulary special IDs and two distinct stops")
    ordinary = torch.arange(size, device=device) < RESERVED
    ordinary[sorted(set(excluded))] = False
    return ordinary


@torch.no_grad()
def first_eligible(logits, ordinary, live, *, offset=0):
    if logits.ndim != 3 or not 4 <= logits.shape[2] <= VOCAB or type(offset) is not int or offset < 0:
        raise ValueError("Expected [batch, time, vocabulary] and a nonnegative offset")
    batch, time, vocab = logits.shape
    _check(ordinary, (vocab,), torch.bool)
    _check(live, (batch, time), torch.bool)
    device = logits.device
    if ordinary.device != device or live.device != device or ordinary[RESERVED:].any():
        raise ValueError("Masks must share the logits device and exclude reserved tokens")
    length = min(time, max(0, WINDOW - offset))
    if batch == 0 or length == 0:
        valid = torch.zeros(batch, 4, dtype=torch.bool, device=device)
        valid[:, 0] = True
        return Selection(
            torch.full((batch,), -1, dtype=torch.long, device=device),
            torch.full((batch, 4), -1, dtype=torch.long, device=device),
            torch.zeros(batch, 4, dtype=torch.float64, device=device),
            valid,
        )

    search = logits[:, :length].clone()
    _check(search, (batch, length, vocab))
    peaks, tokens = [], []
    for _ in range(4):
        peak, token = search.max(dim=-1)
        peaks.append(peak.double())
        tokens.append(token)
        search.scatter_(-1, token[..., None], -torch.inf)
    top = torch.stack(tokens, dim=-1)
    near = peaks[0][..., None] - torch.stack(peaks, dim=-1) <= BOUND
    keep = ordinary[top] & near
    eligible = live[:, :length] & keep[..., 0] & (keep.sum(dim=-1) >= 2)
    active = eligible.any(dim=-1)
    first = eligible.long().argmax(dim=-1)
    rows = torch.arange(batch, device=device)
    available = keep[rows, first] & active[:, None]
    order = (torch.arange(4, device=device) + 4 * (~available).long()).argsort(dim=-1)
    ids = top[rows, first].gather(1, order)
    valid = available.gather(1, order)
    centered = logits[rows, first].double() - peaks[0][rows, first, None]
    logp = centered.gather(1, ids) - centered.logsumexp(dim=1, keepdim=True)
    ids.masked_fill_(~valid, -1)
    logp.masked_fill_(~valid, 0)
    valid[:, 0] = True
    return Selection(torch.where(active, first + offset, -1), ids, logp, valid)


def _valid_mask(valid, shape):
    _check(valid, (*shape, 4), torch.bool)
    if not valid[..., 0].all():
        raise ValueError("Slot zero must always be present")


def _sites(x, shape):
    _check(x.hidden, (*shape, WIDTH))
    _check(x.embeddings, (*shape, 4, WIDTH))
    _probabilities(x.logp, x.valid, shape)


def _probabilities(logp, valid, shape):
    _valid_mask(valid, shape)
    _check(logp, valid.shape)
    if logp.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected full-vocabulary log probabilities in fp32 or fp64")
    lp = logp.detach().double()
    if (
        (lp > 0).any()
        or ((lp != 0) & ~valid).any()
        or ((lp[..., 0] != 0) & ~valid[..., 1:].any(dim=-1)).any()
        or ((lp > lp[..., :1]) & valid).any()
        or ((lp[..., :1] - lp > BOUND + 1e-6) & valid).any()
        or ((lp.exp() * valid).sum(dim=-1) > 1 + 1e-6).any()
    ):
        raise ValueError("Invalid winner, padding, candidate window or probability mass")


def _correction(delta, valid):
    _check(delta, valid.shape)
    if (
        (delta[..., 0] != 0).any()
        or ((delta != 0) & ~valid).any()
        or (delta.double().abs() > BOUND).any()
    ):
        raise ValueError("Only valid nonwinners can receive a bounded shift")


def _features(x):
    return F.normalize(x.detach().float(), dim=-1, eps=1e-6) * math.sqrt(WIDTH)


class ToneBranch(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator(device="cpu").manual_seed(SEED)

        def projection():
            value = torch.randn(RANK, WIDTH, generator=rng, dtype=torch.float32, device="cpu")
            return nn.Parameter(value / math.sqrt(WIDTH))

        self.state = projection()
        self.token = projection()
        self.code = nn.Parameter(torch.zeros(4, RANK, dtype=torch.float32, device="cpu"))

    def _shifts(self, hidden, embeddings, codes, valid):
        with torch.autocast(device_type=self.code.device.type, enabled=False):
            h = F.linear(hidden, self.state)
            e = F.linear(embeddings, self.token)
            log_d = F.linear(h.unsqueeze(-2) * e, self.code).log_softmax(dim=-1)
            index = codes[..., None, None].expand(*codes.shape, 4, 1)
            evidence = log_d.gather(-1, index).squeeze(-1).double()
            shift = (evidence - evidence[..., :1]).clamp(-BOUND, BOUND)
            return shift.masked_fill(~valid, 0)

    def forward(self, hidden, embeddings, codes, valid):
        _check(codes, hidden.shape[:-1], torch.long)
        _check(hidden, (*codes.shape, WIDTH))
        _check(embeddings, (*codes.shape, 4, WIDTH))
        _valid_mask(valid, codes.shape)
        if (codes < 0).any() or (codes >= 4).any():
            raise ValueError("Unknown condition")
        if torch.is_grad_enabled() and torch.is_inference(codes):
            codes = codes.clone()
        delta = self._shifts(_features(hidden), _features(embeddings), codes, valid)
        _correction(delta, valid)
        return delta


@torch.no_grad()
def choose(ids, logp, delta, valid):
    _probabilities(logp, valid, ids.shape[:-1])
    _check(ids, valid.shape, torch.long)
    _correction(delta, valid)
    active = valid[..., 1:].any(dim=-1, keepdim=True)
    real = active & valid
    if ((ids != -1) & ~real).any() or (((ids < 0) | (ids >= RESERVED)) & real).any():
        raise ValueError("Expected ordinary candidate IDs or -1 for absent tokens")
    scores = (logp.double() + delta.double()).masked_fill(~valid, -torch.inf)
    tied = scores == scores.amax(dim=-1, keepdim=True)
    return ids.masked_fill(~tied, VOCAB).argmin(dim=-1)


def _check_slot(slot, valid):
    _check(slot, valid.shape[:-1], torch.long)
    if (slot < -1).any() or (slot > 3).any():
        raise ValueError("Expected a candidate slot or -1")
    available = valid.gather(-1, slot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    if ((slot >= 0) & ~(available & valid[..., 1:].any(dim=-1))).any():
        raise ValueError("Gold cannot point to padding or a virtual no-op")


def _change(slot, mass, delta):
    shift = delta.double()
    extra_mass = (mass * shift.expm1()).sum(dim=-1)
    gold = shift.gather(-1, slot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return gold.masked_fill(slot == -1, 0) - torch.log1p(extra_mass)


def logp_change(slot, logp, delta, valid):
    _probabilities(logp, valid, slot.shape)
    _check_slot(slot, valid)
    _correction(delta, valid)
    return _change(slot, logp.detach().double().exp() * valid, delta)


def _teacher_shape(anchor, lengths):
    shape = (len(anchor), 4, 4)
    _check(anchor, shape)
    _check(lengths, shape[:2], torch.long)
    if (anchor > 0).any() or (lengths < 2).any():
        raise ValueError("Expected mean log probabilities with stop-inclusive target lengths")
    return shape


def adjust_scores(anchor, lengths, slot, logp, delta, valid):
    shape = _teacher_shape(anchor, lengths)
    _check(slot, shape, torch.long)
    change = logp_change(slot, logp, delta, valid)
    return anchor.detach().double() + change / lengths.double()[:, None]


@torch.no_grad()
def _payoffs(chrf, valid, rotate):
    _check(chrf, (*valid.shape, 4))
    if (
        type(rotate) is not bool
        or (chrf < 0).any() or (chrf > 100).any()
        or ((chrf != 0) & ~valid.unsqueeze(-1)).any()
    ):
        raise ValueError("Expected chrF in [0, 100] with zero-padded outcomes")
    codes = torch.arange(4, device=chrf.device)
    if rotate:
        neighbours = (codes[:, None] + codes + 1) % 4
        distance = valid[..., neighbours].long().argmax(dim=-1)
        successor = (codes + distance + 1) % 4
        chrf = chrf.gather(2, successor[..., None].expand_as(chrf))
    actions = torch.cartesian_prod(codes, codes, codes, codes)
    available = valid[:, codes, actions].all(dim=-1)
    f = chrf.double()[:, codes, actions]
    preferred = f.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) - f > 1e-6
    i, j = torch.triu_indices(4, 4, offset=1, device=f.device)
    wins = (preferred[..., i, j] & preferred[..., j, i]).sum(dim=-1)
    return actions, wins.masked_fill(~available, -1)


def _hinge(logp, delta, actions, wins):
    codes = torch.arange(4, device=logp.device)
    z = (logp - logp[..., :1] + delta)[:, codes, actions].sum(dim=-1)
    best = wins.amax(dim=-1, keepdim=True)
    regret = (best - wins).double() / 6
    offender = (z + regret).masked_fill(wins < 0, -torch.inf).amax(dim=-1)
    target = z.masked_fill(wins != best, -torch.inf).amax(dim=-1)
    return {
        "free": (offender - target).mean(),
        "oracle": best.double().mean() / 6,
        "anchor_free": wins[:, 0].double().mean() / 6,
        "oracle_gain": regret[:, 0].mean(),
    }


def rollout_loss(logp, delta, valid, chrf, *, rotate=False):
    if len(logp) == 0:
        raise ValueError("Expected a nonempty rollout batch")
    _probabilities(logp, valid, (len(logp), 4))
    _correction(delta, valid)
    table = _payoffs(chrf, valid, rotate)
    return _hinge(logp.detach().double(), delta, *table)


def _prepare(model, batch, rotate):
    teacher, anchor, lengths, slot, rollout, chrf = batch
    shape = _teacher_shape(anchor, lengths)
    if not 1 <= shape[0] <= 271:
        raise ValueError("Expected one to 271 training queries")
    if any(t.device != model.code.device for t in (*teacher, *rollout, anchor, lengths, slot, chrf)):
        raise ValueError("All cache tensors and the controller must share one device")
    _sites(teacher, shape)
    _sites(rollout, shape[:2])
    _check_slot(slot, teacher.valid)
    table = _payoffs(chrf, rollout.valid, rotate)
    anchor = anchor.detach().double().contiguous()
    anchor_nll = -anchor.diagonal(dim1=1, dim2=2).mean()
    mass = teacher.logp.detach().double().exp() * teacher.valid
    denominator = lengths.double()[:, None]
    i, j = torch.triu_indices(4, 4, offset=1, device=anchor.device)

    def bind(site):
        h = _features(site.hidden)
        e = _features(site.embeddings)
        index = torch.arange(4, device=h.device)
        shape = site.valid.shape[:-1]
        codes = index.view(1, 4, *([1] * (len(shape) - 2))).expand(shape)
        return lambda: model._shifts(h, e, codes, site.valid)

    teacher_delta = bind(teacher)
    rollout_delta = bind(rollout)
    base = rollout.logp.detach().double()

    def calculate():
        correction = _change(slot, mass, teacher_delta()) / denominator
        scores = anchor + correction
        own = scores.diagonal(dim1=1, dim2=2)
        gaps = own.unsqueeze(-1) - scores
        weak = F.softplus(-torch.minimum(gaps[:, i, j], gaps[:, j, i]) / 0.04).mean()
        free = _hinge(base, rollout_delta(), *table)
        return {
            **free,
            "weak": weak,
            "loss": weak + free["free"],
            "anchor_nll": anchor_nll,
            "nll": -own.mean(),
            "nll_excess": -correction.diagonal(dim1=1, dim2=2).mean(),
        }

    return calculate


def objective(model, batch, *, rotate=False):
    return _prepare(model, batch, rotate)()


def _numbers(values):
    vector = torch.stack(tuple(values.values())).detach()
    if not torch.isfinite(vector).all():
        raise FloatingPointError("Nonfinite branch objective")
    return dict(zip(values, vector.tolist(), strict=True))


def _unit_gradient(loss, parameters, retain_graph=False):
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph)
    vector = torch.cat([g.flatten() for g in grads]).double()
    if not torch.isfinite(vector).all():
        raise FloatingPointError("Nonfinite branch gradient")
    return vector / torch.linalg.vector_norm(vector).clamp_min(1e-12)


@torch.no_grad()
def _write(parameters, vector):
    blocks = vector.split([p.numel() for p in parameters])
    for p, block in zip(parameters, blocks, strict=True):
        p.copy_(block.view_as(p))


@torch.enable_grad()
def _fit(model, batch, rotate, steps):
    parameters = tuple(model.parameters())
    if torch.is_inference_mode_enabled() or any(torch.is_inference(p) for p in parameters):
        raise ValueError("Create and train the controller outside inference mode")
    for p, initial in zip(parameters, ToneBranch().parameters(), strict=True):
        if p.dtype != torch.float32 or not torch.equal(p.detach().cpu(), initial):
            raise ValueError("Each fit starts from the fixed controller initialization")
    calculate = _prepare(model, batch, rotate)
    with torch.no_grad():
        initial = _numbers(calculate())
    if initial["nll_excess"] != 0 or initial["nll"] != initial["anchor_nll"]:
        raise ValueError("Initial controller must reproduce the frozen anchor")
    trace = []
    for _ in range(steps):
        current = calculate()
        descent = _unit_gradient(current["loss"], parameters, retain_graph=True)
        normal = _unit_gradient(current["nll_excess"], parameters)
        projected = descent + (0.05 - descent.dot(normal)).clamp_min(0) * normal
        start = torch.cat([p.detach().flatten() for p in parameters]).double()
        accepted = False
        backtracked = False
        report = _numbers(current)
        scale = 0.0
        with torch.no_grad():
            try:
                if descent.any():
                    for attempt in range(9):
                        direction = descent if attempt == 0 else projected
                        rate = 0.05 * 0.5 ** max(0, attempt - 1)
                        _write(parameters, start - rate * direction)
                        candidate = _numbers(calculate())
                        if (
                            candidate["nll_excess"] <= 0
                            and candidate["nll"] <= initial["anchor_nll"]
                            and candidate["loss"] <= report["loss"]
                        ):
                            accepted = True
                            backtracked = attempt > 0
                            report = candidate
                            scale = rate
                            break
            finally:
                if not accepted:
                    _write(parameters, start)
        trace.append({
            "loss": report["loss"],
            "nll_excess": report["nll_excess"],
            "scale": scale,
            "backtracked": backtracked,
        })
    kept = sum(x["scale"] > 0 for x in trace)
    return {
        "steps": steps,
        "accepted": kept,
        "blocked": steps - kept,
        "backtracked": sum(x["backtracked"] for x in trace),
        "max_nll_excess": max(x["nll_excess"] for x in trace),
        "initial": initial,
        "final": report,
        "trace": trace,
    }


def fit(model, batch, *, rotate=False):
    return _fit(model, batch, rotate, STEPS)


def smoke(batch):
    if len(batch.anchor) < 2:
        raise ValueError("Smoke requires the first two training queries")
    tiny = TrainBatch(
        Sites(*(x[:2] for x in batch.teacher)),
        batch.anchor[:2], batch.lengths[:2], batch.slot[:2],
        Sites(*(x[:2] for x in batch.rollout)),
        batch.chrf[:2],
    )
    return _fit(ToneBranch().to(batch.anchor.device), tiny, False, 8)
