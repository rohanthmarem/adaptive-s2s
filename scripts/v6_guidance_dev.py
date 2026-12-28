import json
from collections import Counter

import numpy as np
import torch

from inkling_duplex.delivery_guidance import Guidance, branches, distribution, shifted
from scripts import v6_delivery_guidance as run
from scripts import v6_delivery_source as source
from scripts.local_gpu import acquire_gpu


def comparison(a, b, config):
    import mlx.core as mx

    raw, ok = distribution(a, b, config, mx)
    scores = np.asarray(raw)
    if not ok.item():
        raise ValueError("Invalid logits")
    q = torch.tensor(np.asarray(b), dtype=torch.float64).log_softmax(1)
    logits = torch.tensor(np.asarray(a)[0], dtype=torch.float64)
    base = logits - logits.max()
    permitted = base >= np.log(config.floor)
    candidate = base + config.gain * (q[0] - q[1]).clamp(-config.clip_nats, config.clip_nats)
    candidate[~permitted] = -torch.inf
    expected = candidate.numpy()
    np.testing.assert_allclose(scores, expected, atol=1e-4, rtol=0)
    if np.argmax(scores) != np.argmax(expected):
        raise ValueError("Unmatched token")
    return float(np.max(np.abs(scores[np.isfinite(scores)] - expected[np.isfinite(scores)])))


def audit(model, table, render, stops, panel):
    import mlx.core as mx

    codes = torch.eye(run.probe.K)
    setting = Guidance(run.CFG["floor"], run.CFG["clip_nats"], run.CFG["gain"])
    stats = Counter()
    errors = []
    for index, (speaker, alternate) in enumerate(panel):
        if (
            speaker["text"] != alternate["text"]
            or speaker["split"] != "validation"
            or alternate["split"] != "validation"
        ):
            raise ValueError("Development only")
        source_text = speaker["text"]
        cases, rows = run.schedule([source_text], render)
        text = torch.tensor([run.prompt(render, source_text, 0)])
        audio = torch.tensor([run.data.token_prompt(render, source_text, run.data.TABLE["tokens"])])
        pred = 1 + index % 4
        args = (model, text, audio, run.infer.PAD, stops, run.infer.LIMIT, table)

        def replay(q, args=args, codes=codes):
            return list(shifted(*args, codes[[q]], codes[[0]], setting)[0])

        base = run.generate(model, table, stops, cases[rows[0]["text"]])
        if base["tokens"] != replay(0):
            raise ValueError("Neutral changed")
        observed = run.generate(model, table, stops, cases[rows[0]["steered"][pred]])
        run.validate(observed, stops)
        if observed["tokens"] != replay(pred):
            raise ValueError("Acoustic replay changed")
        stats.update(
            rows=1,
            neutral=1,
            reproduced=1,
            changed=int(observed["tokens"] != base["tokens"]),
            finished=int(observed["tokens"][-1] in stops),
        )
        words = model.text.make_cache()
        styles = model.text.make_cache()
        ids, _ = model.prefix(text, run.infer.PAD)
        tokens, features = branches(
            model, audio, run.infer.PAD, table, codes[[pred]], codes[[0]], mx
        )
        for j, t in enumerate(observed["tokens"][:4]):
            a = model.advance(ids, words)
            b = model.advance(tokens, styles, features if not j else None)
            errors.append(comparison(a, b, setting))
            raw, _ = distribution(a, b, setting, mx)
            if int(mx.argmax(raw).item()) != t:
                raise ValueError("Cache drift")
            ids = mx.array([[t]], dtype=mx.int32)
            tokens = mx.array([[t], [t]], dtype=mx.int32)
    return {"counters": dict(stats), "steps": len(errors), "max_abs": max(errors)}


def main():
    run.data.ps.committed(run.PLAN)
    panel = source.pairs(source.read_index(), source.DATA["totals"])["validation"]
    if len(panel) != 230:
        raise ValueError("Incomplete validation")
    render, _, stops = run.data.reply.tokenizer()
    table = run.report.tables()["requested"]
    model = run.infer.reply.load_decoder("mlx")
    receipt = audit(model, table, render, stops, [panel[i] for i in range(0, 230, 20)])
    print(json.dumps(receipt), flush=True)
    codes = run.data.pins((*run.CODE, "scripts/v6_guidance_dev.py"))
    run.data.seal(
        "guidance_dev", receipt | {"sources": codes, "plan": run.data.ps.committed(run.PLAN)}
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with acquire_gpu("v6 guidance development"):
        main()
