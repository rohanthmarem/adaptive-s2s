from __future__ import annotations

from time import perf_counter_ns as now, process_time_ns as cpu
from types import SimpleNamespace

from scripts.decode_d58.integrity import check_weights
from scripts.decode_d58.policy import STOPS, VOCAB
from scripts.decode_d58.score import OFFER, measured
from scripts.decode_d58.screen import issue, screen
from scripts.reasoning_audio_repair.common import pin, require

from .contract import prior, protocol
from .inputs import check_tokens, handoff, identity, signature
from .oracle import perform, retained


def anchor(agent, prompt, expected, row):
    from inkling_duplex.sentence_preview import Revocation, _Request
    from scripts.decode_d45_delivery import accepted

    class Native(_Request):
        def _submit(self, text, preview=False):
            require(preview and self.turn._current() and self.proposal and text == self.proposal.sentence
                    and row["offer_ns"] is None, "anchor preview")
            row["offer_ns"] = now() - self.start
            return True

    streams = agent.generator
    owner = streams.generator
    mx = owner._mx
    require(streams.released == 0 and owner.vocab == VOCAB and agent.stops == STOPS, "native stream")
    mx.synchronize()
    mx.clear_cache()
    start = mx.get_active_memory()
    row.update(arm="native", target_vocab=owner.vocab, draft_vocab=0, paired_calls=0, trajectory_sha256=pin([]))
    trial = Native(SimpleNamespace(agent=agent), "preview", Revocation())
    code = expected["code"]
    issue(agent, trial, row, streams, mx, prompt, code)
    require(row["status"] == "accepted" and row["offer_after"] == OFFER and streams.released == 1
            and trial.turn._current() and trial.proposal and trial.split and not trial.repeats, "native approval")
    tokens = tuple(trial.observed)
    check_tokens(tokens, expected)
    row["identity_sha256"] = pin(accepted(prompt, code, trial.observed, trial.text, trial.native, expected))
    require(row["identity_sha256"] == identity(expected), "native identity")
    measured(row)
    del trial
    mx.synchronize()
    mx.clear_cache()
    row["retained_bytes"] = mx.get_active_memory() - start
    require(mx.get_cache_memory() == 0, "anchor cache")
    retained(row)
    return tokens


def run(report, approved):
    expected = signature()
    prompt = handoff(expected)
    require(prompt == approved, "preload handoff")
    from scripts import decode_d45, decode_d47 as paced, v6_attention_reply as app
    from scripts.reasoning_audio_repair import slim_weights
    from scripts.reasoning_audio_repair.slim_pilot import bind

    app.fresh_process()
    auth = protocol()["authority"]
    baseline = prior.baseline()
    contract = paced.registration()
    require(slim_weights.PLAN["decoder"]["revision"] == auth["revision"]
            and contract.signature == pin(expected) and contract.anchor == auth["table_receipt_sha256"]
            and contract.table == baseline["digest_table_sha256"]
            and contract.table_bytes == baseline["digest_table_bytes"] and contract.runtime == baseline["runtime_sha256"],
            "language authority")
    decode_d45.exact(expected, contract.baseline, decode_d45.REQUEST + decode_d45.AUDIO)
    digests = paced.table(contract)
    import torch

    torch.set_num_threads(1)
    serving = dict(memory={})
    materialize = slim_weights.mlx_text
    mtp = {}
    report.update(signature_sha256=pin(expected), audio_jobs=0, language_loads=0,
                  context_sha256=auth["context_sha256"], table_receipt_sha256=contract.anchor)

    def keep(mx, tensors, weights, predicate):
        require(not mtp and not report["language_loads"], "multiple loads")
        report["language_loads"] += 1
        text = materialize(mx, tensors, weights, predicate)
        start, begin_cpu = now(), cpu()
        mtp.update((k, v) for k, v in text.items() if k.startswith("mtp."))
        report.update(retained_payload_bytes=check_weights(mtp, mx.float16),
                      retain_ns=now() - start, retain_cpu_ns=cpu() - begin_cpu)
        return text

    def serve(agent, streams, payload, active, folder, model, admitted):
        require(model is serving and active is contract and streams is payload is folder is None
                and model["decode"]["context"] == auth["context_sha256"] and mtp
                and handoff(expected) == prompt and "anchor" not in report, "sealed callback")
        code = expected["code"]
        report["anchor"] = {}
        tokens = anchor(agent, prompt, expected, report["anchor"])
        report["experiment"] = {}
        report["projection"] = screen(
            agent, mtp, tuple(prompt), code, agent.stops,
            expected=expected, capture_identity=identity(expected), evidence=report["experiment"],
        )
        require(not mtp and agent.generator.released == 1, "candidate isolation")
        report["oracle"] = {}
        perform(agent, prompt, code, tokens, expected, report["oracle"])
        report.update(released_streams=agent.generator.released, end_of_trials_ns=now() - admitted)

    paced.checkpoint(serving["memory"], "registered")
    require(handoff(expected) == approved, "prompt digest before loader")
    start, begin_cpu = now(), cpu()
    with bind(slim_weights, "mlx_text", keep), bind(paced, "serve", serve):
        paced.resident({"code": expected["code"]}, None, None, contract, digests, None, serving, start)
    report.update(resident_ns=now() - start, resident_cpu_ns=cpu() - begin_cpu)
    require(not mtp and handoff(expected) == approved and paced.registration().plan == contract.plan,
            "changed authority")
    decode = serving["decode"]
    proof = decode["loader"]
    report.update(allocator=proof, language_setup_ns=decode["language_setup_ns"],
                  checkpoint_sha256=proof["comparison"]["checkpoint"], digest_table_sha256=decode["digest_table_sha256"],
                  digest_table_bytes=decode["digest_table_bytes"], checkpoint_hash_ns=decode["checkpoint_hash_ns"],
                  loader_release_and_check_ns=report["resident_ns"] - report["end_of_trials_ns"])
