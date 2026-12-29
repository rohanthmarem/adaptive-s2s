from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import decode_qwen_speech as speech
from decode_confirm.design import IDS, PRIOR_IDS, geometry, verify_signatures
from decode_kernels.analysis import valid


def inputs(spec):
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids

    folder = Path(spec["vocab_dir"])
    valid(folder.name == spec["revision"], "vocab_revision")
    for name, digest in spec["vocab_sha256"].items():
        valid(speech.prior.digest(folder / name) == digest, "vocab_" + name)
    vocab = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in spec["stopping"]]
    valid(None not in stops and len(set(stops)) == 2 and vocab.pad_token_id == spec["pad"]
          and list(resolve_audio_token_ids(vocab)) == spec["audio_start_pad_end"], "vocabulary")
    for path in (speech.LANGUAGE, speech.SPEECH):
        valid(not path.is_symlink() and speech.prior.digest(path) == spec["validation_files"][str(path)], "input_pin")
    with np.load(speech.LANGUAGE, allow_pickle=False) as language, np.load(speech.SPEECH, allow_pickle=False) as archive:
        ids = torch.from_numpy(language["audio"])
        slots = torch.from_numpy(archive["small"])
    valid(ids.dtype == torch.int32 and ids.ndim == 2 and ids.size(1) <= spec["max_prompt"]
          and slots.ndim == 3 and len(slots) == len(ids) == 50, "validation_geometry")
    return Panel(spec, ids, slots), stops


class Panel:
    def __init__(self, spec, ids, slots):
        self.spec = spec
        self.ids = ids
        self.slots = slots
        self.manifest = self.fingerprint()
        self.distinct = verify_signatures(self.manifest)
        valid(all(row["shape"] == spec["expected_shapes"][row["index"]]
                  for group in ("prior", "current") for row in self.manifest[group]), "row_geometry")
        prior = self.manifest["prior"]
        evidence = dict(selected=list(PRIOR_IDS), shapes=[row["shape"] for row in prior],
                        sha256=[[row["prompt_sha256"], row["slots_sha256"]] for row in prior])
        valid(evidence == spec["previous_validation"], "prior_row_signatures")
        valid(spec["selected"] == list(IDS), "row_rule")
        self.shapes = {row["index"]: row["shape"] for row in self.manifest["current"]}
        self.geometry = geometry(spec, self.manifest)

    def __getitem__(self, i):
        valid(i in IDS, "unexpected_prompt")
        return self.prepare(i)

    def prepare(self, i):
        return speech.trim(self.ids[i:i + 1], self.slots[i:i + 1], self.spec["pad"],
                           self.spec["audio_start_pad_end"])

    def fingerprint(self):
        def describe(i):
            prompt, slots = self.prepare(i)
            return dict(index=i, shape=[prompt.size(1), slots.size(1)],
                        prompt_sha256=speech.key(prompt), slots_sha256=speech.key(slots))

        return dict(current=[describe(i) for i in IDS], prior=[describe(i) for i in PRIOR_IDS],
                    padded=[speech.key(self.ids), speech.key(self.slots)])
