from copy import deepcopy
from itertools import chain

import torch
from torch import nn

if __package__:
    from .grounded import Grounded, WIDTH
else:
    from grounded import Grounded, WIDTH

try:
    from scripts import v6_grounded_extract as extract
except ModuleNotFoundError as missing:
    if missing.name != "scripts":
        raise
    import v6_grounded_extract as extract


_LAYOUT = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 6


def _qwen():
    import transformers

    if transformers.__version__ != "5.27.1":
        raise ValueError("Expected Transformers 5.27.1 for the Qwen3.5 prefix")
    from transformers.models.qwen3_5 import modeling_qwen3_5

    return modeling_qwen3_5


def _validate_model(lm, reader):
    qwen = _qwen()
    if (
        type(lm) is not qwen.Qwen3_5ForCausalLM
        or type(lm.model) is not qwen.Qwen3_5TextModel
        or type(reader) is not Grounded
        or reader.pooling not in ("attention", "mean")
        or extract.TAP != 20
    ):
        raise ValueError("Expected the P43 Qwen3.5 decoder and grounded reader")
    body = lm.model
    cfg = body.config
    embed = lm.get_input_embeddings()
    head = lm.get_output_embeddings()
    if (
        cfg.model_type != "qwen3_5_text"
        or cfg.hidden_size != WIDTH
        or cfg.num_hidden_layers != len(_LAYOUT)
        or tuple(cfg.layer_types) != _LAYOUT
        or cfg._attn_implementation != "sdpa"
        or getattr(cfg, "is_causal", True) is not True
        or cfg.tie_word_embeddings is not True
        or (cfg.output_hidden_states is not None and cfg.output_hidden_states is not False)
        or cfg.output_attentions
        or cfg.return_dict is not True
        or type(body.layers) is not nn.ModuleList
        or len(body.layers) != len(_LAYOUT)
        or type(body.norm) is not qwen.Qwen3_5RMSNorm
        or type(body.rotary_emb) is not qwen.Qwen3_5TextRotaryEmbedding
        or body.rotary_emb.rope_type != "default"
        or type(embed) is not nn.Embedding
        or embed is not body.embed_tokens
        or embed.weight.shape != (cfg.vocab_size, WIDTH)
        or embed.weight.dtype != torch.float16
        or type(head) is not nn.Linear
        or head.bias is not None
        or head.weight is not embed.weight
    ):
        raise ValueError("Expected the tied mixed-attention FP16 Qwen3.5 text stack")
    for i, (block, kind) in enumerate(zip(body.layers, _LAYOUT, strict=True)):
        if type(block) is not qwen.Qwen3_5DecoderLayer or block.block_type != kind:
            raise ValueError(f"Unexpected decoder block at {i}")
        if kind == "linear_attention":
            mixer = getattr(block, "linear_attn", None)
            valid = type(mixer) is qwen.Qwen3_5GatedDeltaNet
        else:
            mixer = getattr(block, "self_attn", None)
            valid = type(mixer) is qwen.Qwen3_5Attention and mixer.is_causal is True
        if not valid or mixer.layer_idx != i:
            raise ValueError(f"Unexpected token mixer at {i}")
    device = embed.weight.device
    if (
        device.type == "meta"
        or any(
            m.training
            or m._forward_hooks
            or m._forward_pre_hooks
            or getattr(m, "_hf_hook", None) is not None
            for m in chain(lm.modules(), reader.modules())
        )
        or any(
            p.requires_grad or p.grad is not None or p.device != device
            for p in chain(lm.parameters(), reader.parameters())
        )
        or any(p.dtype != torch.float32 for p in reader.parameters())
    ):
        raise ValueError("Expected colocated frozen evaluation modules without active callbacks")
    return cfg.vocab_size, device


def _isolated(module):
    shared = {id(p): p for p in module.parameters()}
    view = deepcopy(module, shared)
    if any(a is b for a, b in zip(view.modules(), module.modules(), strict=True)) or any(
        a is not b for a, b in zip(view.parameters(), module.parameters(), strict=True)
    ):
        raise ValueError("Could not share frozen parameters in a private module tree")
    return view


def _features(table, vocab, device, trim, tap):
    lengths = extract.validate(table, vocab)
    ends = lengths
    if trim:
        mask = table["current"]
        ends = mask.shape[1] - mask[:, ::-1].argmax(1)
    ids = torch.from_numpy(table["ids"]).to(device)
    hidden = ids.new_zeros((*ids.shape, WIDTH), dtype=torch.float16)
    for length, rows in extract.groups(ends):
        indices = torch.as_tensor(rows, device=device)
        tokens = ids.index_select(0, indices)[:, :length].contiguous()
        states = tap(tokens)
        if (
            not isinstance(states, torch.Tensor)
            or states.shape != (*tokens.shape, WIDTH)
            or states.dtype != torch.float16
            or states.device != device
        ):
            raise ValueError("Unexpected layer-20 decoder states")
        hidden[:, :length].index_copy_(0, indices, states)
    if not hidden.isfinite().all():
        raise ValueError("Nonfinite layer-20 decoder states")
    return {
        "hidden": hidden,
        "lengths": torch.from_numpy(lengths).to(device),
        **{k: torch.from_numpy(table[k]).to(device) for k in ("prior", "current", "cue")},
    }


class _Policy:
    def __init__(self, body, reader, trim_suffix):
        self._body = body
        self._reader = reader
        self._trim = trim_suffix
        self._vocab = body.config.vocab_size
        self._device = body.embed_tokens.weight.device
        self._versions = tuple(
            (p, p._version) for p in chain(self._body.parameters(), self._reader.parameters())
        )

    @torch.no_grad()
    def features(self, table):
        if any(
            p.requires_grad or p.grad is not None or p._version != version
            for p, version in self._versions
        ):
            raise ValueError("Frozen policy weights changed after binding")
        return _features(table, self._vocab, self._device, self._trim, self._tap)

    @torch.no_grad()
    def __call__(self, table):
        return self._reader(**self.features(table))


class ActionPrefix(_Policy):
    def __init__(self, lm, reader, *, trim_suffix=True):
        if type(trim_suffix) is not bool:
            raise ValueError("Expected a boolean suffix option")
        _validate_model(lm, reader)
        body = _isolated(lm.model)
        del body.layers[extract.TAP:]
        body.norm = nn.Identity().eval()
        super().__init__(body, _isolated(reader), trim_suffix)

    def _tap(self, ids):
        embeddings = self._body.embed_tokens(ids)
        result = self._body(inputs_embeds=embeddings, use_cache=False)
        if result.cache is not None:
            raise ValueError("Unexpected cache in a stateless policy request")
        return result.last_hidden_state


class ActionReference(_Policy):
    def __init__(self, lm, reader, action):
        vocab, device = _validate_model(lm, reader)
        if (
            not isinstance(action, (tuple, list))
            or len(action) != 2
            or any(type(t) is not int or not 0 <= t < vocab for t in action)
            or action[0] == action[1]
        ):
            raise ValueError("Expected two distinct action tokens")
        super().__init__(lm.model, reader, False)
        self._lm = lm
        self._action = torch.tensor(action, dtype=torch.long, device=device)

    def _tap(self, ids):
        margin, states = extract._forward(self._lm, ids, self._action, capture=True)
        if not margin.isfinite().all():
            raise ValueError("Nonfinite baseline action margin")
        return states
