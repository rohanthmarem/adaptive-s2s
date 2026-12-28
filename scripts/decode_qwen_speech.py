from __future__ import annotations

import hashlib
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch

import decode_qwen_pair as paired
import decode_qwen_pair_model as prior
from decode_kernels.analysis import valid
from decode_qwen_pair_stats import ARMS, check_ids, order, split_times
from decode_qwen_speech_guard import breakpoints, select
from inkling_duplex.acoustic_generation import greedy_tokens
from inkling_duplex.qwen_cpu_decode import cached_cpu
from inkling_duplex.timed_bridge import TimedBridge, validate_mask

LANGUAGE = Path("out/encoder_v6/replies/inputs/val_language.npz")
SPEECH = Path("out/encoder_v6/replies/resolution/inputs/val_ordered.npz")


def trim(ids, slots, pad, markers):
    valid(ids.ndim == 2 and ids.size(0) == 1 and slots.shape[:1] == (1,)
          and slots.size(-1) == 772 and slots.dtype == torch.float32, "row_shape")
    count = int(validate_mask(slots).sum())
    length = int((ids != pad).sum())
    prompt = ids[:, :length].long().contiguous()
    valid(length > 1 and not (prompt == pad).any() and (ids[:, length:] == pad).all(), "right_padding")
    start, slot, end = markers
    values = prompt[0].tolist()
    valid(values.count(start) == values.count(end) == 1 and values.count(slot) == count
          and values[values.index(start):values.index(end) + 1] == [start, *([slot] * count), end],
          "audio_slot_span")
    return prompt, slots[:, :count].contiguous()


def key(x):
    value = x.detach().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(value.numpy())).hexdigest()


def inputs(spec):
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids

    folder = Path(spec["vocab_dir"])
    valid(folder.name == spec["revision"], "vocab_revision")
    for name, digest in spec["vocab_sha256"].items():
        valid(prior.digest(folder / name) == digest, "vocab_" + name)
    vocab = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in spec["stopping"]]
    valid(None not in stops and len(set(stops)) == 2 and vocab.pad_token_id == spec["pad"]
          and list(resolve_audio_token_ids(vocab)) == spec["audio_start_pad_end"], "vocabulary")
    for path in (LANGUAGE, SPEECH):
        valid(not path.is_symlink() and prior.digest(path) == spec["validation_files"][str(path)], "input_pin")
    with np.load(LANGUAGE, allow_pickle=False) as language, np.load(SPEECH, allow_pickle=False) as speech:
        ids = torch.from_numpy(language["audio"])
        slots = torch.from_numpy(speech["small"])
    valid(ids.dtype == torch.int32 and ids.ndim == 2 and ids.size(1) <= spec["max_prompt"]
          and slots.ndim == 3 and len(slots) == len(ids) == 50, "validation_geometry")
    rows = [trim(ids[i:i + 1], slots[i:i + 1], spec["pad"], spec["audio_start_pad_end"]) for i in range(50)]
    shapes = [(p.size(1), s.size(1)) for p, s in rows]
    selected = select(shapes)
    return [rows[i] for i in selected], stops, selected, shapes


def bits(a, b, name):
    valid(a.shape == b.shape and a.dtype == b.dtype and a.device.type == b.device.type == "cpu",
          name + "_shape")
    left, right = (x.contiguous().reshape(-1).view(torch.uint8) for x in (a, b))
    if not torch.equal(left, right):
        raise ValueError(f"{name}_bits_{torch.count_nonzero(left != right).item()}_of_{a.nbytes}")
    return a.nbytes


def positions(value, start, size, axes):
    expected = torch.arange(start, start + size).view(1, size)
    if axes == 3:
        expected = expected.unsqueeze(0).expand(3, 1, size)
    return bits(value, expected, "position_ids")


def snapshot(cache, kinds):
    result = []
    for layer, kind in zip(cache.layers, kinds, strict=True):
        if kind == "linear_attention":
            valid(layer.conv_states.keys() == layer.recurrent_states.keys() == {0}, "cache_state_count")
            result.append(SimpleNamespace(
                cumulative_length_linear=layer.cumulative_length_linear.clone(),
                conv_states={0: layer.conv_states[0].clone()},
                recurrent_states={0: layer.recurrent_states[0].clone()},
                conv_kernel_size=layer.conv_kernel_size.copy(),
                is_conv_states_initialized=layer.is_conv_states_initialized.copy(),
                is_recurrent_states_initialized=layer.is_recurrent_states_initialized.copy(),
                has_previous_state=layer.has_previous_state.copy(),
                record_past=layer.record_past,
            ))
        else:
            result.append(SimpleNamespace(keys=layer.keys.clone(), values=layer.values.clone(),
                                          is_initialized=layer.is_initialized))
    return SimpleNamespace(layers=result)


class Observation:
    def __init__(self, model, prompt, slots, bridge, count):
        self.kinds = model.config.layer_types
        self.targets = breakpoints(count)
        self.length = prompt.size(1)
        self.bridge = bridge
        self.slots = slots
        self.projected = None
        self.mask = prompt == bridge.cfg.pad
        self.soft = bridge(slots)
        self.expected = model.get_input_embeddings()(prompt).clone()
        self.expected[self.mask] = self.soft[0].to(self.expected)
        self.logits = {}
        self.caches = {}
        self.positions = []
        self.inputs = []
        self.previous = None
        self.step = -1

    def projection(self, module, args, output):
        valid(self.projected is None, "duplicate_projection")
        bits(args[0], self.slots, "native_slots")
        bits(output, self.soft, "projected_audio")
        self.projected = output.clone()

    def enter(self, module, args, kwargs):
        self.step += 1
        embedding = kwargs["inputs_embeds"]
        valid(kwargs.get("cache") is self.previous and kwargs.get("use_cache") is True, "cache_identity")
        if self.step == 0:
            bits(embedding, self.expected, "speech_prefix")
            bits(embedding[self.mask], self.soft[0].to(embedding), "injected_audio")
        else:
            valid(embedding.shape == (1, 1, 1024), "cached_embedding")
        self.inputs.append(embedding.clone())

    def position(self, value, axes):
        start, length = (self.length + self.step - 1, 1) if self.step else (0, self.length)
        positions(value, start, length, axes)
        self.positions.append((self.step, axes, value.clone()))

    def rotary(self, module, args):
        self.position(args[1], 3)

    def text(self, module, args, kwargs):
        self.position(kwargs["position_ids"], 1)

    def leave(self, module, args, output):
        valid(output.cache is not None and (self.previous is None or output.cache is self.previous),
              "cache_replacement")
        self.previous = output.cache
        if self.step in self.targets:
            self.caches[self.step] = snapshot(output.cache, self.kinds)

    def head(self, module, args, logits):
        if self.step in self.targets:
            self.logits[self.step] = logits.clone()

    def register(self, stack, model):
        body = model.model
        stack.callback(self.bridge.register_forward_hook(self.projection).remove)
        stack.callback(body.register_forward_pre_hook(self.enter, with_kwargs=True).remove)
        stack.callback(body.rotary_emb.register_forward_pre_hook(self.rotary).remove)
        stack.callback(body.layers[0].register_forward_pre_hook(self.text, with_kwargs=True).remove)
        stack.callback(body.register_forward_hook(self.leave).remove)
        stack.callback(model.get_output_embeddings().register_forward_hook(self.head).remove)

    def finish(self, count):
        valid(self.projected is not None and self.step + 1 == len(self.inputs) == count
              and self.caches.keys() == self.logits.keys() == self.targets
              and [(i, k) for i, k, _ in self.positions] == [(i, k) for i in range(count) for k in (3, 1)],
              "observation_coverage")
        self.previous = None


def compare(stock, dot):
    prefix = bits(stock.projected, dot.projected, "projected_prefix")
    embeddings = sum(bits(a, b, "inputs_embeds") for a, b in zip(stock.inputs, dot.inputs, strict=True))
    position = sum(bits(a[2], b[2], "position_ids") for a, b in zip(stock.positions, dot.positions, strict=True))
    total = 0
    for step in sorted(stock.targets):
        try:
            total += paired.check_step(
                (stock.logits[step], stock.caches[step]), (dot.logits[step], dot.caches[step]),
                stock.length + step, stock.kinds,
            )
        except ValueError as exc:
            raise ValueError(f"step_{step}_{exc}") from None
    return dict(prefix_bytes=prefix, embedding_bytes=embeddings, position_bytes=position,
                logit_cache_bytes=total, checkpoints=sorted(stock.targets), prefix_sha256=key(stock.soft))


def call(model, row, bridge, spec, stops, arm, limit, timed=False):
    prompt, slots = row
    marks = []
    seen = 0

    def boundary(module, args):
        nonlocal seen
        if seen:
            marks.append(paired.now())
        seen += 1

    with ExitStack() as stack:
        if timed:
            stack.callback(model.get_input_embeddings().register_forward_pre_hook(boundary).remove)
            marks.append(paired.now())
        with cached_cpu(model) if arm == "dot" else nullcontext(model) as api:
            output, sizes = greedy_tokens(api, prompt, spec["pad"], stops, limit, bridge, slots, False)
        if timed:
            marks.append(paired.now())
    count = sizes.item()
    ids = output[0, :count].tolist()
    check_ids(ids, stops, limit)
    updates = api.updates if arm == "dot" else 0
    valid(updates == (18 * (count - 1) if arm == "dot" else 0), f"{arm}_update_coverage_{updates}_{count}")
    sample = {"updates": updates}
    if timed:
        capped = int(ids[-1] not in stops)
        valid(seen == count + capped, "embedding_count")
        if capped:
            del marks[-2]
        sample.update(split_times(marks, count))
    return ids, sample


def audit(model, row, bridge, spec, stops, arms):
    limit = spec["limit"]
    ids, _ = call(model, row, bridge, spec, stops, "stock", limit)
    observed = {}
    updates = {}
    for arm in arms:
        trace = Observation(model, *row, bridge, len(ids))
        with ExitStack() as stack:
            trace.register(stack, model)
            replay, counts = call(model, row, bridge, spec, stops, arm, limit)
        valid(ids == replay, arm + "_greedy_mismatch")
        trace.finish(len(ids))
        observed[arm] = trace
        updates[arm] = counts["updates"]
    record = compare(observed["stock"], observed["dot"])
    return ids, record | dict(steps=len(ids), limited=ids[-1] not in stops, ids_sha256=prior.stamp(ids),
                              audited_updates=updates["dot"], positions_per_axis=len(ids))


def run(spec, emit):
    from transformers import modeling_utils

    original = modeling_utils.safe_open
    prior_mode = torch.overrides._get_current_function_mode()
    wall, cpu = perf_counter(), process_time()
    rows, stops, selected, shapes = inputs(spec)
    fingerprints = [(key(p), key(s)) for p, s in rows]
    emit("inputs", dict(selected=selected, shapes=shapes, sha256=fingerprints, stops=stops,
                        wall_s=perf_counter() - wall, cpu_s=process_time() - cpu))
    model, adapter, loaded = prior.load(spec)
    wall, cpu = perf_counter(), process_time()
    valid(prior.digest(spec["lora"]) == spec["lora_sha256"], "bridge_pin")
    bridge = TimedBridge.restore(torch.load(spec["lora"], map_location="cpu", weights_only=True)["bridge"])
    bridge.eval().requires_grad_(False)
    valid(bridge.cfg.width == 772 and bridge.cfg.pad == spec["audio_start_pad_end"][1], "timed_bridge")
    loaded.update(bridge_s=perf_counter() - wall, bridge_cpu_s=process_time() - cpu)

    def identity():
        return prior.coverage(model, adapter) | {"bridge": {k: key(v) for k, v in bridge.state_dict().items()}}

    def hooks():
        return [(tuple(layer._forward_hooks), tuple(layer._forward_pre_hooks))
                for root in (model, bridge) for layer in root.modules()]

    original_hooks = hooks()
    initial = identity()
    valid(modeling_utils.safe_open is original and not loaded["unexpected"], "model_coverage")
    emit("loaded", loaded | {"parameters": initial})
    expected = []
    with torch.inference_mode(), adapter.connected(model):
        warm = [call(model, rows[0], bridge, spec, stops, a, 4)[0] for a in ARMS]
        valid(warm[0] == warm[1], "warmup_mismatch")
        emit("warm", {"tokens": len(warm[0])})
        for i, arms in order(0):
            emit("activity", ["audit", i])
            ids, record = audit(model, rows[i], bridge, spec, stops, arms)
            expected.append(ids)
            emit("audit", record | dict(index=i))
        valid(expected[0][:4] == warm[0], "warm_replay")
        for mirror in (0, 1):
            for i, arms in order(mirror):
                for arm in arms:
                    emit("activity", ["measure", mirror, i, arm])
                    ids, sample = call(model, rows[i], bridge, spec, stops, arm, spec["limit"], timed=True)
                    valid(ids == expected[i], f"timed_ids_{mirror}_{i}_{arm}")
                    emit("row", sample | dict(mirror=mirror, index=i, arm=arm,
                                              ids_sha256=prior.stamp(ids), native_threads=paired.conv.threads()))
    valid(identity() == initial and fingerprints == [(key(p), key(s)) for p, s in rows], "changed_tensors")
    valid(modeling_utils.safe_open is original and not hasattr(model, "_reply_adapters_connected")
          and paired.conv.qwen.causal_conv1d_update is paired.conv.STOCK and original_hooks == hooks()
          and torch.overrides._get_current_function_mode() is prior_mode, "restoration")
    emit("restored", dict(parameters=True, inputs=True, stock=True, pread_removed=True, hooks=True, mode=True))
