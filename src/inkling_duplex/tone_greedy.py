from dataclasses import replace

from .tone_mlx import LABELS, Layout, PreparedTone, ToneMLX, _snapshot


_THREADS = 256
_TILE = _THREADS * 4

_ORDER = """
#include <metal_simdgroup>
using namespace metal;

inline uint tone_key(float score) {
    uint bits = as_type<uint>(score);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0xffffffffu;
    if (magnitude == 0u) return 0x80000000u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline uint2 tone_best(uint2 a, uint2 b) {
    return (a.x > b.x || (a.x == b.x && a.y < b.y)) ? a : b;
}

inline uint2 tone_simd_best(uint2 item) {
    uint key = simd_max(item.x);
    uint id = simd_min(item.x == key ? item.y : 0xffffffffu);
    return uint2(key, id);
}
"""

_START = """
uint row = threadgroup_position_in_grid.y;
uint index = thread_index_in_threadgroup;
uint2 empty_pair = uint2(0u, 0xffffffffu);
uint2 best = empty_pair;
"""

_REDUCE = """
threadgroup uint2 winners[32];
uint lane = thread_index_in_simdgroup;
uint group = simdgroup_index_in_threadgroup;
uint2 winner = tone_simd_best(best);
if (lane == 0) winners[group] = winner;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group != 0) return;
uint2 block = empty_pair;
if (lane < simdgroups_per_threadgroup) block = winners[lane];
uint2 result = tone_simd_best(block);
if (lane != 0) return;
"""

_OUTSIDE = _START + """
uint tile = threadgroup_position_in_grid.x;
for (uint offset = index; offset < TILE; offset += THREADS) {
    uint id = tile * TILE + offset;
    if (id < VOCAB && !(mask[id >> 5] & (1u << (id & 31u)))) {
        float score = float(base[size_t(row) * VOCAB + id]);
        best = tone_best(best, uint2(tone_key(score), id));
    }
}
""" + _REDUCE + """
size_t output_index = (size_t(row) * TILES + tile) * 2;
partials[output_index] = result.x;
partials[output_index + 1] = result.y;
"""

_MERGE = _START + """
size_t start = size_t(SHARED ? 0u : row) * TILES;
for (uint tile = index; tile < TILES; tile += THREADS) {
    size_t i = (start + tile) * 2;
    best = tone_best(best, uint2(partials[i], partials[i + 1]));
}
for (uint j = index; j < SUPPORT; j += THREADS) {
    uint key = tone_key(corrected[size_t(row) * SUPPORT + j]);
    best = tone_best(best, uint2(key, uint(ids[j])));
}
""" + _REDUCE + """
tokens[row] = result.y;
"""


def _support_mask(ids, vocab):
    import numpy as np

    mask = np.zeros((vocab + 31) // 32, dtype=np.uint32)
    np.bitwise_or.at(mask, ids >> 5, np.uint32(1) << (ids & 31).astype(np.uint32))
    return mask


def _codes(codes):
    import numpy as np

    values = np.asarray(codes)
    if values.shape == (len(LABELS),) and values.dtype.kind == "f":
        return values[None, :]
    return values


def _selector(mx, layout, ids, mask):
    tiles = (layout.vocab + _TILE - 1) // _TILE
    options = dict(header=_ORDER, ensure_row_contiguous=True, compile_options={"math_mode": "safe"})
    outside = mx.fast.metal_kernel(
        name="tone_outside",
        input_names=["base", "mask"],
        output_names=["partials"],
        source=_OUTSIDE,
        **options,
    )
    merge = mx.fast.metal_kernel(
        name="tone_merge",
        input_names=["partials", "corrected", "ids"],
        output_names=["tokens"],
        source=_MERGE,
        **options,
    )
    common = [("THREADS", _THREADS), ("TILES", tiles)]

    @mx.compile
    def select(base, corrected):
        rows, cues = base.shape[0], corrected.shape[0]
        partials = outside(
            inputs=[base, mask],
            template=common + [("VOCAB", layout.vocab), ("TILE", _TILE)],
            grid=(tiles * _THREADS, rows, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, tiles, 2)],
            output_dtypes=[mx.uint32],
        )[0]
        return merge(
            inputs=[partials, corrected, ids],
            template=common + [("SUPPORT", layout.size), ("SHARED", rows == 1)],
            grid=(_THREADS, cues, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(cues,)],
            output_dtypes=[mx.uint32],
        )[0]

    return select


class ToneGreedy:
    def __init__(self, state, support, *, static=False, layout=Layout()):
        if type(static) is not bool or not isinstance(layout, Layout):
            raise ValueError("Expected a boolean static flag and a readout layout")
        params, ids = _snapshot(state, support, layout)
        import mlx.core as mx
        import numpy as np

        compact = replace(layout, vocab=layout.size, reserved_start=layout.size)
        self._head = ToneMLX(
            params, np.arange(layout.size, dtype=np.int64), static=static, layout=compact
        )
        self._mx = mx
        self._layout = layout
        self._ids = mx.array(ids)
        self._select = _selector(mx, layout, self._ids, mx.array(_support_mask(ids, layout.vocab)))

    def prepare(self, codes):
        return self._head.prepare(_codes(codes))

    def _corrected(self, hidden, base, tone, *, shared=False):
        mx = self._mx
        head = self._head
        count = head._rows(base, self._layout.vocab)
        if head._rows(hidden, self._layout.width) != count:
            raise ValueError("Hidden and classifier batches must match")
        if not isinstance(tone, PreparedTone) or tone._owner is not head._owner:
            raise ValueError("Prepare tone codes with this head before decoding")
        if shared and count != 1:
            raise ValueError("Shared selection expects exactly one context")
        subset = mx.take(base, self._ids, axis=1)
        if shared:
            cues = tone._gate.shape[0]
            hidden = mx.broadcast_to(hidden, (cues, self._layout.width))
            subset = mx.broadcast_to(subset, (cues, self._layout.size))
        return head(hidden, subset, tone)

    def argmax(self, hidden, base, tone=None, *, bypass=False):
        if type(bypass) is not bool:
            raise ValueError("Expected a boolean bypass flag")
        if bypass:
            return self._mx.argmax(base, axis=-1)
        return self._select(base, self._corrected(hidden, base, tone))

    def shared(self, hidden, base, tone):
        return self._select(base, self._corrected(hidden, base, tone, shared=True))
