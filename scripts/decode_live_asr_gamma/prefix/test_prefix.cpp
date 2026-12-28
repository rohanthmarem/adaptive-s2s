#define ADAPTIVE_PREFIX_EXPORTS
#include "native.hpp"
#include <cassert>
#include <numeric>

bool same_session(prefix_probe::Row *);

struct Fake : prefix_probe::Prefix {
  std::vector<float> memory;
  std::vector<float> k_cross;
  std::vector<float> v_cross;
  int memory_len;
  int cross_len;
  bool cross_kv_valid;
};

int main() {
  using namespace prefix_probe;
  for (size_t planes : {1, 3, 14}) {
    for (size_t rows : {1, 2, 8, 33}) {
      for (size_t keep = 0; keep <= rows + 1; ++keep) {
        Prefix state{{}, {}, int(rows)};
        state.k_self.resize(planes * rows * 5);
        state.v_self.resize(planes * rows * 5);
        std::iota(state.k_self.begin(), state.k_self.end(), 1.0f);
        std::iota(state.v_self.begin(), state.v_self.end(), -40000.0f);
        auto original = state;
        bool valid = keep > 0 && keep <= rows;
        assert(crop(state, {planes, rows, keep, 5}) == valid);
        auto count = valid ? keep : rows;
        assert(state.cache_seq_len == int(count));
        assert(state.k_self.size() == planes * count * 5);
        for (size_t i = 0; i < planes; ++i) {
          for (size_t j = 0; j < count * 5; ++j) {
            assert(state.k_self[i * count * 5 + j] == original.k_self[i * rows * 5 + j]);
            assert(state.v_self[i * count * 5 + j] == original.v_self[i * rows * 5 + j]);
          }
        }
      }
    }
  }
  Prefix bad{{1, 2}, {3}, 2};
  assert(!crop(bad, {1, 2, 1, 1}) && bad.k_self.size() == 2);
  assert(!crop(bad, {0, 2, 1, 1}));
  Fake state{{{1, 2}, {3, 4}, 2}, {5}, {1}, {2}, 1, 1, true};
  assert(adaptive_prefix_start() == 0);
  auto &row = begin(true, false, 0);
  assert(same_session(&row));
  assert(adaptive_prefix_start() == -1);
  encoded(row, state);
  assert(row.stale && !row.invalidated);
  row.stale = 0;
  auto stamp = identity(state, local().epoch);
  assert(eligible(row, state, stamp, {1, 2, 1, 1}, true));
  assert(!stamp.valid(state, local().epoch + 1));
  auto copy = state;
  assert(!stamp.valid(copy, local().epoch));
  state.k_cross.swap(copy.k_cross);
  assert(!stamp.valid(state, local().epoch));
  state.k_cross.swap(copy.k_cross);
  state.memory_len = 2;
  assert(!stamp.valid(state, local().epoch));
  state.memory_len = 1;
  state.cross_kv_valid = false;
  assert(!eligible(row, state, stamp, {1, 2, 1, 1}, true) && row.stale);
  compare_replay(row, copy, state, copy.k_self.data(), state.k_self.data(), 2, true);
  assert(row.key_exact && row.value_exact && row.logits_exact && row.prediction_exact);
  state.k_self[0] += 1;
  compare_replay(row, copy, state, copy.k_self.data(), state.k_self.data(), 2, false);
  assert(!row.key_exact && row.value_exact && !row.logits_exact && !row.prediction_exact && row.key_error == 1);
  std::vector<int> draft(128, 7), predicted(129, 7);
  predicted[0] = predicted[63] = predicted[68] = 5;
  assert(row.mismatch.measure(draft.data(), predicted, 128));
  assert(row.mismatch.count == 3 && row.mismatch.first == 0);
  assert(row.mismatch.bits[0] == (Count(1) << 63) + 1 && row.mismatch.bits[1] == 16);
  Mismatches all;
  std::vector<int> longest(1024, 1), rejected(1025, 2);
  assert(all.measure(longest.data(), rejected, 1024));
  assert(all.count == 1024 && all.bits[15] == ~Count(0));
  assert(!all.measure(longest.data(), rejected, 1025));
  assert(!all.measure(longest.data(), rejected, 128));
  record_tokens(row, predicted);
  Row result{};
  assert(adaptive_prefix_size() == 8632);
  assert(adaptive_prefix_finish(&result, sizeof(result) - 1) == -1);
  assert(adaptive_prefix_finish(&result, sizeof(result)) == 1);
  assert(result.token_count == 129 && result.token_ids[68] == 5);
  assert(adaptive_prefix_finish(&result, sizeof(result)) == -1);
  return 0;
}
