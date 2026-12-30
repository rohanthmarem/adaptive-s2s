#include "stage.hpp"
#include <array>
#include <cassert>
#include <numeric>

struct Stub {
  std::vector<float> sample_buffer, conv1_buffer, conv2_buffer;
  int64_t sample_len = 0;
  int64_t frame_count = 0;
  std::vector<float> accumulated_features;
  int accumulated_feature_count = 0;
  int memory_len = 100;
  void reset(int) { *this = Stub{}; }
};

struct Fixture {
  d51::Frontend<Stub> stage;
  std::vector<float> pcm;
  Stub state{};
  size_t before = 0;
  int mode;

  explicit Fixture(int arm = 2) : mode(arm) {
    assert(stage.arm(mode));
    assert(!stage.arm(mode));
    stage.start(this, &state, true, 0);
  }

  static int operation(Stub *features, const float *data, size_t size) {
    assert(size == d51::tick && data[0] == float(features->frame_count * size));
    assert(data[size - 1] == data[0] + size - 1);
    ++features->frame_count;
    features->sample_len += 2;
    features->sample_buffer = {data[1]};
    features->conv1_buffer = {data[2]};
    features->conv2_buffer = {data[3]};
    features->accumulated_features.push_back(*data);
    ++features->accumulated_feature_count;
    return 0;
  }

  void add(size_t size = d51::tick) {
    size_t start = pcm.size();
    pcm.resize(start + size);
    std::iota(pcm.begin() + start, pcm.end(), float(start));
    stage.add(this, &state, pcm.data() + start, size, 16000, operation);
  }

  void refresh(bool final) {
    stage.segment(this, &state, 0, 0);
    const auto samples = pcm.size() / d51::hop * d51::hop;
    auto count = (samples - before) / d51::tick;
    auto skip = stage.ready(this, pcm.data(), samples, before == 0, final, before, state);
    assert(skip == (mode == 2 ? count / 4 * 4 : 0));
    for (size_t i = skip; i < count; ++i) {
      const size_t offset = before + i * d51::tick;
      stage.advanced(offset, d51::tick);
      operation(&state, pcm.data() + offset, d51::tick);
    }
    before += count * d51::tick;
    const size_t chunks = before / d51::tick;
    assert(state.frame_count == int64_t(chunks) && state.sample_len == int64_t(chunks * 2));
    assert(state.accumulated_feature_count == int(chunks) && state.accumulated_features.size() == chunks);
    for (size_t i = 0; i < chunks; ++i) assert(state.accumulated_features[i] == float(i * d51::tick));
    assert(state.sample_buffer[0] == before - d51::tick + 1);
    assert(state.conv1_buffer[0] == before - d51::tick + 2);
    assert(state.conv2_buffer[0] == before - d51::tick + 3);
    state.memory_len += 1;
    auto memory = state.memory_len;
    stage.commit(before, state);
    assert(state.memory_len == memory);
  }

  void close(bool accepted) {
    stage.release(this, &state);
    std::array<uint64_t, 512> audit{};
    auto n = stage.report(audit.data(), audit.size());
    assert(n && n % 5 == 0 && audit[n - 5] == 6 && audit[n - 1] == uint64_t(accepted));
    assert(!stage.report(audit.data(), audit.size()));
  }
};

template <class Mutation> void reject(Mutation mutation) {
  Fixture f;
  for (int i = 0; i < 8; ++i) f.add();
  try {
    mutation(f);
    assert(false);
  } catch (const std::runtime_error &) {
    f.close(false);
  }
}

int main() {
  for (int mode : {1, 2}) {
    for (size_t length : {13 * 1280, 26 * 1280, 126560, 110560, 139200, 128480, 160000}) {
      Fixture f(mode);
      size_t last = 0;
      for (size_t n = 0; n < length; n += d51::tick) {
        f.add(std::min(d51::tick, length - n));
        if (f.pcm.size() - last >= 16000) {
          f.refresh(false);
          last = f.pcm.size();
        }
      }
      f.stage.stop(&f, &f.state);
      if (last != length) f.refresh(true);
      f.close(true);
    }
  }
  reject([](auto &f) { f.stage.segment(&f, &f.state, 0, 0.032f); });
  reject([](auto &f) { f.refresh(false); f.stage.segment(&f, &f.state, 1, 0); });
  reject([](auto &f) { f.pcm[0] += 1; f.refresh(false); });
  reject([](auto &f) { f.stage.ready(&f, f.pcm.data() + 512, f.pcm.size() - 512, true, false, 0, f.state); });
  reject([](auto &f) { f.stage.ready(&f, f.pcm.data(), f.pcm.size(), false, false, 0, f.state); });
  reject([](auto &f) { f.stage.start(&f, &f.state, true, 0); });
  reject([](auto &f) { f.stage.stop(&f, &f.state); f.add(); });
  reject([](auto &f) { f.stage.stop(&f, &f); });
  reject([](auto &f) { f.stage.advanced(0, d51::tick); });
  Fixture cancelled;
  for (int i = 0; i < 5; ++i) cancelled.add();
  cancelled.close(false);
  assert(cancelled.stage.arm(2));
  cancelled.stage.start(&cancelled, &cancelled.state, true, 0);
  cancelled.pcm.clear();
  for (int i = 0; i < 8; ++i) cancelled.add();
  cancelled.stage.stop(&cancelled, &cancelled.state);
  cancelled.refresh(true);
  cancelled.close(true);
}
