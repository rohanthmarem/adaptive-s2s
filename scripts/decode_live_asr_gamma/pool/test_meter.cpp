#include "meter.hpp"

#include <cassert>
#include <thread>

int main() {
  pool_meter::Totals rows{};
  int problem = 0;
  auto failure = [&] { return &problem; };
  auto success = [] { return static_cast<int *>(nullptr); };
  assert(adaptive_pool_finish(&rows, sizeof rows) == -1);
  assert(pool_meter::measure(2, failure) == &problem);
  assert(pool_meter::totals[2].calls == 0);
  assert(adaptive_pool_start() == 0);
  assert(adaptive_pool_start() == -1);
  assert(pool_meter::measure(3, success) == nullptr);
  assert(pool_meter::measure(2, failure) == &problem);
  std::thread other([&] {
    pool_meter::Totals separate{};
    assert(adaptive_pool_start() == 0);
    pool_meter::measure(1, success);
    assert(adaptive_pool_finish(&separate, sizeof separate) == 0);
    assert(separate[1].calls == 1 && !separate[3].calls && !separate[2].calls);
  });
  other.join();
  assert(adaptive_pool_finish(nullptr, sizeof rows) == -1);
  assert(adaptive_pool_finish(&rows, sizeof rows - 1) == -1);
  assert(adaptive_pool_finish(&rows, sizeof rows) == 0);
  assert(!rows[1].calls && rows[2].calls == 1 && rows[2].failures == 1);
  assert(rows[3].calls == 1 && rows[3].failures == 0);
  assert(adaptive_pool_start() == 0);
  assert(adaptive_pool_finish(&rows, sizeof rows) == 0);
  for (const auto &row : rows) assert(!row.calls && !row.failures);
}
