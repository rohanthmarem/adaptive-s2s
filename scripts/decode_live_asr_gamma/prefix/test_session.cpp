#include "native.hpp"

bool same_session(prefix_probe::Row *expected) {
  auto &ctx = prefix_probe::local();
  return ctx.armed && ctx.rows.size() == 1 && &ctx.rows.back() == expected;
}
