#pragma once
#include <cstdint>

namespace intentdsl::rvv_pipeline {
struct RecordFields {
  bool grouped;
  int64_t vectorRegisters = 32;
  int64_t maxLmulEighths = 8;
  bool zvfbfmin = false;
  int64_t privateStackBytes = 65536;
};
} // namespace intentdsl::rvv_pipeline
