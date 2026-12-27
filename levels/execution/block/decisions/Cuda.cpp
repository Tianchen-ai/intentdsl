#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include <dlfcn.h>
namespace intentdsl::block {
namespace {
std::string probeCudaCalibration() {
  static const std::string detected = []() -> std::string {
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib)
      return "";
    using InitFn = int (*)(unsigned);
    using GetDevFn = int (*)(int *, int);
    using GetAttrFn = int (*)(int *, int, int);
    auto cuInit = reinterpret_cast<InitFn>(dlsym(lib, "cuInit"));
    auto cuDeviceGet = reinterpret_cast<GetDevFn>(dlsym(lib, "cuDeviceGet"));
    auto cuDeviceGetAttribute =
        reinterpret_cast<GetAttrFn>(dlsym(lib, "cuDeviceGetAttribute"));
    int dev = 0, major = 0, minor = 0;
    bool available = cuInit && cuDeviceGet && cuDeviceGetAttribute &&
                     cuInit(0) == 0 && cuDeviceGet(&dev, 0) == 0 &&
                     cuDeviceGetAttribute(&major, 75, dev) == 0 &&
                     cuDeviceGetAttribute(&minor, 76, dev) == 0;
    dlclose(lib);
    if (available) {
      int sm = major * 10 + minor;
      if (sm == 90)
        return "sm90";
      if (sm == 120)
        return "sm120";
    }
    return "";
  }();
  return detected;
}
} // namespace
llvm::Error bindCudaProfile(intentdsl::compiler::TargetProfile &profile,
                            const llvm::json::Object &options) {
  if (auto err = shared::bindProductSharing(profile, options)) return err;
  profile.features.insert("native-binary64-math");
  profile.features.insert("register-segments");
  if (options.get("bounded_e4m3") && !options.getBoolean("bounded_e4m3"))
    return llvm::createStringError("bounded_e4m3 must be a boolean");
  if (options.get("exact_constant_division") && !options.getBoolean("exact_constant_division"))
    return llvm::createStringError("exact_constant_division must be a boolean");
  if (options.get("wide_group_workers") && !options.getBoolean("wide_group_workers"))
    return llvm::createStringError("wide_group_workers must be a boolean");
  if (options.get("wide_quotient_encoding") && !options.getBoolean("wide_quotient_encoding"))
    return llvm::createStringError("wide_quotient_encoding must be a boolean");
  if (options.get("wide_broadcast_division") && !options.getBoolean("wide_broadcast_division"))
    return llvm::createStringError("wide_broadcast_division must be a boolean");
  if (options.get("indexed_full_tiles") && !options.getBoolean("indexed_full_tiles"))
    return llvm::createStringError("indexed_full_tiles must be a boolean");
  if (auto sm = options.getInteger("sm"); sm && (*sm == 90 || *sm == 120)) {
    if (options.getBoolean("indexed_full_tiles").value_or(*sm == 90))
      profile.features.insert("indexed-full-tiles");
    if (*sm == 90 && options.getBoolean("wide_broadcast_division").value_or(true))
      profile.features.insert("wide-broadcast-division");
    profile.features.insert("e4m3-f32-conversion");
    // A single binary64 inverse is useful on high-throughput FP64 hardware.
    // The encoding pass still proves the consumer and rounding conditions.
    if (options.getBoolean("wide_quotient_encoding").value_or(*sm == 90))
      profile.features.insert("wide-quotient-encoding");
    if (options.getBoolean("bounded_e4m3").value_or(true))
      profile.features.insert("e4m3-bounded-sign");
    if (options.getBoolean("exact_constant_division").value_or(false))
      profile.features.insert("exact-constant-division");
    if (options.getBoolean("wide_group_workers").value_or(false) &&
        options.getInteger("max_threads").value_or(0) >= 512)
      profile.features.insert("wide-group-workers");
  }
  if (options.getInteger("sm"))
    return llvm::Error::success();
  if (auto err = bindMathOptions(profile, options))
    return err;
  auto explicitName = options.getString("calibration");
  profile.services.calibrationProfile =
      explicitName ? explicitName->str() : probeCudaCalibration();
  return llvm::Error::success();
}
std::shared_ptr<MatrixTarget>
cudaMatrixTarget(llvm::StringRef unit, const llvm::json::Object &options,
                 MatrixTarget::ScaledAccess access, bool nativeMX,
                 bool mixedMX) {
  auto m = std::make_shared<MatrixTarget>();
  auto native = (unit + "::native-dot").str();
  m->estimate = (unit + "::matrix-issues").str();
  m->scaledAccess = access;
  m->nativeScaledDot = nativeMX;
  m->mixedScaledDot = mixedMX;
  m->structured.scaledE5M2 = true;
  m->structured.sparsePanels = true;
  m->structured.pairedPanels = true;
  m->structured.segmentedSlices = true;
  m->structured.routedSlices = true;
  m->structured.q4kRecordPanels = true;
  m->supportsSplitGroupedRhs = true;
  m->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  m->libraryGemmImpl = (unit + "::cublas-gemm").str();
  m->implementations = {{"contract", {native}},
                        {"window_contract", {native}},
                        {"tile_reduce", {(unit + "::row-collective").str()}},
                        {"q4k_dot", {(unit + "::row-collective").str()}}};
  auto &scaled = m->implementations["scaled_contract"];
  if (nativeMX)
    scaled.push_back((unit + "::scaled-mma").str());
  scaled.push_back(native);
  scaled.push_back((unit + "::row-collective").str());
  return m;
}
void legalizeBlockMath(mlir::OpPassManager &pm, kir::MathTarget target,
                       const intentdsl::compiler::TargetProfile &profile) {
  kir::legalizeElementwise(pm, target,
                           profile.features.count("native-binary64-math"));
}
} // namespace intentdsl::block
