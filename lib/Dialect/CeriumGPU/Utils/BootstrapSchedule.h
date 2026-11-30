#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_BOOTSTRAPSCHEDULE_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_BOOTSTRAPSCHEDULE_H_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "llvm/include/llvm/ADT/ArrayRef.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Exact 64 28-bit RNS primes used by Cerium's `bootstrap_32K` benchmark.
inline constexpr std::array<uint32_t, 64> kBootstrap32kPrimes = {
    204865537u, 205651969u, 206307329u, 207880193u, 209059841u, 210370561u,
    211025921u, 211812353u, 214171649u, 215482369u, 215744513u, 216137729u,
    216924161u, 217317377u, 218628097u, 219676673u, 220594177u, 221249537u,
    222035969u, 222167041u, 222953473u, 223215617u, 224002049u, 224133121u,
    225574913u, 228065281u, 228458497u, 228720641u, 230424577u, 230686721u,
    230817793u, 231473153u, 232390657u, 232652801u, 234356737u, 235798529u,
    236584961u, 236716033u, 239337473u, 239861761u, 240648193u, 241827841u,
    244842497u, 244973569u, 245235713u, 245760001u, 246415361u, 249561089u,
    253100033u, 253493249u, 254279681u, 256376833u, 256770049u, 257949697u,
    258605057u, 260571137u, 260702209u, 261488641u, 261881857u, 263323649u,
    263454721u, 264634369u, 265420801u, 268042241u,
};

inline constexpr llvm::StringLiteral kBootstrap32kPreset =
    "cerium_32k_33levels";
inline constexpr llvm::StringLiteral kBootstrapResnet20Preset =
    "cerium_resnet20_bootstrap";

enum class BootstrapPlainKind {
  Scalar,
  FullPlain,
  PeriodicPlain,
};

struct BootstrapPlainEntry {
  int32_t id = -1;
  const char* name = nullptr;
  BootstrapPlainKind kind = BootstrapPlainKind::FullPlain;
  int32_t numLimbs = 0;
  /// `0` for scalars and full polynomials (`N = 65536`), or periodic segment
  /// slots `P` (device length `2 * P`) for periodic plaintexts.
  int32_t period = 0;
};

struct BsgsStageSpec {
  const char* stagePrefix = nullptr;
  int32_t inLimbs = 0;
  int32_t outLimbs = 0;
  int32_t rescaleLevels = 0;
  /// `0` for full N=65536 plaintexts, or periodic segment slots `P` (`2*P` on
  /// device).
  int32_t period = 0;
  std::vector<int32_t> babySteps;
  std::vector<int32_t> giantSteps;

  std::string getPlainName(int32_t babyStep, int32_t giantStep) const {
    return std::string(stagePrefix) + std::to_string(babyStep + giantStep);
  }
};

struct BootstrapScheduleSpec {
  std::string preset;
  uint32_t logN = 16;
  int64_t degree = 65536;
  int32_t inLimbs = 2;
  int32_t evalLimbs = 51;
  int32_t outLimbs = 18;
  int32_t auxStart = 51;
  int32_t totalPrimes = 64;
  std::string digitPolicy = "cerium_28b_1gpu";
  std::string plainPrefix = "b33_18";
  bool finalConjugateAdd = false;
  std::vector<BsgsStageSpec> c2sStages;
  std::vector<BsgsStageSpec> s2cStages;
};

/// Returns the schedule configuration for `preset` (e.g.,
/// `"cerium_32k_33levels"` or `"cerium_resnet20_bootstrap"`), or
/// `std::nullopt` if unknown.
std::optional<BootstrapScheduleSpec> getBootstrapSchedule(
    llvm::StringRef preset);

/// Returns the deterministic manifest of all 290 pre-encoded scalars (31),
/// full plaintexts (52), and periodic plaintexts (207) used by
/// `"cerium_32k_33levels"`.
llvm::ArrayRef<BootstrapPlainEntry> getBootstrap32kPlainManifest();

/// Returns the deterministic manifest of all 355 pre-encoded scalars (31),
/// full plaintexts (68), and periodic plaintexts (256) used by
/// `"cerium_resnet20_bootstrap"`.
llvm::ArrayRef<BootstrapPlainEntry> getBootstrapResnet20PlainManifest();

/// Finds a manifest entry across all registered bootstrap presets by its Cerium
/// input variable name (e.g. `"b33_18_sf"`, `"b33_19_au0"`).
std::optional<BootstrapPlainEntry> findBootstrap32kPlainByName(
    llvm::StringRef name);

/// Finds a manifest entry by its deterministic integer `plain_id`.
std::optional<BootstrapPlainEntry> findBootstrap32kPlainById(int32_t id);

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_BOOTSTRAPSCHEDULE_H_
