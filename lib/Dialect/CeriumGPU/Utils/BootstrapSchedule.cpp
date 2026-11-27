#include "lib/Dialect/CeriumGPU/Utils/BootstrapSchedule.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "llvm/include/llvm/ADT/ArrayRef.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/StringMap.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

std::vector<BsgsStageSpec> buildC2sStages() {
  return {
      {"b33_18_au",
       /*inLimbs=*/51,
       /*outLimbs=*/49,
       /*rescaleLevels=*/2,
       /*period=*/0,
       {0, 2048, 4096, 6144},
       {-16384, -8192, 0, 8192}},
      {"b33_18_bu",
       /*inLimbs=*/49,
       /*outLimbs=*/47,
       /*rescaleLevels=*/2,
       /*period=*/2048,
       {0, 128, 256, 384, 512, 640, 768, 896},
       {-1920, -896, 128, 1152}},
      {"b33_18_cu",
       /*inLimbs=*/47,
       /*outLimbs=*/45,
       /*rescaleLevels=*/2,
       /*period=*/128,
       {0, 8, 16, 24, 32, 40, 48, 56},
       {-120, -56, 8, 72}},
      {"b33_18_du",
       /*inLimbs=*/45,
       /*outLimbs=*/43,
       /*rescaleLevels=*/2,
       /*period=*/8,
       {0, 1, 2, 3, 4},
       {-7, -2, 3}},
  };
}

std::vector<BsgsStageSpec> buildResnet20C2sStages() {
  return {
      {"b33_19_au",
       /*inLimbs=*/52,
       /*outLimbs=*/50,
       /*rescaleLevels=*/2,
       /*period=*/0,
       {0, 1024, 2048, 3072, 4096, 5120, 6144, 7168},
       {-16384, -8192, 0, 8192}},
      {"b33_19_bu",
       /*inLimbs=*/50,
       /*outLimbs=*/48,
       /*rescaleLevels=*/2,
       /*period=*/1024,
       {0, 32, 64, 96, 128, 160, 192, 224},
       {-1024, -768, -512, -256, 0, 256, 512, 768}},
      {"b33_19_cu",
       /*inLimbs=*/48,
       /*outLimbs=*/46,
       /*rescaleLevels=*/2,
       /*period=*/32,
       {0, 1, 2, 3, 4, 5, 6, 7},
       {-32, -24, -16, -8, 0, 8, 16, 24}},
  };
}

std::vector<BsgsStageSpec> buildS2cStages() {
  return {
      {"b33_18_ap",
       /*inLimbs=*/22,
       /*outLimbs=*/21,
       /*rescaleLevels=*/1,
       /*period=*/32,
       {0, 1, 2, 3, 4, 5, 6, 7},
       {-32, -24, -16, -8, 0, 8, 16, 24}},
      {"b33_18_bp",
       /*inLimbs=*/21,
       /*outLimbs=*/20,
       /*rescaleLevels=*/1,
       /*period=*/1024,
       {0, 32, 64, 96, 128, 160, 192, 224},
       {-1024, -768, -512, -256, 0, 256, 512, 768}},
      {"b33_18_cp",
       /*inLimbs=*/20,
       /*outLimbs=*/19,
       /*rescaleLevels=*/1,
       /*period=*/0,
       {0, 1024, 2048, 3072},
       {-16384, -12288, -8192, -4096, 0, 4096, 8192, 12288}},
  };
}

std::vector<BsgsStageSpec> buildResnet20S2cStages() {
  return {
      {"b33_19_ap",
       /*inLimbs=*/25,
       /*outLimbs=*/24,
       /*rescaleLevels=*/1,
       /*period=*/32,
       {0, 1, 2, 3, 4, 5, 6, 7},
       {-32, -24, -16, -8, 0, 8, 16, 24}},
      {"b33_19_bp",
       /*inLimbs=*/24,
       /*outLimbs=*/23,
       /*rescaleLevels=*/1,
       /*period=*/1024,
       {0, 32, 64, 96, 128, 160, 192, 224},
       {-1024, -768, -512, -256, 0, 256, 512, 768}},
      {"b33_19_cp",
       /*inLimbs=*/23,
       /*outLimbs=*/22,
       /*rescaleLevels=*/1,
       /*period=*/0,
       {0, 1024, 2048, 3072},
       {-16384, -12288, -8192, -4096, 0, 4096, 8192, 12288}},
  };
}

struct ManifestStorage {
  std::vector<std::string> ownedNames;
  std::vector<BootstrapPlainEntry> entries;
  llvm::StringMap<int32_t> nameToId;
  size_t b33_18Count = 0;
  size_t b33_19Offset = 0;
  size_t b33_19Count = 0;
};

template <typename AddFn>
void appendBsgsManifest(AddFn& add, const std::vector<BsgsStageSpec>& stages) {
  for (const BsgsStageSpec& stage : stages) {
    BootstrapPlainKind kind = stage.period > 0
                                  ? BootstrapPlainKind::PeriodicPlain
                                  : BootstrapPlainKind::FullPlain;
    for (int32_t giant : stage.giantSteps) {
      for (int32_t baby : stage.babySteps) {
        add(stage.getPlainName(baby, giant), kind, stage.inLimbs, stage.period);
      }
    }
  }
}

template <typename AddFn>
void appendEvalModManifest(AddFn& add, const std::string& prefix,
                           int32_t evalModStartLimbs) {
  const int32_t d = evalModStartLimbs - 42;
  add(prefix + "_f0", BootstrapPlainKind::FullPlain, 42 + d, 0);
  add(prefix + "_f1", BootstrapPlainKind::FullPlain, 42 + d, 0);
  add(prefix + "_f1_4K", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_c0_1", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_c1_1", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_m_one_2", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_c0_2", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_c1_2", BootstrapPlainKind::Scalar, 40 + d, 0);
  add(prefix + "_m_one_4", BootstrapPlainKind::Scalar, 38 + d, 0);
  add(prefix + "_c0_4", BootstrapPlainKind::Scalar, 38 + d, 0);
  add(prefix + "_c1_4", BootstrapPlainKind::Scalar, 38 + d, 0);
  add(prefix + "_rf6", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_m_one_8", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_c0_6", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_c1_6", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_c0_8", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_c1_8", BootstrapPlainKind::Scalar, 36 + d, 0);
  add(prefix + "_rf10", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_m_one_12", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_rf14", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_m_one_16", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c0_10", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c1_10", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c0_12", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c1_12", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c0_14", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c1_14", BootstrapPlainKind::Scalar, 34 + d, 0);
  add(prefix + "_c0_0", BootstrapPlainKind::Scalar, 32 + d, 0);
  add(prefix + "_c1_0", BootstrapPlainKind::Scalar, 32 + d, 0);
  add(prefix + "_m_one_r_0", BootstrapPlainKind::Scalar, 26 + d, 0);
  add(prefix + "_m_one_r_1", BootstrapPlainKind::Scalar, 24 + d, 0);
  add(prefix + "_m_one_r_2", BootstrapPlainKind::Scalar, 22 + d, 0);
  add(prefix + "_piqx0", BootstrapPlainKind::FullPlain, 22 + d, 0);
  add(prefix + "_piqx1", BootstrapPlainKind::FullPlain, 22 + d, 0);
}

const ManifestStorage& getManifestStorage() {
  static const ManifestStorage* storage = []() {
    auto* s = new ManifestStorage();
    auto add = [&](std::string name, BootstrapPlainKind kind, int32_t numLimbs,
                   int32_t period) {
      int32_t id = static_cast<int32_t>(s->entries.size());
      s->ownedNames.push_back(std::move(name));
      s->entries.push_back({id, nullptr, kind, numLimbs, period});
    };

    // Preset 1: cerium_32k_33levels (ids 0..289).
    add("b33_18_sf", BootstrapPlainKind::Scalar, 51, 0);
    appendBsgsManifest(add, buildC2sStages());
    appendEvalModManifest(add, "b33_18", /*evalModStartLimbs=*/42);
    appendBsgsManifest(add, buildS2cStages());
    s->b33_18Count = s->entries.size();

    // Preset 2: cerium_resnet20_bootstrap (ids 290..644).
    s->b33_19Offset = s->entries.size();
    add("b33_19_sf", BootstrapPlainKind::Scalar, 52, 0);
    appendBsgsManifest(add, buildResnet20C2sStages());
    appendEvalModManifest(add, "b33_19", /*evalModStartLimbs=*/45);
    appendBsgsManifest(add, buildResnet20S2cStages());
    s->b33_19Count = s->entries.size() - s->b33_19Offset;

    for (size_t i = 0; i < s->entries.size(); ++i) {
      s->entries[i].name = s->ownedNames[i].c_str();
      s->nameToId.try_emplace(s->ownedNames[i], s->entries[i].id);
    }
    return s;
  }();
  return *storage;
}

}  // namespace

std::optional<BootstrapScheduleSpec> getBootstrapSchedule(
    llvm::StringRef preset) {
  if (preset == kBootstrap32kPreset) {
    BootstrapScheduleSpec spec;
    spec.preset = kBootstrap32kPreset.str();
    spec.logN = 16;
    spec.degree = 65536;
    spec.inLimbs = 2;
    spec.evalLimbs = 51;
    spec.outLimbs = 18;
    spec.auxStart = 51;
    spec.totalPrimes = 64;
    spec.digitPolicy = "cerium_28b_1gpu";
    spec.plainPrefix = "b33_18";
    spec.finalConjugateAdd = false;
    spec.c2sStages = buildC2sStages();
    spec.s2cStages = buildS2cStages();
    return spec;
  }
  if (preset == kBootstrapResnet20Preset) {
    BootstrapScheduleSpec spec;
    spec.preset = kBootstrapResnet20Preset.str();
    spec.logN = 16;
    spec.degree = 65536;
    spec.inLimbs = 2;
    spec.evalLimbs = 52;
    spec.outLimbs = 21;
    spec.auxStart = 52;
    spec.totalPrimes = 64;
    spec.digitPolicy = "cerium_28b_1gpu";
    spec.plainPrefix = "b33_19";
    spec.finalConjugateAdd = true;
    spec.c2sStages = buildResnet20C2sStages();
    spec.s2cStages = buildResnet20S2cStages();
    return spec;
  }
  return std::nullopt;
}

llvm::ArrayRef<BootstrapPlainEntry> getBootstrap32kPlainManifest() {
  const ManifestStorage& s = getManifestStorage();
  return llvm::ArrayRef<BootstrapPlainEntry>(s.entries).slice(0, s.b33_18Count);
}

llvm::ArrayRef<BootstrapPlainEntry> getBootstrapResnet20PlainManifest() {
  const ManifestStorage& s = getManifestStorage();
  return llvm::ArrayRef<BootstrapPlainEntry>(s.entries).slice(s.b33_19Offset,
                                                              s.b33_19Count);
}

std::optional<BootstrapPlainEntry> findBootstrap32kPlainByName(
    llvm::StringRef name) {
  const ManifestStorage& storage = getManifestStorage();
  auto it = storage.nameToId.find(name);
  if (it == storage.nameToId.end()) {
    return std::nullopt;
  }
  return storage.entries[it->second];
}

std::optional<BootstrapPlainEntry> findBootstrap32kPlainById(int32_t id) {
  const ManifestStorage& storage = getManifestStorage();
  if (id < 0 || static_cast<size_t>(id) >= storage.entries.size()) {
    return std::nullopt;
  }
  return storage.entries[id];
}

}  // namespace mlir::heir::cerium_gpu
