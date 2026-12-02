#include "lib/Target/Metadata/MetadataEmitter.h"

#include <cstdint>
#include <string>
#include <utility>

#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"          // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"  // from @llvm-project
#include "llvm/include/llvm/Support/JSON.h"            // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/Affine/IR/AffineOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Tools/mlir-translate/Translation.h"  // from @llvm-project

namespace mlir {
namespace heir {

namespace {

using ::mlir::ModuleOp;
using ::mlir::func::FuncOp;

///
/// The original inspiration for this came from an xlscc protocol buffer
/// of the form
///
/// {
///   top_func_proto: {
///     name: {
///       name    : "real_main"
///     }
///     return_type: {
///       as_int: {
///         width    : 8
///         is_signed: true
///       }
///     }
///     params: {
///       name: "arg1"
///       type: {
///         as_int: {
///           width    : 8
///           is_signed: true
///         }
///       }
///       is_reference: false
///       is_const    : false
///     }
///   }
/// }
///
/// The json structure here is mirroring the relevant parts of that structure,
/// with the exception that MLIR-absent constructions (like function argument
/// names and reference/const) are removed.
///
/// {
///   "functions": [
///     {
///       "name": "real_main",
///       "return_type": {
///         "integer": {
///           "width": 8,
///           "is_signed": true
///         }
///       },
///       "params": [
///         {
///           "type": {
///             "integer": {
///               "width": 8,
///               "is_signed": true
///             }
///           },
///         },
///         ...
///       ]
///     },
///     ...
///   ]
/// }
///

}  // namespace

void registerMetadataEmitter() {
  mlir::TranslateFromMLIRRegistration reg(
      "emit-metadata", "emit function signature metadata for the given MLIR",
      [](Operation* op, llvm::raw_ostream& output) {
        return emitMetadata(op, output);
      },
      [](mlir::DialectRegistry& registry) {
        registry
            .insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                    mlir::memref::MemRefDialect, mlir::affine::AffineDialect,
                    mlir::scf::SCFDialect, mlir::tensor::TensorDialect>();
      });
}

LogicalResult emitMetadata(Operation* op, llvm::raw_ostream& os) {
  MetadataEmitter emitter;
  FailureOr<llvm::json::Object> result = emitter.translate(*op);
  if (failed(result)) {
    return failure();
  }
  llvm::json::Value output = std::move(result.value());
  os << llvm::formatv("{0:2}", output);
  return success();
}

FailureOr<llvm::json::Object> MetadataEmitter::translate(Operation& op) {
  return llvm::TypeSwitch<Operation&, FailureOr<llvm::json::Object>>(op)
      .Case<ModuleOp, FuncOp>([&](auto op) { return emitOperation(op); })
      .Default([&](Operation&) {
        // Empty object is a sentinel for "skip"
        return llvm::json::Object{};
      });
}

FailureOr<llvm::json::Object> MetadataEmitter::emitOperation(
    ModuleOp moduleOp) {
  llvm::json::Array functions;
  for (Operation& op : moduleOp) {
    auto result = translate(op);
    if (failed(result)) {
      return failure();
    }

    // The op is unsupported
    if (result.value().empty()) {
      continue;
    }

    functions.push_back(std::move(result.value()));
  }

  llvm::json::Object metadata{{"functions", std::move(functions)}};
  return std::move(metadata);
}

FailureOr<llvm::json::Object> MetadataEmitter::typeAsJson(Type ty) {
  return llvm::TypeSwitch<Type, FailureOr<llvm::json::Object>>(ty)
      .Case<IntegerType, FloatType, MemRefType, RankedTensorType>(
          [&](auto t) { return typeAsJson(t); })
      .Default([&](Type) { return failure(); });
}

FailureOr<llvm::json::Object> MetadataEmitter::typeAsJson(IntegerType& ty) {
  llvm::json::Object output{
      {"integer", llvm::json::Object{{"width", ty.getWidth()},
                                     {"is_signed", ty.isSigned()}}},
  };
  return std::move(output);
}

FailureOr<llvm::json::Object> MetadataEmitter::typeAsJson(FloatType& ty) {
  llvm::json::Object output{
      {"float", llvm::json::Object{{"width", ty.getWidth()}}},
  };
  return std::move(output);
}

FailureOr<llvm::json::Object> MetadataEmitter::typeAsJson(MemRefType& ty) {
  auto elementType = typeAsJson(ty.getElementType());
  if (failed(elementType)) {
    return failure();
  }

  llvm::json::Object output{
      {"memref",
       llvm::json::Object{{"shape", llvm::json::Array{ty.getShape()}},
                          {"element_type", std::move(elementType.value())}}},
  };
  return std::move(output);
}

FailureOr<llvm::json::Object> MetadataEmitter::typeAsJson(
    RankedTensorType& ty) {
  auto elementType = typeAsJson(ty.getElementType());
  if (failed(elementType)) {
    return failure();
  }

  llvm::json::Object output{
      {"tensor",
       llvm::json::Object{{"shape", llvm::json::Array{ty.getShape()}},
                          {"element_type", std::move(elementType.value())}}},
  };
  return std::move(output);
}

llvm::json::Value MetadataEmitter::attrAsJson(Attribute attr) {
  return llvm::TypeSwitch<Attribute, llvm::json::Value>(attr)
      .Case<StringAttr, BoolAttr>(
          [](auto a) { return llvm::json::Value(a.getValue()); })
      .Case<IntegerAttr>([](IntegerAttr a) {
        return llvm::json::Value(a.getValue().getSExtValue());
      })
      .Case<DenseI64ArrayAttr>([](DenseI64ArrayAttr a) {
        llvm::json::Array arr;
        for (int64_t val : a.asArrayRef()) {
          arr.push_back(val);
        }
        return llvm::json::Value(std::move(arr));
      })
      .Case<TypeAttr>([&](TypeAttr a) -> llvm::json::Value {
        if (auto typeJson = typeAsJson(a.getValue()); succeeded(typeJson)) {
          return std::move(typeJson.value());
        }
        std::string str;
        llvm::raw_string_ostream os(str);
        a.getValue().print(os);
        return str;
      })
      .Case<ArrayAttr>([&](ArrayAttr a) {
        llvm::json::Array arr;
        for (Attribute elem : a) {
          arr.push_back(attrAsJson(elem));
        }
        return llvm::json::Value(std::move(arr));
      })
      .Case<DictionaryAttr>([&](DictionaryAttr a) {
        return llvm::json::Value(interfaceAttrAsJson(a));
      })
      .Default([](Attribute a) {
        std::string str;
        llvm::raw_string_ostream os(str);
        a.print(os);
        return llvm::json::Value(std::move(str));
      });
}

llvm::json::Object MetadataEmitter::interfaceAttrAsJson(DictionaryAttr attr) {
  llvm::json::Object obj;
  for (NamedAttribute namedAttr : attr) {
    obj[namedAttr.getName().getValue()] = attrAsJson(namedAttr.getValue());
  }
  return obj;
}

FailureOr<llvm::json::Object> MetadataEmitter::emitOperation(FuncOp funcOp) {
  llvm::json::Array arguments;
  for (auto arg : funcOp.getArguments()) {
    auto result = typeAsJson(arg.getType());

    if (failed(result)) {
      funcOp.emitOpError(
          llvm::formatv("Failed to handle argument type {0}", arg.getType()));
      return failure();
    }
    llvm::json::Object argJson{
        {"index", arg.getArgNumber()},
        {"type", std::move(result.value())},
    };
    if (funcOp.getArgAttr(arg.getArgNumber(),
                          secret::SecretDialect::kArgSecretAttrName)) {
      argJson["secret"] = true;
    }
    arguments.push_back(std::move(argJson));
  }

  auto resultTypes = funcOp.getFunctionType().getResults();
  llvm::json::Array resultsJson;
  for (auto outputType : resultTypes) {
    auto status = typeAsJson(outputType);
    if (failed(status)) {
      funcOp.emitOpError(
          llvm::formatv("Failed to handle output type {0}", outputType));
      return failure();
    }
    resultsJson.push_back(std::move(status.value()));
  }

  llvm::json::Object funcJson{
      {"name", funcOp.getName()},
      {"return_types", std::move(resultsJson)},
      {"params", std::move(arguments)},
  };
  if (auto interfaceAttr = getInterfaceAttr(funcOp)) {
    funcJson["interface"] = interfaceAttrAsJson(interfaceAttr);
  }
  return funcJson;
}

}  // namespace heir
}  // namespace mlir
