#pragma once
#include "llvm/ADT/StringRef.h"
namespace intentdsl::compiler {
llvm::StringRef runtimeSource(llvm::StringRef name);
llvm::StringRef calibration(llvm::StringRef backend, llvm::StringRef profile);
}
