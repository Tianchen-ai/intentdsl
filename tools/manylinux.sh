#!/usr/bin/env bash
# Build a self-contained Linux wheel on Ubuntu 22.04 with the LLVM 20 SDK.
# Install build, wheel, auditwheel, twine and patchelf in the active environment.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(realpath -m "${1:-dist}")
mkdir -p "$dest"
work=$(mktemp -d)
trap 'python -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
export LLVM_DIR=${LLVM_DIR:-/usr/lib/llvm-20/lib/cmake/llvm}
export MLIR_DIR=${MLIR_DIR:-/usr/lib/llvm-20/lib/cmake/mlir}
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-6}
export CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$PWD=. -ffile-prefix-map=$work=."
export LD_LIBRARY_PATH="$(dirname "$(dirname "$LLVM_DIR")"):${LD_LIBRARY_PATH:-}"
python -m build --no-isolation --wheel --outdir "$work/raw"
auditwheel repair --plat manylinux_2_35_x86_64 --only-plat --wheel-dir "$work/portable" "$work/raw/"*.whl
wheel unpack --dest "$work/unpacked" "$work/portable/"*.whl
tree=("$work"/unpacked/intentdsl-*)
metadata=("${tree[0]}"/*.dist-info)
notice="${metadata[0]}/licenses/third-party"
mkdir -p "$notice"
# Copy notices for the actual files selected by auditwheel, before regenerating RECORD.
for library in "${tree[0]}"/intentdsl.libs/*; do
    name=$(basename "$library")
    case "$name" in
        libLLVM-*) pkg=libllvm20 ;;
        libMLIR-*) pkg=libmlir-20 ;;
        libbsd-*) pkg=libbsd0 ;;
        libedit-*) pkg=libedit2 ;;
        libffi-*) pkg=libffi8 ;;
        libicu*) pkg=libicu70 ;;
        liblzma-*) pkg=liblzma5 ;;
        libmd-*) pkg=libmd0 ;;
        libtinfo-*) pkg=libtinfo6 ;;
        libxml2-*) pkg=libxml2 ;;
        libzstd-*) pkg=libzstd1 ;;
        *) echo "Add the appropriate notice for $name before distribution." >&2; exit 1 ;;
    esac
    cp "/usr/share/doc/$pkg/copyright" "$notice/$pkg.txt"
done
cp /usr/share/common-licenses/{Apache-2.0,BSD,GPL-2,GPL-3,LGPL-2.1,LGPL-3} "$notice/"
wheel pack --dest-dir "$dest" "${tree[0]}"
auditwheel show "$dest"/intentdsl-*.whl
python -m twine check --strict "$dest"/intentdsl-*.whl
