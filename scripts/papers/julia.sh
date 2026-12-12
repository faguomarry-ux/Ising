#!/bin/bash
# 以单线程运行 Julia 和 OpenBLAS。 / Run Julia and OpenBLAS with one thread each.
set -eu
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1
exec "${JULIA_BIN:-julia}" --startup-file=no -t1 "$@"
