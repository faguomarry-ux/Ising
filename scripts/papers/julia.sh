#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1
exec "${JULIA_BIN:-julia}" --startup-file=no -t1 "$@"
