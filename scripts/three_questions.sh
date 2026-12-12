#!/usr/bin/env bash
# 在 Linux 上复跑三组课程实验，每个进程使用一个 CPU 计算线程。
# Reproduce the three course experiments on one Linux CPU thread per process.
set -euo pipefail
cd "$(dirname "$0")/.."
py="$PWD/.venv/bin/python"
test -x "$py" || { echo "Run uv sync --locked first" >&2; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
out=$(mktemp -d results/three-XXXXXXXX)
echo "Output: $out"
"$py" -m experiments.study --device cpu --out "$out/study"
"$py" -m experiments.architecture_study --out "$out/architecture"
"$py" -m experiments.denoise_study --out "$out/paths"
"$py" -m experiments.denoise_timing --out "$out/paths"
"$py" -m experiments.three_report --out "$out"
echo "Complete: $out"
