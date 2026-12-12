#!/bin/bash
# 准备独立的运行目录，调用 resume.sh 后才开始训练。
# Prepare a private run directory. No training starts until resume.sh.
set -eu
src=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$src/../.."
test -x .venv/bin/python || { echo 'Run uv sync --locked first'; exit 1; }
mkdir -p results
run=$(mktemp -d results/papers-XXXXXXXX)
echo "$run"
cp -R "$src"/{*.py,*.sh,*.jl,TNMCMC} "$run/"
cd "$run"
mkdir wu
../../.venv/bin/python plan.py
bash julia.sh -e 'include("engine.jl"); check()'
bash julia.sh verify.jl
echo "Ready: bash $run/resume.sh"
