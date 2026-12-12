#!/usr/bin/env bash
# 在 Linux x86_64 上按锁文件部署，并试跑两条实验路径。
# Deploy the locked project and exercise both experiment paths on Linux x86_64.
set -euo pipefail
usage() { printf '%s\n' 'Usage: bash scripts/deploy.sh [auto|cpu|cuda]' 'Installs the project locally, runs tests, and writes disposable smoke results under results/deploy-smoke/.'; }
case "${1:-auto}" in
    -h|--help) usage; exit 0 ;;
    auto|cpu|cuda) device="${1:-auto}" ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || { echo 'Requires Linux x86_64 for the supplied lockfile.' >&2; exit 1; }
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
export UV_PROJECT_ENVIRONMENT="$root/.venv"
if [[ -x "$root/.tools/uv/uv" ]]; then
    uv_bin="$root/.tools/uv/uv"
elif command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
else
    command -v curl >/dev/null || { echo 'Install curl or uv, then rerun.' >&2; exit 1; }
    installer="$(mktemp)"
    trap 'rm -f -- "$installer"' EXIT
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 https://astral.sh/uv/0.12.19/install.sh -o "$installer"
    UV_UNMANAGED_INSTALL="$root/.tools/uv" sh "$installer"
    uv_bin="$root/.tools/uv/uv"
fi
"$uv_bin" --version
"$uv_bin" sync --locked --python "$(cat .python-version)"
py="$root/.venv/bin/python"
if [[ "$device" == cpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi
available="$("$py" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
if [[ "$device" == cuda && "$available" != cuda ]]; then
    echo 'CUDA requested but unavailable. Check nvidia-smi, the driver and device visibility.' >&2
    exit 1
fi
if [[ "$device" == auto ]]; then device="$available"; fi
"$py" -c 'import platform, torch; print(platform.platform(), platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
"$py" -m unittest discover -v
mkdir -p results/deploy-smoke
out="$(mktemp -d results/deploy-smoke/run-XXXXXXXX)"
"$py" -m experiments.reproduce_van --device "$device" --model made3 --size 3 --beta 0.4 --batch 8 --max-step 2 --eval-samples 16 --out "$out/van"
"$py" -m experiments.reproduce_tn --device "$device" --size 3 --betas 0.4 --bond-dim 1 --pairs 2 --warmup 2 --sweeps 6 --out "$out/tn"
printf 'Deployment verified on %s. Smoke results: %s/%s\n' "$device" "$root" "$out"
