#!/bin/bash
# 依次训练各网络和温度点，优先从已有检查点恢复。
# Train each model and temperature in sequence, resuming available checkpoints.
set -eu
d=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$d/../.."
exec 9>"$d/wu.lock"
flock -n 9 || exit 2
trap 'echo $? > "$d/wu.status"' EXIT
mkdir -p "$d/wu"
for m in made3 made6 conv3 conv6; do
 for b in 0.4 0.5 0.1 0.2 0.3 0.6 0.7 0.8 0.9 1.0; do
  p="$d/wu/$m-$b"
  if [ -s "$p/result.json" ]; then continue; fi
  extra=()
  if [ -f "$p/checkpoint.pt" ]; then extra=(--resume); elif [ -d "$p" ]; then mv "$p" "$p.unfinished-$(date +%s)"; fi
  echo "$(date -Is) $p"
  .venv/bin/python -u -m experiments.reproduce_van --device cuda --model "$m" --size 16 --beta "$b" --batch 1000 --max-step 10000 --seed 42 --out "$p" "${extra[@]}"
 done
done
date -Is
