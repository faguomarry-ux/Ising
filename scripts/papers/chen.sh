#!/bin/bash
# 并行运行八份采样清单，分别记录日志和退出码。
# Run eight sampling lists in parallel with separate logs and exit codes.
set -eu
cd -- "$(dirname -- "$0")" || exit 1
exec 9>chen.lock
flock -n 9 || exit 2
for j in {0..7}; do
 (rc=0; nice -n 10 bash julia.sh chain.jl list$j >>worker$j.log 2>&1 || rc=$?; echo $rc >worker$j.status) &
done
wait
