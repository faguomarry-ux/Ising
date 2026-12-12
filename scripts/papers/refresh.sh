#!/bin/bash
# 定期汇总已完成的结果，所有任务退出后再更新一次。
# Refresh completed results periodically and once more after all jobs exit.
cd -- "$(dirname -- "$0")" || exit 1
exec 9>refresh.lock
flock -n 9 || exit 2
while true; do
 if [ -f wu.status ] && [ "$(ls worker*.status 2>/dev/null | wc -l)" = 8 ]; then exec ../../.venv/bin/python report.py; fi
 ../../.venv/bin/python report.py || exit 1
 sleep 300
done
