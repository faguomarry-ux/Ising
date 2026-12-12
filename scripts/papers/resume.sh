#!/bin/bash
# 检查队列锁，只启动未运行的任务。 / Check queue locks and launch only inactive jobs.
set -eu
cd -- "$(dirname -- "$0")" || exit 1
test -f list7 && test -f reference.csv || { echo "Run init.sh first"; exit 1; }
exec 8>resume.lock
flock -n 8 || exit 1
for job in wu chen refresh; do
 if ! flock -n "$job.lock" true; then echo "$job already active"; continue; fi
 if [ "$job" = wu ] && [ "$(find wu -name result.json | wc -l)" -eq 40 ]; then continue; fi
 if [ "$job" = chen ] && [ "$(find chen -name '*.done' | wc -l)" -eq 276 ]; then continue; fi
 stamp=$(date +%s)
 if [ "$job" = wu ] && [ -f wu.status ]; then mv wu.status "wu.status.$stamp"; fi
 if [ "$job" = chen ]; then for file in worker*.status; do if [ -f "$file" ];then mv "$file" "$file.$stamp";fi;done;fi
 nohup bash "$job.sh" >>"$job.log" 2>&1 8>&- </dev/null & echo $! > "$job.pid"
 echo "$job resumed"
done
