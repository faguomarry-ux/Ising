#!/bin/bash
# 显示任务进程、完成数和最新日志。 / Show processes, completion counts and recent log entries.
cd -- "$(dirname -- "$0")" || exit 1
date -Is
for job in wu chen refresh; do
 echo "$job $(cat "$job.pid")"
 ps -p "$(cat "$job.pid")" -o etime,args | tail -1
done
echo "Wu $(find wu -name result.json | wc -l)/40"
grep 'results/' wu.log | tail -1; tail -1 wu.log
echo "Chen $(find chen -name '*.done'|wc -l)/276"
for n in {0..7}; do tail -1 worker$n.log; done
for f in *.status; do if [ -f "$f" ];then echo "$f $(cat "$f")"; fi; done
tail -1 refresh.log
