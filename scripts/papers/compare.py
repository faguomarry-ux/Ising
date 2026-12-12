# 核对两次预算实验的配置、精确参考值与统计结果。
# Compare settings, exact references and statistics across budget studies.
import csv,json,math
from pathlib import Path
a,b=Path('../../benchmarks/budget-study-v1'),Path('study')
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
for name,num in [('exact-kernel',18),('integration',8),('per-run',176),('aggregate',44)]:
 x,y=(read(p/(name+'.csv')) for p in (a,b))
 assert len(x)==len(y)==num
 cols={'per-run':'dim budget base_seed method beta seed_used e_ref f_ref','aggregate':'dim budget method beta n'}.get(name)
 diffs=[]
 for u,v in zip(x,y):
  for k in cols.split() if cols else u:
   if u[k]!=v[k]:diffs.append(abs(float(u[k])-float(v[k])))
 print(name,num,max(diffs,default=0))
 assert max(diffs,default=0)<1e-10
configs=[json.loads(p.read_text()) for p in b.glob('*/config.json')]
assert len(configs)==16 and all(c['device_used']=='cuda' for c in configs)
assert len(list(b.glob('*/*.pt')))==88 and len(list(b.glob('*/*.npz')))==176
with open('comparison.csv','w') as f:
 w=csv.writer(f);w.writerow(['dim','budget','method','beta','cpu_mae','gpu_mae','cpu_cost_s','gpu_cost_s','cpu_tau','gpu_tau'])
 for u,v in zip(x,y):
  row=[v[k] for k in ['dim','budget','method','beta']]+[r[k] for k in ['abs_f_error_mean','free_energy_cost_s_mean','tau_mean'] for r in [u,v]]
  w.writerow(row)
  if row[0:2]==['2','high'] and row[3]=='0.4':print(row)
