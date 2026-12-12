# 从公开数据估算链长，并分配八个进程的工作量。
# Estimate chain lengths from published data and balance eight workers.
from pathlib import Path
import csv
d=Path('chen');d.mkdir(exist_ok=True)
pts=[]
for r in csv.DictReader(open('TNMCMC/figure_data/Fig_S07_EA_temperature/tau_points.csv')):
 if r['L']!='8':continue
 z={'0':0,'4':1,'4416':2}[r['method']]
 b=round(1/float(r['temperature']),2)
 t=float(r['tau_int_abs_q'])
 n=max(10000,1000*int((100*t+999)//1000))
 pts.append((z,b,n,t,float(r['error'])))
assert len(pts)==23
with open('reference.csv','w') as f:
 print('layers,beta,sweeps,tau,error',file=f)
 for p in sorted(pts): print(*p,sep=',',file=f)
jobs=[[] for _ in range(8)];cost=[0]*8
for s in range(17,29):
 for z,b,n,t,e in sorted(pts,key=lambda p:(p[1],p[0])):
  j=min(range(8),key=cost.__getitem__)
  jobs[j].append(f'{z} {b} {s} {n//10} {n} z{z}-b{b:.2f}-s{s}')
  cost[j]+=n*[.00005,.018,.031][z]
for j,job in enumerate(jobs):Path(f'list{j}').write_text('\n'.join(job)+'\n')
print(len(pts),sum(map(len,jobs)),sum(p[2] for p in pts)*12,max(cost)*1.1/3600)
