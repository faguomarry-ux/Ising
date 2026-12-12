# 汇总已完成的训练点和采样链，与参考数据分开绘制。
# Plot completed runs and chains separately from reference data.
from pathlib import Path
import csv,json,sys,math,datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path.cwd().parents[1]))
from experiments.ising import torus_free_energy
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16})
def save(fig,name):
 for ext in ['pdf','png']:
  file=Path(name+'.'+ext)
  fig.savefig('tmp.'+ext,dpi=160)
  Path('tmp.'+ext).replace(file)
 plt.close(fig)
def rows(f):
 with open(f) as h:return list(csv.DictReader(h))
def table(name,header,data):
 with open(name+'.tmp','w') as h:
  w=csv.writer(h);w.writerow(header.split());w.writerows(data)
 Path(name+'.tmp').replace(name+'.csv')
def tau(q):
 x=np.abs(q.astype(float));x-=x.mean();n=len(x)
 if not x.any():return np.nan,np.nan
 f=np.fft.rfft(x,1<<(2*n-1).bit_length())
 c=np.fft.irfft(f.real**2+f.imag**2)[:n//2];c/=c[0]
 summed=np.cumsum(c)-.5
 def window(a):
  cut=np.flatnonzero(np.arange(len(c))>=a*summed)
  return summed[cut[0]] if len(cut) else np.nan
 return window(6),window(10)
ref=rows('reference.csv')
data=[];groups=[]
labels=['Metropolis','TNMCMC-1','TNMCMC-2'];colors=['#2264ac','#008264','#c14629']
for r in ref:
 z=int(r['layers']);b=float(r['beta']);n=int(r['sweeps']);pts=[]
 for s in range(17,29):
  key=f'z{z}-b{b:.2f}-s{s}';path=Path('chen',key+'.done')
  if not path.exists() or not path.stat().st_size:continue
  q=np.fromfile(path.with_suffix('.i16'),dtype=np.int16)
  assert len(q)==n and np.max(abs(q))<=512
  t,t10=tau(q);sec,acc=map(float,path.read_text().split())
  row=[key,z,b,s,n,t,t10,sec,t*sec,acc if z else '',abs(q[:n//2]).mean()/512,abs(q[n//2:]).mean()/512]
  data.append(row);pts.append(list(map(float,row[5:9])))
 if pts:
  a=np.array(pts);groups.append([z,b,len(a),*a.mean(0),a[:,0].std(ddof=1)/len(a)**.5 if len(a)>1 else ''])
table('chains','id layers beta disorder production tau6 tau10 seconds_per_sweep tau6_seconds accept qabs_first qabs_last',data)
table('chen_summary','layers beta disorders tau6 tau10 seconds_per_sweep tau6_seconds tau6_sem',groups)
fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
for z,label in enumerate(labels):
 x=[r for r in ref if int(r['layers'])==z]
 for k,ax in enumerate(axes):
  scale=[.001,.022,.0395][z] if k else 1
  ax.errorbar([float(r['beta']) for r in x],[float(r['tau'])*scale for r in x],yerr=[float(r['error'])*scale for r in x],fmt='--',color=colors[z],lw=1,alpha=.65,label=label)
  a=[r for r in groups if r[0]==z]
  ax.scatter([r[1] for r in a],[r[6 if k else 3] for r in a],s=20,color=colors[z])
  ax.set(yscale='log',xlabel='Inverse temperature β',ylabel=['Integrated time of |q| (sweeps)','Integrated time × seconds per sweep (s)'][k])
  ax.axvline(.9075,color='0.7',ls=':',lw=.5)
axes[0].legend(frameon=False)
fig.suptitle(f'Chen et al.   /   8³ EA     •     dashed: published S7, L=8     •     dots: new chains ({len(data)}/276)',fontsize=11)
save(fig,'chen')
def baselines(b):
 m=.999;u=.999;t=math.tanh(b)
 for _ in range(10000):
  m=math.tanh(4*b*m);u=math.tanh(3*math.atanh(t*u))
 p=(1+m)/2
 mf=-2*m*m+(p*math.log(p)+(1-p)*math.log(1-p))/b
 be=-(2*math.log(math.cosh(b))+math.log((1+t*u)**4+(1-t*u)**4)-2*math.log(1+t*u*u))/b
 return torus_free_energy(16,b),mf,be
bs=np.arange(1,11)/10;v=np.array([baselines(b) for b in bs])
table('wu_reference','beta exact nmf bethe',zip(bs,*v.T))
fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
axes[0].plot(bs,v[:,0],color='black',lw=1.2,label='Exact')
for k,l in enumerate(['NMF','Bethe'],1):
 axes[0].plot(bs,v[:,k],'--',label=l,color=['','0.55','#9181bf'][k])
 axes[1].plot(bs,abs(v[:,k]/v[:,0]-1),'--',label=l,color=['','0.55','#9181bf'][k])
wu=[]
for m,c in zip(['made3','made6','conv3','conv6'],['#db7c13','#b64228','#1266aa','#078773']):
 a=[]
 for b in bs:
  p=Path('wu',f'{m}-{b:.1f}','result.json')
  if not p.exists():continue
  r=json.loads(p.read_text());a.append([b,r['f'],r['relative_error']])
  wu.append([m,b,r['f'],r['se'],r['f_exact'],r['relative_error'],r['lowest_training_mean_100']])
 if a:
  x,y,e=np.array(a).T
  for ax,y0 in zip(axes,[y,e]):ax.plot(x,y0,'o-',ms=4,label=m,color=c)
table('wu_summary','model beta f se exact relative_error min_training_100',wu)
for ax in axes:ax.set_xlabel('Inverse temperature β')
axes[0].set(ylabel='Free energy per spin',xlim=(.38,1.03),ylim=(-2.25,-1.98))
axes[1].set(ylabel='Absolute relative error',yscale='log')
axes[0].legend(ncol=2,frameon=False)
fig.suptitle(f'Wu et al.   /   16 × 16 periodic Ising     •     independent evaluations ({len(wu)}/40)',fontsize=11)
save(fig,'wu')
print(datetime.datetime.now(),len(wu),len(data),flush=True)
