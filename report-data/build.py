"""按已归档的实验记录生成附录。 / Build the appendix from archived experiment records."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

base=Path('benchmarks/three-questions')
long=Path('report-data/long')
early=Path('report-data/early')
tex=[]
w=tex.append
def data(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def num(v,n=4):
    if v in ('','nan',None): return '--'
    x=float(v)
    if 0<abs(x)<.001:
        a,b=f'{x:.2e}'.split('e')
        return f'{a}e{int(b)}'
    return f'{x:.{n}f}'

def vals(r,keys,n=4):
    return [num(r[k],n) for k in keys.split()]

def page(key,title,desc=''):
    w(r'\clearpage\phantomsection\pdfbookmark[1]{'+title+'}{page'+key+'}')
    w(r'\noindent{\large\bfseries '+title+r'}\label{app:'+key+r'}\par\smallskip\hrule\medskip')
    if desc: w(r'\noindent '+desc+r'\par\medskip')

def table(title,labels,rows,tag,split=0,scale=1.08):
    w(r'\par\smallskip\begingroup\centering\captionof{table}{'+title+r'}\label{tab:'+tag+'}')
    w(r'\linespread{1.0}\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{3.4pt}\renewcommand{\arraystretch}{'+str(scale)+'}')
    head=labels.split('|')
    w(r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'r'*(len(head)-1)+r'@{}}\toprule')
    w(' & '.join(head)+r'\\\midrule')
    for i,row in enumerate(rows):
        assert len(row)==len(head),(tag,row)
        if split and i and i%split==0:w(r'\midrule')
        w(' & '.join(map(str,row))+r'\\')
    w(r'\bottomrule\end{tabular*}\par\endgroup\medskip')

def fig(p,cap,tag,width=.94):
    assert p.exists(),p
    w(r'\par\smallskip\begingroup\centering\includegraphics[width='+str(width)+r'\linewidth]{'+p.as_posix()+r'}\par\captionof{figure}{'+cap+r'}\label{fig:'+tag+r'}\par\endgroup\medskip')

def pair(p,cap,tag):
    for k,filename,title in [('first','sampling-tau','温度与能量自关联时间'),('second','sampling-cost','计算成本与自由能误差')]:
        q=p/(filename+'.pdf')
        assert q.exists()
        w(r'\begin{minipage}[t]{.49\linewidth}\centering\includegraphics[width=\linewidth]{'+q.as_posix()+r'}\captionof{figure}{'+cap+title+r'}\label{fig:'+tag+k+r'}\end{minipage}'+(r'\hfill%' if k=='first' else r'\par\medskip'))
def graphs(p,name,tag):
    w(r'\noindent%')
    pair(p,name,'{}'.format(tag))
    fig(p/'dimensions.pdf',name+'中档预算下二维与三维的自由能误差',tag+'dim')
    w(r'点为四个种子的实测值或其均值，自关联图与成本图采用跨种子样本标准差。自关联图的虚线和点线给出精确核及独立采样基准。成本图在 $\beta=0.4$ 对比三档预算，张量方法计入从零到目标逆温度的整条积分路径。')

def runs(p,key,title):
    page(key,title,r'每行对应四次重复。V 表示 VAN，T 表示键维一的 MPS-MH。末四列为各基础种子的每自旋自由能绝对误差，均值和样本标准差列采用相同单位。$n$ 为自关联估计有效的重复数，时间为平均自由能计算成本。')
    group=defaultdict(dict)
    def idx(r): return (r['dim'],r['budget'],r['beta'],r['method'])
    for r in data(p/'per-run.csv'):group[idx(r)][int(r['base_seed'])]=r
    rows=[]
    for r in data(p/'aggregate.csv'):
        d,b,x,m=idx(r)
        obs=group[idx(r)]
        assert sorted(obs)==[101,1009,2027,4099]
        rows.append([d+'D'+dict(low='低',medium='中',high='高')[b],x,m[0].upper(),r['tau_n'],
                    *vals(r,'tau_mean free_energy_cost_s_mean',3),*vals(r,'abs_f_error_mean abs_f_error_sd',5),
                    *[num(obs[k]['abs_f_error'],5) for k in sorted(obs)]])
    assert len(rows)==44
    table('44 组统计与 176 次分温度记录的自由能误差',r'预算|$\beta$|法|$n$|$\tau_H$|秒|均值|标准差|101|1009|2027|4099',rows,key,0,1.02)
    w(r'科学记数法中 $a\mathrm{e}{-}k$ 表示 $a\times10^{-k}$。表中显示值已舍入，完整能量、自由能、接受率和误差分解见同批次的 \texttt{per-run.csv}。')

w(r'\begingroup\setlength{\parindent}{0pt}\setlength{\parskip}{2pt}\small')
page('A','附录 A　问题一：采样效率与误差',r'主实验使用 Linux 单线程 CPU。附录 B（第~\pageref{app:B} 页）给出架构实验，C（第~\pageref{app:C} 页）给出去噪实验，D（第~\pageref{app:D} 页）收录两篇原论文的完整复现，E（第~\pageref{app:E} 页）比较设备，F（第~\pageref{app:F} 页）列出初验，G（第~\pageref{app:G} 页）提供代码和复现命令。')
graphs(base/'study','主实验：','')
runs(base/'study','A2','A.2　Linux CPU 各温度、预算与随机种子')
page('A3','A.3　精确转移核、预热与热力学积分',r'九自旋方格有 512 个构型。M1、M2 分别为键维 1、2 的独立提议 MH，L 为每轮九次随机尝试的局域 Metropolis。U、P 分别表示均匀初态与全正初态，数字表示预热轮数。各距离均为总变差距离。')
rr=data(base/'study/exact-kernel.csv')
table('完整转移矩阵给出的平稳相关性、接受率与预热后距离',r'$\beta$|核|$\tau_H$|接受率|U8|P8|U16|P16|U24|P24',
      [[r['beta'],'M'+r['chi'] if r['chi'] else 'L',*vals(r,'tau accept tv_hot_8 tv_ordered_8 tv_hot_16 tv_ordered_16 tv_hot_24 tv_ordered_24')] for r in rr],'kernel',3,1.2)
rr=data(base/'study/integration.csv')
table('精确能量在不同网格上的有符号求积误差',r'维度|$\Delta\beta$|梯形积分自由能|精确自由能|有符号差',
      [[r['dim']+'D',r['step'],num(r['f_grid'],8),num(float(r['f_grid'])-float(r['signed_error']),8),num(r['signed_error'],8)] for r in rr],'grid',4,1.2)
w(r'积分终点为 $\beta=0.4$。精确核中 $10^{-14}$ 量级的距离属于双精度数值残差。积分表使用精确能量，排除了链上采样波动，因此可以单独评估温度离散化的代价。')

page('B','附录 B　问题二：网络结构、精度与训练时间')
fig(base/'architecture-cost.pdf',r'三种网络的训练曲线。浅线为单次运行，深线为同一步数的四次均值，竖虚线表示 100 毫秒。显示下限为 $10^{-14}$。','arch',1)
model={'linear':'单层','hidden':'三层稠密','conv':'三层卷积'}
rr=data(base/'architecture-summary.csv')
table('各结构在 600 步和 100 毫秒下的结果',r'$\beta$|结构|600 步耗时/s|平均变分差|标准差|TV|限时步数|限时变分差|限时标准差',
      [[r['beta'],model[r['network']],*vals(r,'seconds gap gap_sd tv'),num(r['steps_at_100ms'],2),*vals(r,'gap_at_100ms sd_at_100ms')] for r in rr],'arch',3,1.32)
w(r'变分差为 $D_{\mathrm{KL}}(q_\theta\Vert p_\beta)/(9\beta)$，TV 为第 600 步模型与精确分布的总变差距离。限时结果按每条曲线在 100 毫秒内最后完成的一步计算，再对四个种子取均值。单层在 $\beta=0.2$ 的结果接近双精度舍入下限。')
page('B2','B.2　36 次网络训练的独立结果','三种网络都采用双精度完整枚举。各列报告第 600 步的训练耗时、变分差与总变差距离，以及限时 100 毫秒时的最后一步和变分差。参数量包含掩码遮蔽的权重。')
group=defaultdict(list)
for r in data(base/'architecture/curves.csv'):group[r['beta'],r['network'],r['seed']].append(r)
rows=[]
for r in rr:
    for seed in ['101','1009','2027','4099']:
        obs=group[r['beta'],r['network'],seed]
        assert len(obs)==601
        v=obs[-1];a=[x for x in obs if float(x['train_s'])<=.1][-1]
        rows.append([r['beta'],model[r['network']],seed,v['parameters'],*vals(v,'train_s gap tv',5),a['step'],num(a['gap'],5)])
table('逐种子训练终点与限时截面',r'$\beta$|结构|种子|参数量|耗时/s|变分差|TV|限时步数|限时变分差',rows,'runs2',4,1.13)
page('C','附录 C　问题三：独立去噪、联合去噪与神经网络后验')
fig(base/'denoising.pdf','各去噪步数的终点总变差距离。实线对应精确后验，虚线为学习单点后验的四个种子均值。','joint',.96)
den=data(base/'denoise-summary.csv')
def index3(r):return r['method'],r['mode'],int(r['steps'])
exact={index3(r):r for r in den if r['predictor']=='exact'}
steps=sorted({k for m,a,k in exact})
methods={'flow':'流匹配','diffusion':'扩散'}
modes={'independent':'独立','random':'随机边','maxcov':'强相关边'}
table('精确单点后验下的独立去噪',r'步数|流匹配 $D$|流匹配 $\Delta e$|流匹配 $\Delta m$|扩散 $D$|扩散 $\Delta e$|扩散 $\Delta m$',
 [[k,*sum([vals(exact[m,'independent',k],'tv energy_error abs_mag_error',5) for m in methods],[])] for k in steps],'flow',0,1.13)
w(r'$D$ 为总变差距离；$\Delta e$ 和 $\Delta m$ 分别表示每自旋能量均值和每自旋绝对磁化均值的绝对误差。全部采用 $3\times3$ 开边界方格，$\beta=0.4$。下表中同一预测器用于两种生成规则。')
table('学习单点后验的四种子均值与总变差距离的样本标准差',r'方法|步数|$D$|标准差|$\Delta e$|$\Delta m$|训练时间/s',
 [[methods[r['method']],r['steps'],*vals(r,'tv tv_sd energy_error abs_mag_error train_s',5)] for r in den if r['predictor']=='mlp'],'mlp')
times=defaultdict(dict)
for r in data(base/'paths/timings.csv'):
    times[index3(r)][int(r['seed'])]=float(r['seconds'])*1000
for ix,m in enumerate(methods):
    page('C'+str(ix+2),'C.'+str(ix+2)+'　'+('离散流匹配' if ix==0 else '反向扩散')+'的完整精确后验结果与实测时间',
         r'每行的误差从终点完整分布计算。耗时为生成 512 个样本的毫秒数，含后验收缩、选边和抽样，不含完整分布评估。末四列为四次独立计时，列标题是种子。')
    rows=[]
    for k in steps:
        for a in modes:
            r=exact[m,a,k]
            ts=times[m,a,k]
            assert len(ts)==4
            rows.append([k,modes[a],*vals(r,'tv energy_error abs_mag_error',5),num(r['median_ms'],3),*[num(ts[j],3) for j in sorted(ts)]])
    table(methods[m]+'的 30 组更新配置与 120 次计时',r'步数|更新|$D$|$\Delta e$|$\Delta m$|中位数|101|1009|2027|4099',rows,'cost3' if ix==0 else 'costdiff',3,1.27)
    w(r'强相关边按后验协方差的绝对值选择。两种选边算法均计算所有邻边的二位边缘；随机边的理论终点分布对十二条边求平均，计时则为每个样本实际抽取一条边。')
page('C4','C.4　共享去噪网络的逐种子结果',r'每个种子只训练一个网络。训练后将其单点后验分别代入两种生成规则，在 4、16 和 64 步下独立计算终点分布。下表中的同一种子共享一次训练耗时。')
rr=[r for r in data(base/'paths/paths.csv') if r['predictor']=='mlp']
table('四个去噪网络的 24 组独立评估',r'种子|方法|步数|$D$|$\Delta e$|$\Delta m$|训练时间/s',
      [[r['seed'],methods[r['method']],r['steps'],*vals(r,'tv energy_error abs_mag_error train_s',6)] for r in rr],'mlpseed',6,1.34)
w(r'比较同一种子的相同步数可固定去噪网络的参数。不同种子间的变动包括初始化与训练抽样的影响。这里用精确平衡样本训练，不能据此估算大格点生成训练集所需的时间。')
wu=data(long/'wu_summary.csv')
chains=data(long/'chains.csv')
stamp=(long/'timestamp.txt').read_text().strip()
page('D','附录 D　原论文复现：Wu 等的周期铁磁方格',fr'{stamp}（北京时间）完成汇总。Wu 的 {len(wu)}/40 个训练点与 Chen 的 {len(chains)}/276 条双复本链全部完成。两项实验采用各自的物理模型，与附录 A 分开比较。')
fig(long/'wu.pdf',r'Wu 等图 2(a) 的复算。左图放大 $\beta\geq0.38$ 区间，右图给出全部温度的绝对相对误差。','wu',1)
models=['made3','made6','conv3','conv6']
errors={(r['model'],float(r['beta'])):100*float(r['relative_error']) for r in wu}
refs=data(long/'wu_reference.csv')
rows=[]
for r in refs:
    b=float(r['beta'])
    rows.append([r['beta'],num(r['exact'],6),*[f'{errors[m,b]:.6f}' for m in models]])
for name,op in [('均值',mean),('最大值',max)]:
    rows.append([name,'--',*[f"{op(errors[m,float(r['beta'])] for r in refs):.6f}" for m in models]])
table('每自旋精确自由能与四种网络的绝对相对误差（百分数）',
      r'$\beta$|精确值|MADE3|MADE6|Conv3|Conv6',rows,'wueval',0,1.18)
w(r'每点使用 $16\times16$ 周期格、种子 42、批量 1000、退火率 0.998，训练步号 0 至 10000。固定权重后独立抽取 4000 个样本。40 点中有 39 点误差低于 $0.1\%$。Conv3 在 7 个温度上误差最小，MADE6 的最大误差最低。单个种子不足以判定深度的普遍收益。\par\smallskip')
w(r'在 $\beta=0.4$，MADE6 的每自旋自由能为 $-2.198566$，误差为 $0.04250\%$，均匀场 NMF 和 Bethe 的误差分别为 $3.7665\%$ 和 $1.5534\%$。在 $\beta=1$，Conv6 的 4000 个评估值完全相同，样本标准误为零，仍有 $0.01739\%$ 的偏差。仅凭这些数值无法判断构型覆盖程度。')
page('D2','D.2　Chen 等的三维 EA 自旋玻璃',r'采用 $8^3$ 开边界、等概率正负键。M、T1、T2 分别表示局域 Metropolis、单层和双层 TNMCMC。两种张量算法均取 $\chi=4$。每个无序实例用两个独立复本观测 $\lvert q\rvert$。')
fig(long/'chen.pdf','Chen 等图 2(a) 的复算。虚线为作者参考值，实心点为本次 12 个无序实例的均值。','chen',1)
layer=['M','T1','T2']
done={(int(r['layers']),float(r['beta'])):r for r in data(long/'chen_summary.csv')}
rows=[]
for b in sorted({b for z,b in done}):
    rows.append([f'{b:.2f}',*[num(done.get((z,b),{}).get(k),n) for k,n in [('tau6',2),('tau6_seconds',4)] for z in range(3)]])
table(r'积分自关联时间 $\tau_6$（轮）与逐链计算后取均值的成本 $\tau_6 t_s$（秒）',
      r'$\beta$|M（轮）|T1（轮）|T2（轮）|M（秒）|T1（秒）|T2（秒）',rows,'chen',0,1.2)
w(r'按温度与无序种子配对，T2 在与 M 共同测试的 60 对中均以更少轮数去相关，实际成本却均高于 M。$\beta=1$ 时 M 和 T2 每轮分别耗时 0.0471 和 38.85 毫秒，T2 的平均自关联时间缩短至 M 的 $1/44.7$，平均成本仍为 M 的 18.5 倍。$\beta>1$ 未运行 M，表中以短横线标出。\par\smallskip')
w(r'T2 对 T1 的 108 对比较中，107 对的自关联时间更短，106 对的实际成本更低。$\beta=1.2$ 时 T1 和 T2 的平均成本分别为 182.72 和 16.21 秒。同一无序实例在多个温度下重复使用，配对计数仅描述本批结果。')
page('D3','D.3　自旋玻璃的参考值与统计误差',r'参考自关联时间及误差取自作者补充图 S7 的 $L=8$ 数据，图 2(a) 的参考每轮耗时依次为 1、22、39.5 毫秒。本次各组取无序种子 17 至 28，标准误按 12 个实例的样本标准差除以 $\sqrt{12}$ 计算。')
rows=[]
for r in data(long/'reference.csv'):
    z=int(r['layers'])
    v=done[z,float(r['beta'])]
    rows.append([layer[z],r['beta'],r['sweeps'],*vals(r,'tau error',2),*vals(v,'tau6 tau6_sem tau10',2)])
table('23 组双复本链的生产轮数及两种自洽截窗估计（单位均为轮）',
      r'法|$\beta$|生产轮数|参考 $\tau$|参考误差|本次 $\tau_6$|标准误|本次 $\tau_{10}$',rows,'plan',0,1.24)
w(r'原文逐点预算未完全给出。本次生产链长约为参考 $\tau$ 的 100 倍，至少一万轮，另加 10\% 预热。张量更新轮换三轴，沿选定轴遍历单层或相邻双层，以完整能量差和正反提议概率校正，未加入作者程序的额外局域扫描。计时包含两个复本。\par\smallskip')
w(r'$\tau_6$ 与 $\tau_{10}$ 分别取 6 和 10 倍自洽截窗。T1 在 $\beta=0.80$ 的种子 25 无法确定后一窗口，该组不报 $\tau_{10}$ 均值。其余 275 条链中有 44 条满足 $\lvert\tau_{10}/\tau_6-1\rvert>20\%$。逐链估计及前后半链均值见 \texttt{report-data/long/chains.csv}。\par\smallskip')
w(r'在 $\beta=1$，M 的参考自关联时间约为本次的 9.1 倍。三种算法的自关联时间排序与参考一致，但绝对值仍有明显差距。有限无序样本、截窗敏感性和更新细节限制定量比较，跨硬件耗时也不能直接换算。')
for key,p,name in [('E',Path('benchmarks/budget-study-v1'),'Windows CPU'),('E3',Path('benchmarks/server-2026-12-12/study'),'Linux GPU')]:
    page(key,('附录 E　早期预算复现：' if key=='E' else 'E.3　早期预算复现：')+name,
         'Windows 使用 Ryzen 5 6600H 单线程，Linux GPU 使用 RTX 5090 D v2。两批均沿用相同的尺寸、温度、训练步数及种子。图表按设备分别保留，正文的主要计时来自附录 A。')
    graphs(p,name+'：',key)
    runs(p,key+'runs',('E.2　' if key=='E' else 'E.4　')+name+' 的分温度结果')
def cfg(d):
    return json.loads((early/d/'config.json').read_text())
page('F','附录 F　短链、入口测试与预算校准','以下初验在 Windows CPU 上进行，基础种子为 42。测试用于核对公式、接口和断点续训。它们的训练长度、边界和抽样设置与正式复现不同。')
rows=[]
for d,mark in [('cpu-2d-smoke','方格'),('cpu-3d-smoke','立方'),('cost-calibration-3x3','校准'),('course-bmps-smoke','截断')]:
    c=cfg(d)
    for r in data(early/d/'summary.csv'):
        rows.append([mark,r['beta'],r['method'].upper(),r['seed_used'],*vals(r,'e f f_ref abs_f_error',6),*vals(r,'tau accept free_energy_cost_s',3)])
table('初验及校准的逐次记录，能量和自由能均按每自旋计',r'组别|$\beta$|法|种子|能量|自由能|精确值|绝对误差|$\tau_H$|接受率|成本/s',rows,'early',0,1.22)
w(r'方格和立方分别采用 $3\times3$ 与 $2^3$，VAN 分别训练 100 和 45 步，张量提议采用稠密行转移，提议逆温度为目标的 0.8 倍。校准组取 $\chi=1$、300 个训练步；截断组取 $\chi=2$、3 个训练步。VAN 直接抽样，无接受率。')
page('F2','F.2　早期二维校验图','上排为稠密行转移初验，下排为键维二的 MPS 接口测试。单温度图只显示对应的点，同一批数据的重复导出图只收录一次。')
w(r'\noindent%')
pair(early/'cpu-2d-smoke','稠密行转移：','early')
w(r'\bigskip\noindent%')
pair(early/'course-bmps-smoke','有限键维：','bmps')
w(r'这些图来自早期程序的单次测量。极少的训练步数与短链会造成较大波动，尤其不能把一次测得的耗时视为稳态运行成本。多种子、分预算的正式对照见附录 A。')
page('F3','F.3　原论文代码的短训练与短链校验',r'本页汇总 Python 入口测试。Wu 的测试取周期边界和 $\beta=0.4$；Chen 的测试取三维开边界与无序种子 17。')
rows=[]
for d,name in [('wu-cpu-conv3','卷积'),('wu-cpu-L16-entry','原尺寸'),('wu-cpu-made3','续训'),('wu-cpu-made3-continuous','连续'),('wu-cpu-small-training','短训练')]:
    c=cfg(d)
    r=json.loads((early/d/'result.json').read_text())
    rows.append([name,c['model'],c['size'],c['max_step'],c['batch'],c['anneal'],c['eval_samples'],*vals(r,'f f_exact se',6)])
table('Wu 入口在不同尺寸和训练长度下的独立评估','实验|网络|边长|末步|批量|退火率|评估数|估计值|精确值|标准误',rows,'wusmall',0,1.35)
w('续训和连续训练两行用于检查同设备恢复。末步从零起算。短训练尚处于退火阶段，原尺寸入口只验证大格点的前向与更新过程。')
rows=[]
for d in ['chen-cpu-L3','chen-cpu-L8-entry','chen-cpu-L8-short']:
    c=cfg(d)
    for r in data(early/d/'summary.csv'):
        rows.append([c['size'],r['beta'],'M' if r['method']=='metropolis' else 'T1',c['pairs'],c['warmup'],c['sweeps'],*vals(r,'mean_abs_q e_per_spin accept tau_abs_q sweep_s',5)])
table('Chen 入口的有限长度采样',r'边长|$\beta$|法|复本对|预热|轮数|平均 $\lvert q\rvert$|能量|接受率|$\tau_{\lvert q\rvert}$|秒/轮',rows,'chensmall',2,1.35)
w(r'边长 3 时取 $\chi=1$，边长 8 时取 $\chi=4$。两轮记录无法给出有效自关联估计，缺失值以短横线表示。24 轮时两种方法的平均绝对重叠仍有显著数值差距，不能据此判断是否达到平衡。原尺寸长链及第二种截窗的结果见附录 D。')
w(r'\endgroup')
Path('report-data/appendix.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
