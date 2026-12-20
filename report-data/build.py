"""按已归档的实验记录生成附录。 / Build the appendix from archived experiment records."""
import csv
from pathlib import Path
from statistics import mean

base=Path('benchmarks/three-questions')
long=Path('report-data/long')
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
    w(r'左上图以温度 $T=1/\beta$ 为横轴，高预算的点和误差棒表示四次重复的均值与样本标准差。虚线、点划线和点线分别表示键维 1 的精确转移核、局域核和独立抽样基准。右上图固定 $\beta=0.4$，比较三档预算，切片法计入整条积分路径。右上图与下图的浅色点为单次观测，连线连接各组均值。')

def interpretation(title,body):
    w(r'\par\medskip\noindent\textbf{'+title+r'}\quad '+body+r'\par')

w(r'\begingroup\setlength{\parindent}{0pt}\setlength{\parskip}{2pt}\small')
page('A','附录 A　问题一：采样的自关联时间与自由能误差',
     r'先比较九自旋方格上的能量自关联时间与自由能误差，再把更新区域从全格改为三维格点的一层。VAN 直接抽样，张量提议采用键维 $\chi=1$，另用精确核检验增大键维的作用。')
graphs(base/'study','','')
interpretation('相近耗时下的精度',r'$\beta=0.4$ 时，VAN 和切片积分在高预算下都用时约 0.64 秒，平均绝对误差分别为 $1.93\times10^{-7}$ 和 $4.98\times10^{-3}$。VAN 从中档升至高档后精度几乎不变，双精度重算显示单精度求值限制了进一步改善。')
interpretation('切片更新的相关性',r'三维每轮沿一个轴依次访问所有层。单次提议以其余层为条件。在 $\beta=0.4$ 时，平均接受率为 0.822，但能量自关联时间仍为 1.08 轮，高于独立采样的 0.50 轮。')
page('A2','A.2　如何区分提议误差、预热不足与积分误差',
     r'九自旋方格有 512 个构型。M1、M2 分别为键维 1、2 的独立提议 MH，L 为每轮九次随机尝试的局域 Metropolis。U、P 分别表示均匀初态与全正初态，数字表示预热轮数。各距离均为总变差距离。')
rr=data(base/'study/exact-kernel.csv')
table('完整转移矩阵给出的平稳相关性、接受率与预热后距离',r'$\beta$|核|$\tau_H$|接受率|U8|P8|U16|P16|U24|P24',
      [[r['beta'],'M'+r['chi'] if r['chi'] else 'L',*vals(r,'tau accept tv_hot_8 tv_ordered_8 tv_hot_16 tv_ordered_16 tv_hot_24 tv_ordered_24')] for r in rr],'kernel',3,1.2)
rr=data(base/'study/integration.csv')
table('精确能量在不同网格上的有符号求积误差',r'维度|$\Delta\beta$|梯形积分自由能|精确自由能|有符号差',
      [[r['dim']+'D',r['step'],num(r['f_grid'],8),num(float(r['f_grid'])-float(r['signed_error']),8),num(r['signed_error'],8)] for r in rr],'grid',4,1.2)
w(r'积分终点为 $\beta=0.4$。精确核中 $10^{-14}$ 量级的距离属于双精度数值残差。积分表使用精确能量，排除了链上采样波动，因此可以单独评估温度离散化的代价。')

interpretation('提议精度与预热',r'在 $\beta=0.4$，M1 的接受率仅为 0.466，$\tau_H=4.075$，比局域更新的 1.162 更长。全正初态经过 8 轮后仍与目标相距 0.229。改用 M2 后，条件分布得到精确表示，两种初态均达到独立采样极限。')
interpretation('积分网格',r'将网格步长减半，两种维度的误差均约缩至原来的四分之一，符合梯形公式的二阶精度。延长单条链可以降低能量估计的波动，却无法消除固定网格的求积误差。')

page('B','附录 B　问题二：网络结构、精度与训练时间')
fig(base/'architecture-cost.pdf',r'三种网络的训练曲线。浅线为单次运行，深线为同一步数的四次均值，竖虚线表示 100 毫秒。显示下限为 $10^{-14}$。','arch',1)
model={'linear':'单层','hidden':'三层稠密','conv':'三层卷积'}
rr=data(base/'architecture-summary.csv')
table('各结构在 600 步和 100 毫秒下的结果',r'$\beta$|结构|600 步耗时/s|平均变分差|标准差|TV|限时步数|限时变分差|限时标准差',
      [[r['beta'],model[r['network']],*vals(r,'seconds gap gap_sd tv'),num(r['steps_at_100ms'],2),*vals(r,'gap_at_100ms sd_at_100ms')] for r in rr],'arch',3,1.32)
w(r'变分差为 $D_{\mathrm{KL}}(q_\theta\Vert p_\beta)/(9\beta)$，TV 为第 600 步模型与精确分布的总变差距离。限时结果按每条曲线在 100 毫秒内最后完成的一步计算，再对四个种子取均值。单层在 $\beta=0.2$ 的结果接近双精度舍入下限。')
interpretation('固定训练时间',r'$\beta=0.4$ 时单层、三层稠密、三层卷积在 100 毫秒内分别完成约 392、171 和 19 步。此时单层的平均变分差仅为三层稠密的 $1/15$。当 $\beta=0.6$ 时，三层稠密的变分差反而约为单层的 $1/16$。')
interpretation('固定训练步数',r'在 $\beta=0.6$ 训练满 600 步后，三层稠密仍占优。完整枚举排除了训练集抽样波动，但参数量和优化难度同时改变，不能把差距全部归因于深度。')
extra=Path('benchmarks/extended')
page('B2','B.2　有限样本下，训练得更好能否推广到新构型？',
     r'每个温度和种子下，三种架构共享训练样本和独立抽取的 8192 个测试样本。较小训练集取较大集的前缀。每组以最大似然训练 600 步，四个种子共 108 次训练。')
fig(extra/'generalization.pdf',r'$\beta=0.4$ 时的泛化误差。左图虚线为训练损失，实线为测试损失。右图对真实分布精确求和，纵轴采用对数坐标。两图均取四种子平均。','heldout',1)
g={(float(r['beta']),int(r['n']),r['network'],int(r['step'])):r for r in data(extra/'generalization-summary.csv')}
rows=[]
for beta in (.2,.4,.6):
    for n in (64,512,4096):
        rows.append([beta,n,*[num(g[beta,n,m,600][k],5) for k in ('test_nll','forward_kl_per_site') for m in model]])
table('第 600 步的测试负对数似然与正向 KL 散度（四种子均值，每自旋 nat）',
      r'$\beta$|样本数|单层损失|稠密损失|卷积损失|单层 KL|稠密 KL|卷积 KL',rows,'heldout',3,1.25)
early_rows=[]
for m in model:
    for step in [50,600]:
        r=g[.4,64,m,step]
        early_rows.append([model[m],step,*vals(r,'train_nll test_nll test_nll_sd forward_kl_per_site',5)])
table(r'$\beta=0.4$、64 个训练样本时的损失与总体误差（每自旋 nat）',
      r'结构|更新步数|训练损失|测试损失|测试损失标准差|正向 KL',early_rows,'heldpath',2,1.06)
interpretation('过拟合的证据',r'在 $\beta=0.4$、64 个训练样本下，三层稠密网络第 50 至 600 步的训练损失从 0.5133 降至 0.4092，测试损失从 0.6315 升至 1.5727。64 次抽样平均只覆盖 48 种构型；正向 KL 同步上升，表明总体拟合也在恶化。')
interpretation('样本量的作用',r'同温度下，样本数增至 4096 时三层稠密网络的每自旋正向 KL 从 1.00232 降至 0.00490。第 600 步按温度、样本数及种子配对，单层在 36 组中的测试损失均更低。')
interpretation('训练终点的影响',r'卷积网络在第 50 步的平均测试损失低于单层，第 600 步则高于单层。两个检查点只用于比较轨迹，未用测试集选择训练步数。')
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
w(r'$D$ 为总变差距离；$\Delta e$ 和 $\Delta m$ 分别表示每自旋能量均值和每自旋绝对磁化均值的绝对误差。全部采用 $3\times3$ 开边界方格，$\beta=0.4$。下表为九输出单点网络。同一种子的两种生成规则和三个步数均复用同一套权重，训练时间只发生一次。')
table('学习单点后验的四种子均值与总变差距离的样本标准差',r'方法|步数|$D$|标准差|$\Delta e$|$\Delta m$|训练时间/s',
 [[methods[r['method']],r['steps'],*vals(r,'tv tv_sd energy_error abs_mag_error train_s',5)] for r in den if r['predictor']=='mlp'],'mlp')
interpretation('步数与预测误差',r'精确单点后验下，增加步数持续改善分布。换用学习后验后，流匹配从 16 步增至 64 步，距离仅从 0.07494 降至 0.07349。此时预测误差限制了增加步数的收益。')
page('C2','C.2　固定步数与固定时间为何给出不同选择？',
     r'固定 $\beta=0.4$，用精确后验的单点或双点边缘构造近似转移核，枚举求终点分布。计时单独生成 512 个样本，包括后验收缩、选边与抽样，排除完整分布评估。耗时取四次计时的中位数。')
# 同一行分别展示终点分布误差与生成耗时，两个横轴都从零开始。
w(r'\begin{center}\begin{tikzpicture}[x=.01\linewidth,y=5.6mm,font=\footnotesize]')
w(r'\definecolor{single}{HTML}{225B87}\definecolor{joint}{HTML}{B54D1E}')
w(r'\node at (41,1.1) {总变差距离 $D$};\node at (81,1.1) {生成耗时（毫秒）};')
for x0,top in [(24,0.04),(64,20)]:
    for i in range(5):
        x=x0+i*7
        w(fr'\draw[black!14] ({x},.45) -- ({x},-5.95);')
        w(fr'\node[below] at ({x},-6) {{{i*top/4:g}}};')
for j,m in enumerate(methods):
    for i,(k,a) in enumerate([(16,'independent'),(16,'maxcov'),(64,'independent')]):
        r=exact[m,a,k]
        y=-3.5*j-i
        color='joint' if a=='maxcov' else 'single'
        if i==1:w(fr'\node[anchor=west] at (0,{y}) {{{methods[m]}}};')
        w(fr'\node[anchor=east] at (23,{y}) {{{k} 步{modes[a]}}};')
        for x0,key,top,n in [(24,'tv',.04,5),(64,'median_ms',20,2)]:
            v=float(r[key])
            x=x0+28*v/top
            w(fr'\fill[{color}] ({x0},{y-.22}) rectangle ({x:.3f},{y+.22});')
            w(fr'\node[anchor=west] at ({x:.3f},{y}) {{{v:.{n}f}}};')
w(r'\end{tikzpicture}\par\captionof{figure}{精确后验下的终点分布误差与生成成本。两列的横轴均从零开始，条形越短越好。}\label{fig:tradeoff}\end{center}')
rows=[]
for m in methods:
    for k in [1,16,64]:
        for a in modes:
            r=exact[m,a,k]
            rows.append([methods[m],k,modes[a],*vals(r,'tv energy_error abs_mag_error',5),num(r['median_ms'],3)])
table('两种生成规则下的分布误差、物理量误差与耗时',r'方法|步数|更新|$D$|$\Delta e$|$\Delta m$|耗时（毫秒）',rows,'cost3',3,1.14)
interpretation('一步生成的反例',r'初始噪声与目标独立，强相关规则只恢复固定一条边的相关性。随机选边对十二条边取混合，终点总变差距离更低。')
interpretation('相同的 16 步',r'流匹配按后验协方差绝对值选边，相比逐位独立更新，总变差距离降低约 18.4\%，反向扩散降低约 18.0\%。随机选边的改善较小，说明联合更新的位置也会影响结果。流匹配的绝对磁化误差略升，分布改善并不保证每个物理量都更准。')
interpretation('相同的 17 毫秒预算',r'两种方法逐位更新 64 步只需 13.53 和 13.72 毫秒，距离分别为 0.00884 和 0.00949。强相关边更新 16 步已用去 16.46 和 16.68 毫秒，距离仍超过 0.03。')
interpretation('成本来自哪里？',r'当前实现先求出全部十二条邻边的双自旋边缘分布，再选择一条边。因此随机选边也要支付全边收缩的成本。下一页以网络同时预测十二条边的相关性，重新测量推理成本。')
page('C3','C.3　预测边相关性能节省多少时间？',
     r'本页重新计时，比较五种方案。精确法按行收缩；网络法另训 21 维输出模型，同时估计九个均值和十二个边乘积均值；混合法以精确均值配合网络预测的协方差。独立和联合分别记为 single 和 pair。')
fig(extra/'edge-cost.pdf',r'横轴为生成 512 个构型的耗时，纵轴为总变差距离。每条线从左到右为 4、16、32、64 步，越靠近左下角越好。两轴均采用对数坐标。','edgecost',1)
e={(r['method'],r['predictor'],r['mode'],int(r['steps'])):r for r in data(extra/'edge-summary.csv')}
rows=[]
for pred,mode,name in [('exact','independent','精确独立'),('exact','maxcov','精确联合'),('learned','independent','网络独立'),('learned','maxcov','网络联合'),('hybrid','maxcov','混合联合')]:
    for k in (16,64):
        rows.append([name,k,*[v for m in methods for v in [*vals(e[m,pred,mode,k],'tv tv_sd',5),num(e[m,pred,mode,k]['ms'],2)]]])
table('两种生成规则的总变差距离、跨种子标准差与中位耗时（毫秒）',
      r'方案|步数|流匹配 $D$|标准差|毫秒|扩散 $D$|标准差|毫秒',rows,'edgecost',2,1.15)
interpretation('计时口径',r'每个配置对四个种子各随机交错计时五次，共 800 次。耗时含预测、选边与抽样，不含训练和终点分布枚举。精确法由枚举确定分布误差，标准差列以短横线标示。与前页计时分批进行，比较使用本页重测的基线。')
interpretation('同一步数',r'16 步流匹配下，网络联合比精确联合少用约 64\% 时间，但总变差距离增至约 2.26 倍。保留精确单点均值后距离降至 0.03476。混合方案还需重新投影，不能把全部改善归因于单一误差项。')
interpretation('相同预算',r'以 17 毫秒为限，精确独立 64 步在两种规则下均达到 $D<0.01$。网络与混合方案的受测配置均未超过这一精度。')
wu=data(long/'wu_summary.csv')
chains=data(long/'chains.csv')
page('D','附录 D　原论文复现：Wu 等的周期铁磁方格',fr'Wu 等的基准检验自由能精度，Chen 等的基准检验重叠的时间相关性。以下分别报告 {len(wu)} 个训练点和 {len(chains)} 条双复本链的结果。前者以精确解为准，后者与作者公开数据比较。')
fig(long/'wu.pdf',r'周期方格的自由能估计与精确解比较\cite{wu}。左图放大 $\beta\geq0.38$ 区间，右图给出全部温度的相对误差的绝对值。','wu',1)
models=['made3','made6','conv3','conv6']
errors={(r['model'],float(r['beta'])):100*float(r['relative_error']) for r in wu}
refs=data(long/'wu_reference.csv')
rows=[]
for r in refs:
    b=float(r['beta'])
    rows.append([r['beta'],num(r['exact'],6),*[f'{errors[m,b]:.6f}' for m in models]])
for name,op in [('均值',mean),('最大值',max)]:
    rows.append([name,'--',*[f"{op(errors[m,float(r['beta'])] for r in refs):.6f}" for m in models]])
table('精确的每自旋自由能与四种网络的相对误差绝对值（百分数）',
      r'$\beta$|精确值|MADE3|MADE6|Conv3|Conv6',rows,'wueval',0,1.18)
interpretation('平均误差与最大误差',r'每点使用 $16\times16$ 周期格、种子 42、批量 1000、退火率 0.998，训练步号 0 至 10000。固定权重后独立抽取 4000 个样本。40 点中有 39 点误差低于 $0.1\%$。Conv3 在 7 个温度上误差最小，MADE6 的最大误差最低。单个种子不足以判定深度的普遍收益。\par\smallskip')
interpretation('评估误差的含义',r'在 $\beta=0.4$，MADE6 的每自旋自由能为 $-2.198566$，相对误差为 $0.04250\%$，朴素平均场（NMF）和 Bethe 的误差分别为 $3.7665\%$ 和 $1.5534\%$。在 $\beta=1$，Conv6 的 4000 个评估值完全相同，样本标准误为零，仍有 $0.01739\%$ 的偏差。仅凭这些数值无法判断构型覆盖程度。')
page('D2','D.2　Chen 等的三维 EA 自旋玻璃',r'采用 $8^3$ 开边界、等概率正负键。M、T1、T2 分别表示局域 Metropolis、单层和双层 TNMCMC。两种张量算法均取 $\chi=4$。每个无序实例用两个独立复本观测 $\lvert q\rvert$。')
fig(long/'chen.pdf',r'自旋玻璃的绝对重叠自关联时间与计算成本。虚线为文献参考值\cite{chen}，实心点为 12 个无序实例的算术均值，右图先按链求乘积再取均值。','chen',1)
layer=['M','T1','T2']
done={(int(r['layers']),float(r['beta'])):r for r in data(long/'chen_summary.csv')}
rows=[]
for b in sorted({b for z,b in done}):
    rows.append([f'{b:.2f}',*[num(done.get((z,b),{}).get(k),n) for k,n in [('tau6',2),('tau6_seconds',4)] for z in range(3)]])
table(r'积分自关联时间 $\tau_6$（轮）与逐链计算后取均值的成本 $\tau_6 t_s$（秒）',
      r'$\beta$|M（轮）|T1（轮）|T2（轮）|M（秒）|T1（秒）|T2（秒）',rows,'chen',0,1.2)
interpretation('双层与局域更新',r'按温度与无序种子配对，T2 在与 M 共同测试的 60 对中均以更少轮数去相关，实际成本却均高于 M。$\beta=1$ 时 M 和 T2 每轮分别耗时 0.0471 和 38.85 毫秒，T2 的平均自关联时间缩短至 M 的 $1/44.7$，平均成本仍为 M 的 18.5 倍。$\beta>1$ 未运行 M，表中以短横线标出。\par\smallskip')
interpretation('双层与单层更新',r'T2 对 T1 的 108 对比较中，107 对的自关联时间更短，106 对的实际成本更低。$\beta=1.2$ 时 T1 和 T2 的平均成本分别为 182.72 和 16.21 秒。同一无序实例在多个温度下重复使用，配对计数仅描述本批结果。')
page('D3','D.3　自旋玻璃的参考值与统计误差',r'参考自关联时间及误差来自 Chen 等\cite{chen}公开的 $L=8$ 补充数据。M、T1、T2 的参考每轮耗时依次为 1、22、39.5 毫秒。本次各组取无序种子 17 至 28，标准误按 12 个实例的样本标准差除以 $\sqrt{12}$ 计算。')
rows=[]
for r in data(long/'reference.csv'):
    z=int(r['layers'])
    v=done[z,float(r['beta'])]
    rows.append([layer[z],r['beta'],r['sweeps'],*vals(r,'tau error',2),*vals(v,'tau6 tau6_sem tau10',2)])
table('23 组双复本链的生产轮数及两种自洽截窗估计（单位均为轮）',
      r'法|$\beta$|生产轮数|参考 $\tau$|参考误差|本次 $\tau_6$|标准误|本次 $\tau_{10}$',rows,'plan',0,1.24)
w(r'各温度的预热与生产轮数按本次方案设置。本次生产链长约为参考 $\tau$ 的 100 倍，至少一万轮，另加 10\% 预热。张量更新轮换三轴，沿选定轴遍历单层或相邻双层，以完整能量差和正反提议概率校正，未加入作者程序的额外局域扫描。局域更新每轮按固定格点顺序扫描两个复本，与附录 A 的随机选点核不同。\par\smallskip')
w(r'$\tau_6$ 与 $\tau_{10}$ 分别取 6 和 10 倍自洽截窗。T1 在 $\beta=0.80$ 的种子 25 无法确定后一窗口，该组不报 $\tau_{10}$ 均值。该链生产长度仅约为估计 $\tau_6$ 的 14 倍，前后半链的 $|q|$ 均值分别为 0.471 和 0.252，提示长时估计不稳。其余 275 条链中有 44 条满足 $\lvert\tau_{10}/\tau_6-1\rvert>20\%$。逐链估计及前后半链均值见 \texttt{report-data/long/chains.csv}。\par\smallskip')
w(r'在 $\beta=1$，M 的参考自关联时间约为本次的 9.1 倍。三种算法的自关联时间排序与参考一致，但本次未重现相对局域更新的耗时优势。有限无序样本、截窗敏感性和更新细节限制定量比较，跨硬件耗时也不能直接换算。')
w(r'\endgroup')
Path('report-data/appendix.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
