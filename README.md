# Ising 模型的采样效率、网络结构与联合去噪

[阅读完整报告（PDF）](document.pdf) · [正文源码](document.tex) · [实验附录](report-data/appendix.tex) · [代码附录](report-data/code-appendix.tex) · [主实验数据](benchmarks/three-questions/) · [论文复现数据](report-data/long/)

怎样在有限计算时间内生成既符合能量分布、又保留空间相关性的 Ising 自旋构型？我们依次比较采样算法、网络结构和去噪时的联合更新。问题三将离散流匹配（Discrete Flow Matching）与反向扩散放在同一条概率路径上，分别考察固定步数和固定时间下的误差。

**三个问题、两项扩展实验和两篇论文的基准复算均已完成。** [完整复现结果](#两篇论文图-2a-的完整结果)中，Wu 的 40 个训练点有 39 个自由能相对误差低于 0.1%。Chen 的 276 条链显示，双层更新能显著减少去相关所需轮数，但在与 Metropolis 共同测试的 60 对样本上均更耗时。下表单列小格点主实验。

## 三个问题与主要发现

| 问题 | 如何比较 | 本次主要发现 |
| --- | --- | --- |
| 一、VAN 和 TNMCMC 谁采得更准、更快？ | 16 组预算，176 条记录，精确枚举和局域 Metropolis 对照 | β=0.4 时 VAN 的自由能误差较小。整格更新的自关联时间高度依赖键维。 |
| 二、加深网络是否值得？ | 36 次全状态训练与 108 次有限样本训练 | 100 毫秒预算下，β=0.4 时单层占优，β=0.6 时三层稠密占优。有限样本最大似然训练 600 步后，单层测试损失最低。 |
| 三、去噪时能否只联合更新最相关的一对自旋？ | 流匹配与扩散，比较精确后验、学习预测和混合方案 | 16 步时按协方差选边改善总变差距离。学习预测降低联合更新耗时，但在 17 毫秒预算下，精确逐位 64 步更准。 |

## 报告与数据索引

正文、参考文献和英文摘要共 8 页。第 3 节报告原尺寸复现，第 4–6 节分别回答采样、网络结构与联合去噪三个问题。附录收录 10 幅实验图、关键结果表和代码节选。逐次运行数据可通过下表查阅。

| 附录 | PDF 页码 | 实验记录与代码 |
| --- | --- | --- |
| A | 9–10 | [采样预算、精确转移核与积分误差](benchmarks/three-questions/study/) |
| B | 11–12 | [36 次全状态训练](benchmarks/three-questions/architecture/curves.csv) · [108 次有限样本训练](benchmarks/extended/heldout.csv) |
| C | 13–15 | [原去噪实验](benchmarks/three-questions/paths/) · [边预测误差](benchmarks/extended/quality.csv) · [800 次计时](benchmarks/extended/cost.csv) |
| D | 16–18 | [Wu 和 Chen 的完整结果及参考值](report-data/long/) |
| E | 19–22 | [服务器配置与复现说明](report-data/code-appendix.tex) · [核心代码](experiments/) · [批量运行脚本](scripts/) |

在仓库根目录运行 `latexmk -lualatex document.tex` 即可用归档数据编译报告，需安装支持中文的 TeX 发行版。编译需保留实验源码目录，附录 E 使用 LaTeX 的 qrcode 宏包并直接读取 Python 与 Julia 文件。实验代码链接固定到 [c428eef](https://github.com/faguomarry-ux/Ising/tree/c428eef4e35eff28c7a02aa4a4526c02347a0bb8)，编译修订版报告请使用主分支。编译无需重新训练。可运行 `python -X utf8 report-data/check_results.py` 从逐次记录重新核对附录 A–D 的主要汇总值、配对计数和 17 毫秒预算内的排序。此检查不训练模型，也不修改数据。更新归档数据后，可用 `python -X utf8 report-data/build.py` 重新生成附录，再核对正文引用的数值和页码。

## 复跑三组主实验

2026 年 12 月 20 日核对的服务器配置如下。主机配置与各实验实际使用的资源分列在报告附录 E。

| 项目 | 配置 |
| --- | --- |
| CPU 与内存 | Intel Core Ultra 7 265K，20 核 20 线程，系统可见内存约 251.1 GiB |
| GPU | NVIDIA GeForce RTX 5090 D v2，显存 24,455 MiB，驱动 580.159.03 |
| 系统 | Ubuntu 24.04.4 LTS，x86_64 |
| 计算环境 | Python 3.12.14，PyTorch 2.10.0+cu128，NumPy 2.5.5，Julia 1.11.7 |

主实验各用单个 CPU 计算线程，服务器同时运行其他任务。测试含 GPU 入口，加入扩展实验后服务器上 15 项均通过。这三组实验只需 Python 环境，后文 Julia 代码用于独立的原论文实验。

```bash
uv sync --locked
uv run --locked python -m unittest discover -v
bash scripts/three_questions.sh
```

[运行脚本](scripts/three_questions.sh)创建新的 `results/three-XXXXXXXX/`，运行三组计算并[汇总出图](experiments/three_report.py)。种子为 101、1009、2027、4099。问题一的第 i 个温度从零编号，以 s+2i 和 s+2i+1 区分 VAN 与张量采样；其余随机试验直接使用 s。问题三精确传播行中的 seed=0 表示无随机抽样，随机边在分布计算中对全部 12 种选择取平均。

### 复跑有限样本与边预测实验

2026-12-20 在同一 Linux 服务器完成，使用上述四个种子和单线程 CPU，保留 [逐次数据与图表](benchmarks/extended/)。从仓库根目录执行以下命令，新结果写入独立目录。完整运行会训练 108 个自回归网络及 4 个共享去噪网络。后者的生成耗时单独测量。

```bash
mkdir -p results
d=$(mktemp -d results/extended-XXXXXXXX)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python -m experiments.generalization --out "$d/heldout.csv"
uv run --locked python -m experiments.edge_study --out "$d/paired"
cp "$d/heldout.csv" "$d/paired/"
uv run --locked python -m experiments.extended_report --root "$d/paired"
```

只刷新归档汇总和图表可运行 `uv run --locked python -m experiments.extended_report`。程序同时核对配置覆盖率和原实验精确后验基线。之后重新生成附录并编译报告。

## 问题一　同一物理系统中，哪种采样方法更合算？

**设计。** 采用零外场、开边界、最近邻铁磁 Ising 模型，J 和玻尔兹曼常量均为 1。二维 3×3 用三档预算，三维 2×2×2 用中档。VAN 从固定网络独立抽样，张量网络按行收缩后做 Metropolis–Hastings 校正。计时包含 VAN 的训练与评估，切片法计到目标温度的整条热力学积分路径。详细预算见下文和 [study.py](experiments/study.py)。

| β=0.4 | 方法 | 每自旋自由能平均绝对误差 | 平均成本（秒） | 实测能量自关联时间 |
| --- | --- | ---: | ---: | ---: |
| 二维高档 | VAN | 1.93×10⁻⁷ | 0.639 | 0.506 |
| 二维高档 | MPS-MH，χ=1 | 4.98×10⁻³ | 0.636 | 3.756 |
| 三维中档 | VAN | 1.36×10⁻⁵ | 0.315 | 0.537 |
| 三维中档 | MPS-MH，χ=1 | 5.66×10⁻³ | 0.579 | 1.085 |

**分析。** 二维高档两者耗时接近，VAN 的误差更小。自关联图展示高档均值及样本标准差，成本图展示各次观测与均值。三维每轮沿选定轴遍历全部切片，轮间轮换轴向。二维 MPS 低档 β=0.5、0.6 和中档 β=0.6 的自关联估计分别只剩 1、2、3 个有效种子，不能把能量不变的链视为独立采样。固定网络从自身分布独立抽样的理论自关联时间为 0.5，仍须单独检查模型偏差。二维精确核给出 χ=1 的集体更新为 4.075，慢于局域更新的 1.162。提高到 χ=2 后，提议在这个宽度上达到精确，时间降为 0.500。不同尺寸上的临界慢化仍需单独测量。

[逐次记录](benchmarks/three-questions/study/per-run.csv) · [44 组汇总](benchmarks/three-questions/study/aggregate.csv) · [精确核](benchmarks/three-questions/study/exact-kernel.csv) · [温度与自关联](benchmarks/three-questions/study/sampling-tau.pdf) · [成本与误差](benchmarks/three-questions/study/sampling-cost.pdf) · [二维与三维](benchmarks/three-questions/study/dimensions.pdf)

## 问题二　增加隐藏层或掩码卷积是否总能降低自由能误差？

**设计。** 在同一个 3×3 开边界方格上，比较单层、三层稠密（每位宽度 4）、三层卷积（8 通道、3×3 掩码核）。三个模型分别存储 90、2097、753 个参数，含被掩码遮蔽的权重。对 512 个构型用双精度精确求和，优化每自旋变分差 KL(q‖p)/(9β)。每次训练 600 步，Adam 学习率 0.01。100 毫秒列取各次在该时限内完成的最后一步再平均。时间包括前向、反向和参数更新，排除初始化与诊断。

| β | 结构 | 600 步平均变分差 | 600 步平均耗时（秒） | 100 毫秒平均变分差 |
| --- | --- | ---: | ---: | ---: |
| 0.2 | 单层 | <10⁻¹⁴ | 0.166 | 1.90×10⁻¹⁰ |
| 0.2 | 三层稠密 | 4.67×10⁻⁶ | 0.389 | 3.91×10⁻⁵ |
| 0.2 | 三层卷积 | 5.31×10⁻⁵ | 2.907 | 8.06×10⁻³ |
| 0.4 | 单层 | 1.64×10⁻⁹ | 0.152 | 2.90×10⁻⁶ |
| 0.4 | 三层稠密 | 5.24×10⁻⁶ | 0.348 | 4.34×10⁻⁵ |
| 0.4 | 三层卷积 | 7.37×10⁻⁴ | 3.055 | 5.30×10⁻² |
| 0.6 | 单层 | 8.70×10⁻⁵ | 0.152 | 9.78×10⁻⁴ |
| 0.6 | 三层稠密 | 6.39×10⁻⁶ | 0.353 | 6.24×10⁻⁵ |
| 0.6 | 三层卷积 | 1.75×10⁻³ | 3.042 | 1.08×10⁻¹ |

![三种结构的训练时间与每自旋自由能差](benchmarks/three-questions/architecture-cost.png)

**分析。** 在 β=0.4，100 毫秒内单层约可更新 392 次，三层卷积约 19 次。降温到 β=0.6，三层稠密尽管每步更慢，仍获得更低的变分差。更复杂的条件依赖可能使隐藏层受益，但参数量、优化和深度均有变化。全状态目标不能直接检验有限训练集过拟合，也不能从这组小格点 CPU 实验推断大型 GPU 卷积训练的效果。曲线低于 10⁻¹⁴ 的值按下限绘制。

[训练程序](experiments/architecture_study.py) · [逐步记录](benchmarks/three-questions/architecture/curves.csv) · [均值与标准差](benchmarks/three-questions/architecture-summary.csv) · [矢量图](benchmarks/three-questions/architecture-cost.pdf)

### 有限样本下能否观察到过拟合？

从精确平衡分布有放回抽取 64、512、4096 个构型，较小集合取同一训练序列的前缀。每个温度、种子使用另一个随机流抽取 8192 个独立测试样本，各结构共享数据。训练集和测试集可以出现相同构型。优化全批量每自旋负对数似然（NLL，单位 nat），Adam 学习率 0.01，每次运行固定 600 步，不按测试集选模型。按出现次数合并重复构型，并在对数域计算条件概率。

![有限训练集的损失曲线与总体误差](benchmarks/extended/generalization.png)

**β=0.4，第 600 步的四种子平均结果。** 每格依次为训练和测试 NLL。

| 训练样本 | 单层 | 三层稠密 | 三层卷积 |
| ---: | ---: | ---: | ---: |
| 64 | 0.53689 / 0.60700 | 0.40921 / 1.57275 | 0.42332 / 1.43428 |
| 512 | 0.56368 / 0.57090 | 0.52369 / 0.69195 | 0.53678 / 0.60976 |
| 4096 | 0.56762 / 0.56657 | 0.56321 / 0.57075 | 0.56575 / 0.56840 |

64 个样本时，三层稠密网络从第 50 步到第 600 步，训练损失由 0.51333 降至 0.40921，测试损失却由 0.63154 升至 1.57275。每自旋正向 KL 同期由 0.06458 升至 1.00232，这项总体指标来自精确枚举。每个训练集平均仅覆盖 48 种构型。将样本增至 4096，枚举全部 512 个状态得到的每自旋 KL(p‖q) 从 1.00232 降至 0.00490。这说明训练损失降低可以伴随明显过拟合。

按温度、样本数与种子配对，36 组中单层测试损失均低于两个三层模型。这个结论限于固定终点、未早停的最大似然训练。β=0.4、64 个样本时，第 50 步卷积网络的测试损失为 0.58441，低于单层的 0.60659；第 600 步两者的排序反转。若要选择早停点，应另外划分验证集。它与全状态变分实验的 KL(q‖p) 方向不同，不能把结构排序的变化全归因于样本量。测试损失有抽样波动，少量低于训练损失也可能发生。

[训练代码](experiments/generalization.py) · [864 条检查点记录](benchmarks/extended/heldout.csv) · [各温度及样本量的均值和标准差](benchmarks/extended/generalization-summary.csv)

## 问题三　离散流匹配和扩散模型能否通过联合去噪节省计算？

**设计。** 在 3×3、β=0.4 上，两种方法共享从均匀分布到平衡分布的路径。给定目标构型 X，第 i 位在时间 t 以 (1+t)/2 的概率等于目标位。通过 8×8 行转移矩阵精确收缩，得到单点后验和 12 条边的协方差，并与全枚举核对。比较逐位独立、随机选一条边联合更新、选绝对后验协方差最大的一条边联合更新。并列时按先水平后竖直的行优先顺序选择。这里保留全部行状态。终点分布用 512×512 转移矩阵传播，距离为总变差距离 TV。另计真实生成 512 个样本的墙钟时间，四次取中位数。

| 方法 | 更新 | 步数 | TV | 每自旋能量误差 | 耗时（毫秒） |
| --- | --- | ---: | ---: | ---: | ---: |
| 离散流匹配 | 独立 | 16 | 0.03715 | 0.03612 | 3.55 |
| 离散流匹配 | 随机边 | 16 | 0.03431 | 0.03372 | 16.17 |
| 离散流匹配 | 最大协方差 | 16 | 0.03029 | 0.03123 | 16.46 |
| 离散流匹配 | 独立 | 64 | 0.00884 | 0.00851 | 13.53 |
| 反向扩散 | 独立 | 16 | 0.03972 | 0.03893 | 3.52 |
| 反向扩散 | 随机边 | 16 | 0.03670 | 0.03635 | 16.40 |
| 反向扩散 | 最大协方差 | 16 | 0.03256 | 0.03370 | 16.68 |
| 反向扩散 | 独立 | 64 | 0.00949 | 0.00919 | 13.72 |

![精确后验与神经网络后验的生成误差](benchmarks/three-questions/denoising.png)

**分析。** 最大协方差对应本步独立化误差最大的二位边缘。只走一步时，随机选边的 TV 为 0.50556，低于强相关选边的 0.52748。在其余九个测试步数下，两种生成方法均由强相关选边取得更低的 TV。相同的 16 步下，优先保留强关联改善了 TV，但流匹配绝对磁化均值的误差由 0.01415 略升至 0.01423。两种选边实现都计算全部边的后验。在 17 毫秒预算下，64 步独立更新更快、更准。该结论受当前收缩实现影响。

**学习后验的对照。** 每个种子用精确平衡样本训练一个含两个 64 单元隐藏层的 MLP，两种生成规则共用其预测。采用均方误差、Adam 学习率 0.003、批量 512、3000 步。64 步独立去噪的 TV 均值与样本标准差分别为 0.07349 ± 0.01286、0.07395 ± 0.01290，按同一网络配对后，扩散减流匹配的 TV 差值在四个种子上均为正，均值为 0.000466，样本标准差为 0.000188。精确单点后验对应的 TV 均低于 0.01。下面改用同时预测单点和边的网络，并在同一批次重测基线。

[单点基准](experiments/flow_study.py) · [行收缩与神经网络](experiments/denoise_study.py) · [生成计时](experiments/denoise_timing.py) · [逐次误差](benchmarks/three-questions/paths/paths.csv) · [240 次计时](benchmarks/three-questions/paths/timings.csv) · [汇总](benchmarks/three-questions/denoise-summary.csv) · [矢量图](benchmarks/three-questions/denoising.pdf)


### 用网络预测边相关性能否节省生成时间？

在 β=0.4 的 3×3 方格上重新训练含两个 64 单元隐藏层的 MLP，输出 9 个自旋和 12 个相邻乘积的条件均值。用整体翻转对称化，单点取奇部并限制在 ±(1−10⁻⁷) 内，乘积取偶部。对每条边，乘积均值投影至 [|mᵢ+mⱼ|−1, 1−|mᵢ−mⱼ|] 后减去 mᵢmⱼ，得到满足二位概率非负的协方差。混合方案将单点均值换成精确行收缩结果，并按新边缘重新投影网络协方差。

每个种子训练 3000 步，批量 512，Adam 学习率 0.003，对 21 个输出平均平方误差。独立与联合更新共用同一网络，联合更新选择绝对协方差最大的一条边。误差由全状态转移矩阵计算。另对每个配置按四个种子、每种子五次随机交错计时，报告生成 512 个样本的中位毫秒数，含推理、选边和抽样，不含一次性训练（平均 1.70 秒）。精确法基线同步重测，避免跨批次计时混用。

![流匹配与反向扩散的误差和计算时间](benchmarks/extended/edge-cost.png)

| 16 步方案 | 流匹配 TV | 毫秒 | 反向扩散 TV | 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| 精确独立 | 0.03715 | 2.91 | 0.03972 | 3.00 |
| 精确联合 | 0.03029 | 14.25 | 0.03256 | 14.31 |
| 网络独立 | 0.07034 | 3.74 | 0.07237 | 3.78 |
| 网络联合 | 0.06858 | 5.06 | 0.07057 | 5.10 |
| 精确单点与预测协方差 | 0.03476 | 8.46 | 0.03691 | 8.50 |

**节省时间能否换来更高精度？** 对 16 步流匹配，网络联合比精确联合节省约 64% 推理时间，TV 却增至约 2.26 倍。固定同一 21 输出网络，16 步时独立减联合的 TV 差值在四个种子上均为正，流匹配为 0.00176 ± 0.00085，扩散为 0.00180 ± 0.00087（配对均值 ± 样本标准差）。混合法显著缩小误差，但也改变了协方差投影，无法完全分离两类误差。在 4、16、32、64 步中按中位耗时筛选，17 毫秒内精确独立 64 步仍最优，流匹配和扩散的 TV 分别为 0.00884 和 0.00949。该结果受格点、预测器和硬件限制。

[边预测代码](experiments/edge_study.py) · [训练记录](benchmarks/extended/training.csv) · [精度与计时汇总](benchmarks/extended/edge-summary.csv) · [绘图与核对](experiments/extended_report.py)

## 早期 GPU 基准与原论文复现（2026-12-12 至 12-15）

此批次使用 Linux x86_64、RTX 5090 D v2、Python 3.12.14、PyTorch 2.10.0+cu128 和 Julia 1.11.7。原始训练与采样基于提交 `083962a`。最终汇总时间为北京时间 2026-12-15 07:37。报告附录 D 和下表使用 [完整周期归档](report-data/long/)。

| 实验 | 已完成 | 数据与图表 |
| --- | --- | --- |
| 课程预算实验 | 16/16 组，176 条记录，44 组汇总 | [逐次记录](benchmarks/server-2026-12-12/study/per-run.csv) · [汇总](benchmarks/server-2026-12-12/study/aggregate.csv) · [CPU 与 GPU 对照](benchmarks/server-2026-12-12/comparison.csv) |
| Wu，16×16 周期铁磁 Ising | 40/40 个训练点 | [独立评估](report-data/long/wu_summary.csv) · [精确值与近似](report-data/long/wu_reference.csv) · [PDF](report-data/long/wu.pdf) |
| Chen，8³ EA 自旋玻璃 | 276/276 条双复本链 | [逐链结果](report-data/long/chains.csv) · [跨无序汇总](report-data/long/chen_summary.csv) · [PDF](report-data/long/chen.pdf) |

### 课程实验的 CPU 与 GPU 对照

二维 3×3、β=0.4、高预算下，每自旋自由能平均绝对误差及平均计算耗时如下。每组有四个种子。MPS 耗时包含到达该温度的积分路径。

| 方法 | Windows CPU 误差 | Linux GPU 误差 | CPU 耗时 | GPU 耗时 |
| --- | ---: | ---: | ---: | ---: |
| VAN | 1.93×10⁻⁷ | 1.93×10⁻⁷ | 1.946 s | 1.293 s |
| MPS-MH | 4.98×10⁻³ | 4.46×10⁻³ | 2.701 s | 1.510 s |

两次运行的[精确转移核](benchmarks/server-2026-12-12/study/exact-kernel.csv)各数值最大差异约为 8×10⁻¹⁵，[积分网格](benchmarks/server-2026-12-12/study/integration.csv)数值一致。跨设备的随机样本会变化，以上耗时仅适用于本组硬件和预算。[温度与自关联](benchmarks/server-2026-12-12/study/sampling-tau.pdf) · [计算成本](benchmarks/server-2026-12-12/study/sampling-cost.pdf) · [二维与三维](benchmarks/server-2026-12-12/study/dimensions.pdf)

### 两篇论文图 2(a) 的完整结果

#### Wu 等 · 自由能精度

采用[作者训练脚本](https://github.com/wdphy16/stat-mech-van/blob/e4a9400b17342a78cfc32e70165dd74da2bdfab1/src_ising/reproduce.sh)中的四个网络和十个温度，在 16×16 周期方格上固定种子 42，批量 1000，训练步号 0 至 10000。固定权重后每点独立评估 4000 个样本。下表对十个逆温度等权统计每自旋自由能的绝对相对误差。

| 网络 | 平均误差 | 最大误差 | β=0.4 的误差 |
| --- | ---: | ---: | ---: |
| Conv3 | 0.01253% | 0.07662% | 0.07662% |
| MADE6 | 0.01508% | 0.04250% | 0.04250% |
| MADE3 | 0.02863% | 0.07707% | 0.07707% |
| Conv6 | 0.03810% | 0.16572% | 0.06793% |

**Conv3 在 7 个温度上误差最低，MADE6 的最大误差最小。** β=0.4 时，MADE6 估计为 −2.198566，精确值为 −2.199500，均匀场 NMF 和 Bethe 的误差分别为 3.7665% 和 1.5534%。单种子实验无法确定加深网络的普遍效果。

Conv6 在 β=1.0 的 4000 个评估值完全相同，标准误为零，但相对误差仍为 0.01739%。仅凭自由能估计无法判定构型覆盖是否充分。左图放大 β≥0.38 的区间，右图覆盖全部温度。

![Wu 自由能和相对误差](report-data/long/wu.png)

#### Chen 等 · 去相关轮数与计算成本

8³ 开边界 EA 自旋玻璃共测试 23 组方法与温度组合，每组使用相同的 12 个无序种子（17–28）。M、T1、T2 分别表示 Metropolis、TNMCMC-1 和 TNMCMC-2。前半表给出绝对重叠的积分自关联时间 τ₆，后半表给出逐链计算 τ₆ × 每轮耗时后得到的跨无序均值。横线表示超出 M 的测试范围。

| β | M（轮） | T1（轮） | T2（轮） | M（秒） | T1（秒） | T2（秒） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 506.96 | 274.68 | 25.53 | 0.0246 | 5.1161 | 0.9971 |
| 0.85 | 855.03 | 333.39 | 53.10 | 0.0412 | 6.2981 | 2.0741 |
| 0.90 | 1604.58 | 526.06 | 64.02 | 0.0765 | 9.8838 | 2.4965 |
| 0.95 | 2528.04 | 898.21 | 84.74 | 0.1193 | 17.0219 | 3.3414 |
| 1.00 | 4738.22 | 1108.53 | 105.92 | 0.2227 | 20.6513 | 4.1260 |
| 1.05 | — | 1960.95 | 141.37 | — | 37.3407 | 5.4469 |
| 1.10 | — | 2771.82 | 234.83 | — | 52.9516 | 9.0594 |
| 1.15 | — | 4754.05 | 291.41 | — | 90.7347 | 11.2567 |
| 1.20 | — | 9585.58 | 425.16 | — | 182.7236 | 16.2120 |

**双层更新减少了去相关所需轮数，实际收益取决于每轮成本。** 按温度和无序种子配对，T2 对 M 的 60 对比较中，全部轮数更少、耗时更高。β=1.0 时，M 和 T2 每轮分别耗时 0.0471 和 38.85 毫秒。按组均值计算，T2 的自关联时间约为 M 的 1/44.7，去相关成本却为 M 的 18.5 倍。与 T1 相比，T2 在 108 对中有 107 对轮数更少、106 对成本更低。不同温度复用了无序样本，配对计数仅描述本批实验。

![Chen 自关联时间与计算成本](report-data/long/chen.png)

**Chen 等。** [作者数据](https://github.com/Fermichen99/TNMCMC/tree/2ae02b7a7659c46b39654a787b99f057b5f06bda/figure_data)中图 2(a) 的表列出了每轮耗时，参考自关联时间取自补充图 S7 的 L=8 行。虚线表示参考值，实心点表示本次均值。β=1.0 时，M、T1、T2 的参考自关联时间分别为 43057.45、2475.95、307.41 轮。自关联时间排序一致，但绝对值差距明显。原论文报告的相对局域更新的实际耗时优势在本次共同测试区间内未能重现，硬件和更新细节也有差异。

**统计限制。** T1 在 β=0.80、种子 25 时未得到有限的 τ₁₀，该组 τ₁₀ 均值保留为 NaN。其余 275 条链中，44 条的两种截窗估计相差超过 τ₆ 的 20%。[逐链数据](report-data/long/chains.csv)包含前后半链的绝对重叠均值，[汇总表](report-data/long/chen_summary.csv)中的 `tau6_sem` 为 12 个无序实例的样本标准差除以 √12。

[运行计划](report-data/long/reference.csv)覆盖 23 个方法与温度组合。Metropolis 的 β 为 0.80 至 1.00，TNMCMC-1、TNMCMC-2 为 0.80 至 1.20，间隔 0.05。两种张量更新取 χ=4。原始逐点预算未能完整确认，本次每点取 12 个无序种子（17 至 28），生产链长约为参考 τ 的 100 倍，至少 10000 轮，额外预热 10%。每轮更新两个复本，记录重叠绝对值的积分自关联时间。

[Julia 实现](scripts/papers/engine.jl)改编自 [Fermichen99/TNMCMC](https://github.com/Fermichen99/TNMCMC/tree/2ae02b7a7659c46b39654a787b99f057b5f06bda/src)，保留[原 MIT 许可](scripts/papers/TNMCMC/LICENSE)。[张量收缩代码](scripts/papers/tensor_fixed.jl)以 Julia 数组运算替代 OMEinsum，按同一个提议分布计算原切片与候选切片的对数概率，条件概率设 10⁻¹⁴ 下限再归一化。接受判定使用完整能量差。每轮沿一个轴遍历所有单层或相邻双层窗口，轮换三轴，未加入作者 Simu.jl 的额外局域扫描。这里按论文算法独立复算，更新细节与作者程序有差异。

### 在 Linux 上启动论文批量实验

先完成下文的 CUDA 部署，确保系统有 Bash、flock 和 Julia 1.11.7。Julia 只使用标准库，可通过环境变量 `JULIA_BIN` 指定可执行文件的绝对路径。初始化会创建新目录、生成清单并验证小格点与断点回放。请记下输出的目录名。

```bash
bash scripts/papers/init.sh
```

把下面的目录替换为初始化输出。启动后会占用一张 CUDA GPU 和八个单线程 CPU 进程，可能持续多天。重复执行启动命令会跳过正在运行的队列，异常退出后可从本机可信断点续跑。

```bash
run=results/papers-XXXXXXXX
bash "$run/resume.sh"
bash "$run/status.sh"
tail -f "$run/wu.log"
```

[汇总程序](scripts/papers/report.py)每五分钟从完成的任务生成 CSV、PNG 和 PDF。Wu 每 100 步保存检查点，Chen 保存每条链的状态、随机数状态和有符号重叠轨迹。原始数据与权重保存在本地 `results/`。如需另做课程对照，可在一个新建的运行目录中执行以下命令，独占 GPU 时计时更有可比性。

```bash
uv run --locked python -m experiments.study --device cuda --out "$run/study"
(cd "$run" && ../../.venv/bin/python compare.py)
```


## Linux 一键部署

```bash
git clone https://github.com/faguomarry-ux/Ising.git
cd Ising
bash scripts/deploy.sh auto
```

支持 Linux x86_64。需要 Bash、Git、网络访问；系统上没有 uv 时还需要 curl。脚本可从任意工作目录调用，在仓库内创建 `.venv`，按锁文件安装 Python 与依赖，运行单元测试，再分别启动一次 VAN 训练和一次 EA 自旋玻璃采样。缺少 uv 时从 Astral 官方地址安装固定版本 0.12.19 到项目的 `.tools/uv/`，整个过程使用普通用户权限。部署成功时打印设备及新建的 `results/deploy-smoke/run-*/` 路径。重复部署会复用环境、分开保存各次测试输出。

| 参数 | 设备选择 |
| --- | --- |
| `auto`（默认） | PyTorch 可用 CUDA 时使用 GPU，否则使用 CPU。 |
| `cuda` | 要求 NVIDIA GPU 可用；不可用时退出并提示检查驱动与设备可见性。 |
| `cpu` | 隐藏 GPU，使用 CPU 执行所有测试。Linux 三种模式共享锁定的 cu128 wheel，因此 CPU 模式的首次下载也包含 CUDA 运行库。 |

部署测试预算很小，只检查依赖、设备及计算入口。正式训练单独启动，命令见后文。服务器须先具备与 PyTorch CUDA 12.8 构建兼容的驱动；脚本不会安装系统驱动。Windows x64 使用同一锁文件中的 CPU 构建。

## 重做预算实验

```bash
uv run --locked python -m experiments.study --device cpu --out results/my-study
uv run --locked python -m experiments.study --analyze-only --out results/my-study
```

第一条串行执行实验并完成统计和出图，`--out` 应指向新目录。第二条仅从完整的运行目录重新分析，读取各温度的权重和结果。GPU 上的同一入口接受 `--device cuda`；精确枚举与事后双精度诊断在 CPU 上进行。若更换机器，重新测量耗时。

1. **固定总体和预算。** 采用零外场、开边界、最近邻耦合为 1 的铁磁模型。二维为 3×3 格点，逆温度从 0.1 至 0.6，间隔 0.1。低、中、高三档 VAN 分别训练 400、900、1800 步；每温度以 2048 个独立样本评估。MPS 取键维 1，每档分别预热 8、16、24 轮，生产采样 24、56、112 轮，每次运行八条链。三维为 2×2×2 格点，逆温度至 0.4，使用中档预算。
2. **重复和计时。** 四个基础种子为 101、1009、2027、4099。每个种子轮换预算执行顺序，同一设备上各配置串行运行。VAN 计指定温度训练和评估；MPS 计到目标逆温度的整条热力学积分路径。结果文件保留实际运行时间和实际种子。
3. **用精确基准检验。** 九自旋系统有 512 个构型，可以构造完整转移矩阵、验证详细平衡并求解平稳能量自关联时间。另比较局域单自旋更新（每轮九次有放回尝试）及键维 2 的集体更新。均匀初态和全正初态用于计算预热后的总变差距离；将温度步长从 0.2 逐次减半至 0.025，用精确能量隔离梯形求积误差。
4. **分析误差。** 对每个冻结的 VAN 枚举其自由能，并额外用双精度重新抽样，区分变分误差、蒙特卡洛波动和单精度求值平台。MPS 使用精确网格积分作中间基准。短链出现常数能量轨迹时自关联留空值 NaN；汇总表用 `tau_n` 标出可用于该统计量的重复数。

### 已发布的 CPU 结果

本轮基准使用 AMD Ryzen 5 6600H、Windows x64、Python 3.12.14、PyTorch 2.10.0+cpu，单计算线程。共 16 组配置、176 条方法与温度记录。二维在逆温度 0.4 处，精确能量自关联时间为 VAN 0.500、键维 1 的集体更新 4.075、局域 Metropolis 1.162；键维 2 的集体更新在这个格点已达到 0.500。二维高档预算的平均每自旋自由能绝对误差约为 VAN 1.93×10⁻⁷、MPS 4.98×10⁻³。VAN 这一数值已受到单精度评估影响。尺寸、温度、键维和硬件均限定了结论的适用范围。

| 数据或程序 | 内容 |
| --- | --- |
| [逐次记录](benchmarks/budget-study-v1/per-run.csv) | 每个种子、预算、温度和方法的实测值、精确参考、计时与误差分解 |
| [汇总](benchmarks/budget-study-v1/aggregate.csv) | 44 组均值、样本标准差、有效自关联重复数 |
| [精确转移核](benchmarks/budget-study-v1/exact-kernel.csv) · [积分网格](benchmarks/budget-study-v1/integration.csv) | 键维、局域更新及预热诊断；每个维度的纯求积误差 |
| [温度与自关联](benchmarks/budget-study-v1/sampling-tau.pdf) · [成本与误差](benchmarks/budget-study-v1/sampling-cost.pdf) · [二维与三维](benchmarks/budget-study-v1/dimensions.pdf) | 误差棒为跨种子样本标准差，成本图小点是各次实测记录 |
| [预算与统计代码](experiments/study.py) · [课程对照入口](experiments/run.py) | 批量复跑或按自定义参数运行 |

公开仓库保留源代码、锁文件和小体积汇总，原始轨迹与权重由命令在本机 `results/` 下生成。Wu 等模型的 MIT 许可见 [LICENSE](experiments/wu_models/LICENSE)。

## 原论文复现入口

以下命令从项目根目录运行，兼容 PowerShell 和 Bash。先执行 `uv sync --locked`。本机用 `--device cpu`；在 Linux x86_64 NVIDIA 服务器上同步同一份源代码、`pyproject.toml`、`uv.lock`、`.python-version`，重新执行同步命令，再用 `--device cuda`。Linux CUDA 实测已通过，可用 `uv run --locked python -m unittest discover -v` 验证；此命令会在检测到 CUDA 时额外执行卷积反向传播、截断 SVD 与三轴切片更新。

### Wu 等的二维周期铁磁 Ising 基准

`experiments.reproduce_van` 每次运行一个网络、一个温度和一个种子。四个预设 `made3`、`made6`、`conv3`、`conv6` 对应作者图 2(a) 脚本中的四个模型。复用了作者 MIT 许可的 MADE 与 PixelCNN 类，仅适配包导入和张量设备、类型；版本及许可保存在 `experiments/wu_models/`。完善了跨平台训练入口、有限尺寸周期方格的精确自由能和独立评估。保留原代码的周期能量、零填充因果卷积、全局自旋翻转混合、退火、梯度裁剪和批均值基线。补充材料表 II 给出的 Adam 第二动量为 0.99，作者训练代码使用 0.999；本实现采用代码值并写入配置。[作者的图 2(a) 脚本](https://github.com/wdphy16/stat-mech-van/blob/e4a9400b17342a78cfc32e70165dd74da2bdfab1/src_ising/reproduce.sh) · [补充材料](https://arxiv.org/pdf/1809.10606)

```bash
uv run --locked python -m experiments.reproduce_van --device cpu --model made3 --size 3 --beta 0.4 --batch 24 --max-step 6 --eval-samples 96 --out results/wu-example
uv run --locked python -m experiments.reproduce_van --device cuda --model made3 --size 16 --beta 0.4 --seed 42 --out results/wu-L16-b04
```

第二条使用原脚本的 batch 1000、学习率 0.001、退火率 0.998 及步骤 0 至 10000。遍历原图需要将逆温度从 0.1 至 1.0 每隔 0.1 分别运行四个模型，使用不同输出目录。短测试受退火影响，训练只经过较低的有效逆温度。`result.json` 给出有限环面精确自由能、最终权重在目标温度的独立样本估计、标准误、相对误差及训练期最低 100 步滑动平均。该标准误仅反映固定权重时的抽样误差。`samples.npz` 保存每步的实际逆温度、训练统计量及每个独立评估值。

训练每 100 步及结束时原子替换 `checkpoint.pt`。沿用同一训练配置、种子和输出目录，加入 `--resume` 并增大 `--max-step` 即可续训。跨设备时恢复权重和优化器，以基础种子加恢复步号初始化目标设备的随机流；各运行段的设备与版本记录在 `config.json` 中。同设备 CPU 续训已与连续运行逐项核对。

### Chen 等的三维 EA 自旋玻璃基准

`experiments.reproduce_tn` 实现开边界、独立等概率取 ±1 的最近邻耦合，复现补充材料 Algorithm 2 的 TNMCMC-1 单层更新。固定片外自旋后，从切片底部逐行收缩边界 MPS，用 SVD 保留至多 `--bond-dim` 个奇异值，再从顶部逐行逐自旋抽样。新旧构型共用同一条件概率计算，MH 使用两者实际的对数提议概率。截断后取条件权重的绝对值，并将归一化后的正自旋概率限于 [10⁻¹², 1−10⁻¹²]；这是本实现为维持提议支持集所作的数值处理。每轮遍历同一轴的全部切片，轮间轮换三轴。局域对照每轮随机有放回地尝试翻转 L³ 个单自旋。[作者补充材料，Algorithm 2](https://arxiv.org/pdf/2509.23945)

```bash
uv run --locked python -m experiments.reproduce_tn --device cpu --size 3 --betas 0.8 0.9 --bond-dim 1 --pairs 2 --warmup 4 --sweeps 12 --out results/chen-example
uv run --locked python -m experiments.reproduce_tn --device cuda --size 8 --betas 0.8 0.9 1.0 --bond-dim 4 --pairs 4 --warmup 32 --sweeps 128 --disorder-seed 17 --seed 42 --out results/chen-L8-pilot
```

同一无序样本用于两种方法和每对独立复本。记录 `bonds.npy`、有符号重叠轨迹、每自旋能量、接受率、每对复本的绝对重叠自关联时间及耗时。`tau_times_sweep_s` 是批量运行所有复本时的每轮墙钟时间乘以平均积分自关联时间；比较时固定复本数。常数轨迹的自关联时间记为 NaN。第二条命令是服务器试跑，正式复现需独立无序样本、充分预热、足以估计长相关尾的生产链，并检查窗口敏感性。此 Python 入口覆盖图 2(a) 中的 TNMCMC-1 与局域对照。双层 TNMCMC-2 见文首 Julia 批量实验，平行回火尚未实现。

### 回到课程题一的共同模型

同一有限键维算法已接入开边界铁磁比较入口。以下命令同时运行原有单层 VAN 和键维为 2 的 MPS 提议，两者共用同格点能量与精确基准。省略 `--bond-dim` 仍可复跑前期稠密行转移实验。三维改用 `--dim 3 --size 2`。

```bash
uv run --locked python -m experiments.run --device cpu --size 3 --bond-dim 2 --seed 42 --out results/course-mps-example
```

## Windows 本机 CPU

在项目根目录用 PowerShell 运行。uv 会根据 `.python-version` 创建项目专属的 `.venv`，按 `uv.lock` 安装依赖。

```powershell
uv sync --locked
uv run --locked python -m unittest -v experiments.test_sampling
uv run --locked python -m experiments.run --device cpu --dim 2 --size 3 --seed 42
```

最后一条命令默认扫描五个逆温度，分别训练 VAN 和运行切片采样，将结果写入新的 `results/<时间戳>/`。指定 `--out` 时请给一个新目录，以保留已有结果。以下命令可另建一组三维八自旋测试。

```powershell
uv run --locked python -m experiments.run --dim 3 --size 2 --steps 45 --betas 0.1 0.2 0.3 --warmup 12 --sweeps 64 --seed 42
```

## Linux x86_64 与 NVIDIA GPU

把 `experiments/`、`pyproject.toml`、`uv.lock`、`.python-version` 和本说明复制到服务器的同一个目录。在服务器上重新生成 `.venv`。锁文件按系统选择 PyTorch 2.10.0 的官方构建，Windows x64 使用 CPU，Linux x86_64 使用 CUDA 12.8。服务器需已安装 uv，并具有兼容的 NVIDIA 驱动及 Linux 运行库。本项目核对过 Linux 依赖解析，实机驱动和 GPU 型号需在服务器上确认。[PyTorch 构建列表](https://pytorch.org/get-started/previous-versions/) · [uv 的 PyTorch 配置](https://docs.astral.sh/uv/guides/integration/pytorch/)

```bash
nvidia-smi
uv sync --locked
uv run --locked python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run --locked python -m experiments.run --device cuda --size 3 --betas 0.2 0.4 --steps 10 --warmup 4 --sweeps 16
```

完成小测试后，可在仍有精确基准的 $4\times4$ 系统上增加训练步数、评估样本数和链数。例如：

```bash
uv run --locked python -m experiments.run --device cuda --size 4 \
  --betas 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 \
  --steps 1000 --batch 512 --samples 8192 --chains 32 --warmup 100 --sweeps 500 \
  --seed 42 --out results/linux-L4-seed42
```

显式传入 `--device cuda` 会在 CUDA 不可用时退出。选用 `--method van` 或 `--method tn` 可以单独运行某种方法。所有参数见 `uv run --locked python -m experiments.run --help`。

## 两种方法如何比较

| 实现 | 一次样本或更新的含义 | 自由能的来源 |
| --- | --- | --- |
| VAN（`van.py`） | 单层掩码 Bernoulli 网络按位直接采样，参数固定后各构型独立。训练最小化变分自由能，梯度使用留一基线。 | 在独立评估批次上取 $H+\log q/\beta$ 的均值，再除以自旋数。变分上界适用于总体期望，有限样本估计有波动。 |
| 张量网络切片采样（`tensor_sampler.py`） | 行转移矩阵在对数域收缩。二维一次提议覆盖全格点，三维一轮沿选定轴逐片更新，下一轮轮换轴向。 | 以 `beta=0` 的解析值为起点，对平衡态的每自旋能量作梯形热力学积分。应加密逆温度网格检查积分误差。 |
| 精确枚举（`ising.py`） | 对不超过 16 个自旋的系统枚举全部构型，按能量统计简并度。 | 直接由配分函数计算同尺寸、同边界的精确值。较大系统的精确值与误差字段留空。 |

早期初验使用稠密行转移矩阵精确收缩一个可控的提议分布，默认提议逆温度为目标逆温度的 0.8 倍。`--proposal-scale 1` 恢复条件热浴更新，接受率为 1。宽度上限 8 仅适用于这个稠密版本，行状态数为 $2^L$。上面的 `--bond-dim` 使用目标温度和截断 MPS，原论文 EA 实验则通过独立入口运行。

## 结果、计时和画图

- `config.json` 记录完整参数、设备、软件版本与基础种子。`summary.csv` 每行是一种方法在一个逆温度下的结果，含实际使用的种子。能量和自由能均按每自旋报告。
- `van-*.npz` 保存训练曲线和独立评估样本的能量、自由能估计；同名 `.pt` 保存可用 `map_location` 跨设备加载的模型权重。`tn-*.npz` 保存按“链 × 生产轮次”排列的能量轨迹与各链自关联时间。
- 自关联时间采用从 $1/2$ 起算、在第一个非正相关处截断的估计。VAN 的时间单位为一次独立抽样，切片采样的单位为一轮更新。各链先单独估计再取平均，常数轨迹记作 `nan`。短链只用于检查流程。
- `setup_s` 分别计入模型初始化与训练、切片初始化与预热。`sampling_s` 计入生产采样与结果传回主机。自由能成本 `free_energy_cost_s` 对切片法累加到目标逆温度的整条积分路径。CUDA 计时在阶段边界同步。计时区间排除精确枚举与写盘，首次运行会含运行时初始化开销。

完成“回到课程题一的共同模型”中的示例后，按如下命令出图：

```bash
uv run --locked python -m experiments.plot results/course-mps-example --beta 0.4 --out results/course-mps-example/fig
```

输出 `sampling-tau.pdf` 与 `sampling-cost.pdf`。单次预算在成本图上为每种方法提供一个点。要比较成本与精度，可保持设备、温度网格和格点固定，以几种预算重复运行，然后向画图命令传入多个结果目录。正式比较应独占同一设备，重复多个种子并分析波动。跨预算、跨种子的统计与精确核基准见本文开头的预算实验入口。
