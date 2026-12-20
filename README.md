# Ising 模型的采样效率、网络结构与联合去噪

[课程报告 PDF](document.pdf) · [实验复现指南](REPRODUCE.md) · [图表与数据索引](report-data/阅读说明.md) · [LaTeX 源文件](document.tex)

在 8³ 自旋玻璃上，逆温度 β = 1 时，局域 Metropolis 更新需要约 4738 轮才能达到一个积分自关联时间，双层张量网络更新只需 106 轮。把每轮耗时算进去，前者约用 0.22 秒，后者却要 4.13 秒。

这组结果来自对 Chen 等人实验的复算。项目还复现了 Wu 等人的变分自回归网络（VAN），并在可以枚举全部构型的小格点上比较采样、训练和生成误差。小格点的好处是能直接算出目标分布，检查一条链或一批测试样本给出的判断是否可靠。

## 从结果找到代码

| 实验 | 观察 | 实现与记录 |
| --- | --- | --- |
| VAN 与张量网络采样 | 二维整格提议的键维从 1 增到 2 时，β = 0.4 下能量自关联时间从 4.075 降至 0.500 轮。 | [采样](experiments/study.py) · [精确转移核](benchmarks/three-questions/study/exact-kernel.csv) |
| 网络深度与过拟合 | 只给 64 个训练构型时，三层网络可以一边降低训练损失，一边偏离真实分布。 | [全状态训练](experiments/architecture_study.py) · [有限样本训练](experiments/generalization.py) · [逐次记录](benchmarks/extended/heldout.csv) |
| 联合去噪 | 固定 16 步，联合更新能略微降低误差。按 17 毫秒筛选时，精确逐位更新 64 步更准。 | [概率传播](experiments/denoise_study.py) · [相关性预测](experiments/edge_study.py) · [误差与耗时](benchmarks/extended/edge-summary.csv) |
| 原论文复算 | 16×16 周期方格的 40 个训练点中，39 个自由能相对误差低于 0.1%。自旋玻璃实验覆盖 12 组无序、276 条链。 | [批量脚本](scripts/papers/) · [自由能](report-data/long/wu_summary.csv) · [逐链记录](report-data/long/chains.csv) |

表中时间来自同一批次的服务器实测。开头的耗时取逐链计算的自关联时间与每轮耗时之积，再对无序实例求平均。去噪计时只包含每批 512 个构型的生成过程。

## 核对归档结果

在仓库根目录用 Python 3.12 运行以下命令。脚本只读 CSV，使用标准库，无需 GPU 或模型权重。

```bash
python -X utf8 report-data/check_results.py
```

## 运行一次小格点实验

安装 uv 后执行以下命令。示例在 CPU 上比较 3×3 方格的采样方法，输出写入 `results/example`。

```bash
uv sync --locked
uv run --locked python -m unittest discover -v
uv run --locked python -m experiments.run --device cpu --size 3 --bond-dim 2 --seed 42 --out results/example
```

完整实验使用不同的预算和随机种子。Linux 批量运行、扩展实验、Julia 环境及断点续跑见[复现指南](REPRODUCE.md)。[附录 E](report-data/code-appendix.tex)列出服务器配置和核心代码。

## 代码来源

VAN 的 [MADE 与 PixelCNN](experiments/wu_models/) 沿用 [Wu 等人的实现](https://github.com/wdphy16/stat-mech-van)，Julia 采样程序改编自 [Fermichen99/TNMCMC](https://github.com/Fermichen99/TNMCMC)。两处均保留原作者的 MIT 许可，见 [VAN](experiments/wu_models/LICENSE) 和 [TNMCMC](scripts/papers/TNMCMC/LICENSE)。
