# PG-MS-LR-LPO

**Physics-Guided Multi-Scale Low-Rank Latent PDE Operator**

物理引导的多尺度低秩潜空间 PDE 神经算子。项目目标是用数据拟合与物理约束联合学习，处理 Burgers、advection、diffusion-reaction 以及二维不可压缩 Navier–Stokes 等算子学习任务。

> **当前结论（2026-12-20）**：在高黏度 Burgers（ν=0.1）上，PG 的 PDE 残差低于参数匹配 FNO，但测试相对 L2 仍高于 FNO。当前仓库不宣称 PG 已全面超过 FNO。

## 方法概览

```text
u0(x)
  -> CNN / context encoder
  -> manifold-aware low-rank latent representation
  -> LatentPDE temporal evolution
  -> multi-scale skip connections
  -> low-rank grid decoder
  -> physics-guided spectral / transport correction
  -> optional lightweight PDE refiner
  -> u(x,t)
```

核心设计：

- 在潜空间中进行时间推进，降低全分辨率 PDE 演化成本；
- 用多尺度 skip 保留高频和边界信息；
- 使用物理引导的输出修正分支降低 PDE residual；
- 逐帧动态频域门控根据预测频谱、缺陷和扩散系数进行修正；
- 支持冻结主干后只训练轻量物理头，便于参数和训练成本控制。

## 最新高黏度 Burgers 实验

数据：PDEBench Burgers 本地缓存，ν=0.1，测试集 1,000 条；指标为逐样本相对 L2 与共享 PDE residual RMS，均值 ± 三个种子样本标准差。

| 模型 | 测试相对 L2 ↓ | PDE residual RMS ↓ |
|---|---:|---:|
| PG 逐帧门控 | 0.00753267 ± 0.00000942 | 0.733760 ± 0.000124 |
| PG 频率感知逐帧门控 | **0.00751489 ± 0.00001530** | **0.733409 ± 0.000044** |
| 参数匹配 FNO，首帧固定 | **0.00656254 ± 0.00024388** | 0.845658 ± 0.001282 |

最新频率感知版本在局部门控器中加入归一化频率坐标，仅增加 8 个修正参数。随后使用低学习率继续训练，并以开发集平台判据早停。结果表明继续同类微调已基本进入平台：L2 仍落后 FNO，但 PDE residual 明显低于 FNO。

注意：PG 的三个种子共享冻结主干，只改变轻量 readout；它们不是三次独立端到端训练。FNO 使用三个独立 checkpoint。测试集不用于 checkpoint 选择；数据缓存和上游权重未随仓库公开，因此这些数值是本地实验记录，不代表干净环境下即可直接复现。

[测试集对比图](analysis_plots_clean/modeaware_burgers_test_comparison.png) · [汇总数据](analysis_plots_clean/modeaware_burgers_test_summary.json) · [绘图脚本](analysis_plots_clean/make_modeaware_burgers_figure.py)

最新训练脚本：

- `code/modeaware_001.py`：频率感知门控结构；
- `code/modeaware_002.py`：继续微调；
- `code/modeaware_003.py`：低学习率平台验证；
- `code/gate_continue_003.py`、`code/gate_continue_004.py`：逐帧门控平台验证。

对应实验目录：`experiments/burgers_multiviscosity/modeaware_001/`、`modeaware_002/`、`modeaware_003/`。

## 双黏度 Burgers 阶段性结果

这是另一组本地实验，用已知黏度选择轻量修正头。部署参数约 502k，结果仅用于记录当前研究方向，不替代上面的最新单黏度平台结论。

| 模型 | 低黏度 L2 | 高黏度 L2 | 等权 L2 ↓ | 等权 PDE residual ↓ |
|---|---:|---:|---:|---:|
| Conditional FNO | 0.029273 | 0.006410 | 0.017842 | 0.770023 |
| 首帧固定 FNO | 0.029021 | 0.006107 | 0.017564 | 0.769514 |
| 双修正头 PG | **0.016990** | 0.013863 | **0.015427** | **0.605764** |

PG 的优势主要来自低黏度；高黏度 L2 仍落后 FNO。该实验不是独立测试集或同预算端到端公平比较。

## 其他已记录结果

仓库还包含以下实验记录与审计材料：

- PDEBench 2D diffusion-reaction：PG-Lite、参数匹配 FNO、DeepONet 对比；
- PDEBench 2D incompressible NS：速度误差与散度约束审计；
- 1D advection 参数反演与不同 β 泛化；
- PG 与 PINO、FNO、DeepONet 的对比；
- 轻量 PDE refiner、PINN 权重扫描和物理 residual 分析；
- 训练动画与 Web 端三维物理动态可视化。

这些历史结果保留在 `docs/`、`analysis_plots_clean/` 和 `experiments/` 中，具体实验应以对应 JSON、审计文档和脚本为准，不能把不同数据协议下的结果直接合并成单一排行榜。

## 复现说明

仓库中的公开代码依赖本地数据缓存和 checkpoint。安装依赖：

```powershell
& code/.venv/Scripts/python.exe -m pip install -r code/requirements.txt
```

部分训练脚本还需要 CUDA 版 PyTorch。典型本地评估命令：

```powershell
# 运行最新频率感知门控的测试评估
& code/.venv/Scripts/python.exe code/modeaware_eval_001.py

# 重新生成最新对比图
& code/.venv/Scripts/python.exe analysis_plots_clean/make_modeaware_burgers_figure.py
```

这些命令需要已有数据缓存和上游模型权重；新环境缺少这些文件时会失败，不应把仓库安装成功误认为实验已经复现。

## 文档与项目材料

- [技术报告](docs/TECHNICAL_REPORT.md)
- [实验审计与补充结果](docs/EXPERIMENT_AUDIT_20261127.md)
- [复现实验协议](docs/REPRODUCIBILITY.md)
- [多维 PDE 扩展](docs/MULTIDIMENSIONAL_PDE.md)
- [LaTeX 论文骨架](paper/main.tex)
- [PDF 技术报告](output/pdf/PG-MS-LR-LPO-Technical-Report.pdf)

## 代表性图表

![PG-MS-LR-LPO architecture](analysis_plots_clean/architecture_diagram.png)

![Cross-PDE performance](analysis_plots_clean/performance_comparison.png)

![PINN weight sweep](analysis_plots_clean/pinn_weight_sweep.png)

![Latest Burgers comparison](analysis_plots_clean/modeaware_burgers_test_comparison.png)

## 结果边界

当前最可靠的表述是：**PG-MS-LR-LPO 在部分任务和物理残差指标上具有优势，并且可以通过轻量物理修正保持较低参数开销；在当前高黏度 Burgers 测试中，FNO 的预测 L2 仍更低。** 后续若要声称全面优于 FNO，需要统一数据、训练预算、参数量、随机种子、独立测试集和统计检验后重新验证。
