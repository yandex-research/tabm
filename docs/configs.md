# 复现实验配置（冻结）与逐实验结果

实验集合：**E1–E14 共 14 组**（另含 E0 预实验与 E3b 子实验），分两阶段执行。

| 阶段 | 机器 | 配置规模 | 覆盖实验 | 环境 |
| --- | --- | --- | --- | --- |
| CPU | 无 CUDA 笔记本（14 线程） | 缩减骨干（k=8、2×256） | E0、E2、E3、E3b、E4、E5、E6、E7、E8、E9 + 五种子主比较 | `environment.yml` |
| GPU | RTX 4060 Laptop 8 GB | 官方全规模配置（k=32、3×400 等）；E10 复测缩减配置 | E10、E11、E12、E13、E14 | `environment-gpu.yml` |

- 基线代码：`b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`
- 本作业分支：CPU 阶段 `experiment/e2-baselines`；GPU 阶段 `experiment/gpu-fullscale`
- 台账记录的 GPU 提交：`ecea95e85`（E10）、`22f7ab7da`（E11–E14）
- 数据：`data`（来自 `data.tar`，SHA256 `D8038250C20A83F241BAB822C32B71C622C032B8C25559E9AB26CAEAFCA5385D`）
- 运行规模：CPU 81 次训练 run + GPU 165 次训练 run；详细复跑步骤见仓库根目录 `docs/REPRODUCTION.md`

## 1. 主实验冻结配置

```toml
seed = 0
batch_size = 256
patience = 16
n_epochs = -1
gradient_clipping_norm = 1.0
amp = true

[data]
cache = true
path = "data/california"
num_policy = "noisy-quantile"

[optimizer]
type = "AdamW"
lr = 0.0008468726533903873
weight_decay = 0.0

[model]
arch_type = "tabm"
k = 8
share_training_batches = true

[model.backbone]
type = "MLP"
n_blocks = 2
d_block = 256
dropout = 0.1697377329739597
```

相对官方 `results/raw/upstream/tabm-sharetrainingbatches/california/0-evaluation/0.toml` 的差异
（本项目从「批次共享」变体出发，因为主配置已固定 `share_training_batches=true`）：

| 项目 | 原文 | 本项目 | 原因 |
| --- | --- | --- | --- |
| k | 32 | 8 | CPU 预算；E0 预实验显示 k=8→16 精度几乎不变、耗时翻倍 |
| n_blocks | 3 | 2 | 降低 CPU 训练时间 |
| d_block | 352 | 256 | 降低 CPU 训练时间 |
| 其它 | `lr`、`dropout`、`batch_size`、`patience`、`num_policy` | 与原文一致 | 不改动官方调参结果 |

> 注：官方非共享变体 `results/raw/upstream/tabm/california/` 的 `d_block` 是 400、`lr` 与 `dropout` 也不同；
> 本项目没有使用该文件，报告引用数值时以 `tabm-sharetrainingbatches` 一套为准。

## 2. E0 预实验实测结果（单次运行，非正式证据）

| 配置 | 参数量 | epoch | 耗时 | test RMSE |
| --- | --- | --- | --- | --- |
| debug MLP（1×128） | 1,281 | 337 | 24.3 秒 | 0.548722 |
| TabM k=8（主） | 79,944 | 198 | 7 分 18 秒 | 0.474324 |
| TabM k=16（对照） | 92,304 | 181 | 13 分 47 秒 | 0.474932 |

初步判定：TabM k=8 相对普通 MLP 明显降低 RMSE；k 从 8 增到 16 的收益仅 0.0006，且耗时翻倍，因此主实验固定 k=8。

> **E0 是单次运行的预实验**（仅用于跑通流程和确定 k），不进入汇总表、不作为证据；
> 上述判断已由 E2/E3 的 3 种子结果复核（见 §4、§5），k=8 与 k=16 的差距在种子波动内。

## 3. 目录与命令

```text
configs/                 # 13 个冻结配置，均以注释标明来源与缩减项
├── E0-tabm-k8.toml            # 预实验：k=8（单次）
├── E0-tabm-k16.toml           # 预实验：k=16（单次）
├── E3-tabm-<dataset>.toml     # 主方法，dataset ∈ {california, churn, house}
├── E3-tabm-packed-<dataset>.toml
├── E3b-tabm-plr-<dataset>.toml
├── E4-tabm-<dataset>.toml     # dataset ∈ {california, churn}，k 由脚本替换

environment.yml               # CPU 阶段环境（仓库根目录）
environment-gpu.yml           # GPU 阶段环境（conda export，无 prefix 行）
docs/gpu_info.txt             # GPU 驱动 / 显存快照
docs/configs.md               # 本文件

results/raw/runs/           # 运行配置与输出（TOML/日志/report.json/summary.json/DONE 入库，权重与预测排除）
├── E2-baseline/<method>/<dataset>/<seed>.toml + <seed>.log + <seed>/
├── E3/<method>/<dataset>/<seed>.toml + ...
├── E3b/<dataset>/<seed>.toml + ...
├── E4/<dataset>/k=<k>/<seed>.toml + ...
└── gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.toml + <seed>.log + <seed>/report.json

results/raw/                 # 汇总台账
├── E2 … E9、main5/{runs,summary}*.csv
└── gpu/
    ├── e10 … e14/{runs,summary}.csv
    ├── e13/frozen_selection.csv     # E13 事前冻结记录
    ├── gpu_mem_e10.csv、gpu_mem_e11{,b,c}.csv   # 显存采样
    └── e11/deviation.csv
results/figures/              # 图（method_overview、E6、E9、e11）
```

**配置可追溯性**：CPU runner 只替换模板里的 `seed = ...` 一行（E4 另外替换 `k`）；
GPU runner `scripts/run_gpu_matrix.py` 从 CPU 冻结配置（E10/E12）或官方配置
（E11/E13/E14）派生，只叠加矩阵指定的 override。两者都会把**实际使用的 TOML** 写到
`results/raw/runs/.../<seed>.toml` 后再交给 `src/bin/model.py`，因此每条结果都对应
「实际配置 + 日志 + report.json」；提交号同时写入 `results/raw/**/runs.csv` 的 `commit` 列。

```powershell
conda activate tabm
$env:OMP_NUM_THREADS="14"; $env:MKL_NUM_THREADS="14"
# 把 configs 下的模板复制到 results/raw/runs 的对应目录后运行
python src\bin\model.py results\raw\runs\E0-tabm-k8\0.toml --force

# GPU 阶段（conda activate tabm-gpu）
python scripts\run_gpu_matrix.py e11 --seeds 0,1,2 --datasets california,churn,house
```

## 4. 实验矩阵与执行状态（E0–E14 全部执行完毕；统计口径为 E1–E14 共 14 组）

| 实验 | 阶段 | 数据集 | 方法 / 内容 | 种子 | run 数 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| E0 预实验 | CPU | california | TabM k=8 / k=16 + debug MLP | 单次 | 3 | 完成（不计入统计） |
| E1 五种子主比较 | CPU | california、churn、house | MLP、TabM（E2/E3 追加 seed 3/4） | 0–4 | —（含于 E2/E3） | 12/12 完成 |
| E2 基线 | CPU | california、churn、house | MLP（seed 0–4）、MLP†（seed 0–2） | 0–4 / 0–2 | 24 | 24/24 完成 |
| E3 主方法 | CPU | california、churn、house | TabM（seed 0–4）、TabM-packed（seed 0–2） | 0–4 / 0–2 | 24 | 24/24 完成 |
| E3b 解混淆 | CPU | california、churn、house | TabM + 分段线性嵌入 | 0–2 | 9 | 9/9 完成 |
| E4 k 分析 | CPU | california、churn | TabM，k=1/2/4/8/16/32 | 0（探索性） | 12 | 12/12 完成 |
| E5 效率 | CPU | 合成负载（california 形状） | plain / TabM / TabM-packed | 3 次重复 | — | 完成 |
| E6 误差 | CPU | 复用 E2/E3/E3b 预测 | 十分位、校准、配对胜负 | 0–2 | — | 完成 |
| E7 独立实现 | CPU | 合成张量 | 前向等价与参数量闭式 | — | — | 7 项检查全通过 |
| E8 标签噪声 | CPU | california | MLP、TabM，噪声 10%/20% | 0–2 | 12 | 12/12 完成 |
| E9 定位 | CPU | 官方 10 个数据集的报告 | 效应量分布 | — | — | 完成 |
| E10 硬件一致性 | GPU | california、churn、house | FP32 18 + bf16 6 | 0–2 | 24 | 24/24 完成 |
| E11 全规模复现 | GPU | 9 个数据集（`microsoft` 未跑） | MLP、TabM（官方全配置，k=32） | 0–2 | 54 | 54/54 完成 |
| E12 缩减代价 | GPU | california、house | TabM，r0→r3 四级恢复 | 0–2 | 24 | 24/24 完成 |
| E13 等参数量对照 | GPU | california、churn、house | MLP，3 个宽度倍数 | 0–2 | 27 | 27/27 完成 |
| E14 超参敏感性 | GPU | california、churn | TabM，lr × dropout 9 格点 | 0–1 | 36 | 36/36 完成 |

合计 246 次训练 run（CPU 81 + GPU 165）；E5–E7、E9 与图表脚本为只读分析，不训练。
E1 的 12 次即 E2/E3 中追加的 seed 3/4（各 6 次），已包含在 E2/E3 的 24 次内，不重复计数；
E0 的 3 次预实验不进入统计。

下面按**执行顺序**给出各实验的配置、结果与结论：先 CPU 阶段（E2 → E3 → E3b → E4 → E5 →
E6 → E7 → E9 → 五种子 → E8），再 GPU 阶段（E10 → E11 → E12 → E13 → E14），与台账时间一致。
各小节中的数字为原 3 种子（seed 0–2）实测值；E2/E3 现已扩展到 5 种子（seed 0–4），
五种子汇总、逐种子配对差与 bootstrap CI 见 `results/raw/main5/{summary,by_seed,paired}.csv`
（结论方向与 3 种子一致）；E3b/E8 为 3 种子均值；E4 为单种子探索性（见其小节说明）；
GPU 阶段 E10–E13 为 3 种子、E14 为 2 种子。

### E2 基线说明

- `mlp` 与 `mlp-piecewiselinear` 均直接使用官方 tuned 配置
  `results/raw/upstream/<method>/<dataset>/0-evaluation/0.toml`，只替换 `seed`。
- 运行配置生成到 `results/raw/runs/E2-baseline/<method>/<dataset>/<seed>.toml`，
  原始日志与报告保留在同目录；按仓库 `.gitignore` 的例外规则，TOML、日志、
  `report.json`、`summary.json` 与 `DONE` 入库，权重、预测数组与 tfevents 不入库。
- 执行脚本：`scripts/run_e2_baselines.ps1`；执行台账：
  `results/raw/E2/runs.csv`。
- 基线宽度（如 house 的 848、churn 的 752）来自官方调参结果，**不缩减**；
  TabM 主方法因 CPU 预算缩减到 k=8、2×256。该不对称对 TabM 更严格，
  报告需在差异表中说明。

### E2 执行结果（2026-11-10，commit `38f6b0067`）

首轮 18/18 用例成功（`exit_code = 0` 且生成 `DONE`），总墙钟时间约 39 分钟
（09:15~09:54），逐次耗时 14 秒~5 分 25 秒；后续按 E1 为 MLP 追加 seed 3/4（6 次），
台账最终为 24 run。台账 `results/raw/E2/runs.csv`，
汇总 `results/raw/E2/summary.csv`，原始日志在
`results/raw/runs/E2-baseline/<method>/<dataset>/<seed>.log`（按 `.gitignore` 例外规则入库）。

| 方法 | california RMSE | churn Accuracy | house RMSE |
| --- | --- | --- | --- |
| MLP | 0.4968 ± 0.0084 | 0.8520 ± 0.0036 | 31005 ± 143 |
| MLP† | 0.4522 ± 0.0038 | 0.8600 ± 0.0018 | 30912 ± 299 |

说明：

- `report.json` 的 `metrics.test.score` 为「越大越好」口径，回归任务取其相反数，
  上表已还原为正的 RMSE。
- house 的 RMSE 在原始目标量纲上（约 3.1×10⁴），不与 california 的 0.45 直接可比。
- 3 个种子的波动很小（分类 ≤ 0.004，回归 ≤ 1%），说明固定划分下基线已收敛，
  后续 TabM 的差异需要超过该波动才可判定为真实提升。

### E3 执行结果（2026-11-10，commit `51ecb5954`）

首轮 18/18 用例成功，墙钟 10:16~11:24（约 68 分钟）；后续按 E1 为 TabM 追加 seed 3/4
（6 次），台账最终为 24 run。配置见本目录
`E3-<method>-<dataset>.toml`：TabM 取官方 `tabm-sharetrainingbatches/<dataset>`
的调参结果，只缩减 `k=8`、`2×256`；TabM-packed 与之一一对应，仅 `arch_type` 不同。
台账 `results/raw/E3/runs.csv`，跨实验汇总 `results/raw/comparison.csv`。

| 数据集 | MLP | MLP† | TabM | TabM-packed |
| --- | --- | --- | --- | --- |
| california RMSE | 0.4968 ± 0.0084 | **0.4522 ± 0.0038** | 0.4711 ± 0.0046 | 0.4881 ± 0.0023 |
| churn Accuracy | 0.8520 ± 0.0036 | **0.8600 ± 0.0018** | 0.8587 ± 0.0018 | 0.8570 ± 0.0023 |
| house RMSE | 31005 ± 143 | 30912 ± 299 | 30798 ± 388 | **30720 ± 272** |

参数量（3 个种子一致）：TabM 79,944（california）/ 84,112（churn）/ 82,056（house）；
TabM-packed 546,824 / 565,264 / 563,208，即 **TabM 少 6.5~6.8 倍参数**。

按预先写死的判据：

- **C1（TabM 优于 MLP）支持**：逐种子配对差为 california +0.0257、
  churn +0.0067、house +207.6（RMSE 更低），三个数据集、三个种子方向一致，
  且均大于种子波动。
- **C2（权重共享更省参数）部分支持**：参数量优势巨大且稳定；性能上
  california +0.0170、churn +0.0017 优于 packed，house 差 −77（落在 ±272~388
  的种子波动内），符合「性能持平但参数更少」。**但 CPU 墙钟未体现优势**
  （california TabM 664~946 秒 vs packed 236~394 秒），原因是两者早停点不同
  （best_step 9,516 vs 5,460），不能据此否定论文的效率结论，需 E5 用固定
  epoch 数的专门计时再判定。
- **C4（单独弱、集体强）支持**：集成预测在三个数据集上均优于最好单头
  （california −0.4711 vs −0.4749；churn 0.8587 vs 0.8568；house −30,798 vs −31,986）。

必须声明的限制：

1. 本实验的 TabM 不带分段线性数值嵌入，而 MLP† 带。因此 **MLP† 在 california
   明显优于 TabM（0.4522 vs 0.4711）**，churn 基本持平。C1 只在
   「TabM vs 纯 MLP」意义上成立；与 MLP† 的比较受嵌入差异混淆，需补
   `tabm-piecewiselinear` 条件后才能判断「提升是否来自集成」。
2. house 的目标量纲为原始值，RMSE 不可与 california 直接比较，跨数据集只比较相对差。
3. TabM 的骨干与 k 被缩减，绝对数值不可与论文 Figure 3 逐点对齐，只做同协议内部比较。

### E3b 执行结果：嵌入混淆检验（2026-11-10，commit `a2e0758c2`）

9/9 成功，墙钟 12:01~12:30（约 29 分钟）。配置 `E3b-tabm-plr-<dataset>.toml`
来自官方 `tabm-sharetrainingbatches-piecewiselinear/<dataset>`，同样只缩
`k=8`、`2×256`，保留官方 `lr / dropout / d_embedding / n_bins`。

| 数据集 | MLP | MLP† | TabM | TabM-packed | **TabM+嵌入** |
| --- | --- | --- | --- | --- | --- |
| california RMSE | 0.4968 | 0.4522 | 0.4711 | 0.4881 | **0.4419 ± 0.0008** |
| churn Accuracy | 0.8520 | 0.8600 | 0.8587 | 0.8570 | **0.8628 ± 0.0018** |
| house RMSE | 31005 | 30912 | 30798 | **30720** | 31304 ± 168 |

逐种子配对差（TabM+嵌入 减 对照）：

| 对照 | california | churn | house |
| --- | --- | --- | --- |
| MLP† | +0.0103（3/3 正） | +0.0028（3/3 正） | −392（3/3 负） |
| TabM（无嵌入） | +0.0291（3/3 正） | +0.0042（3/3 正） | −506（3/3 负） |
| TabM-packed | +0.0462 | +0.0058 | −583 |

结论：

- **california / churn：嵌入混淆解除**。控制嵌入后 TabM 仍显著优于 MLP†，
  且「嵌入」与「集成」的收益近似可加（california：MLP→MLP† +0.0446，
  再加集成 +0.0103），说明 C1 不是特征工程的假象。
- **house：反向结果，必须如实报告**。该数据集的官方嵌入配置是 `n_bins=2`、
  `dropout=0.365`、`lr=4.3×10⁻³`，原本为 4×608 骨干调参，套到 2×256 后
  在 3 个种子上都变差（−392 ~ −583），best_step 也明显下降。这属于
  **配置对骨干规模的敏感性**，不能解释为「集成无效」。
  换言之，该行检验的是「官方超参 + 缩减骨干」这一组合的效果，**不能把变差单独
  归因于分段线性嵌入模块**；要分离嵌入本身的效应，需在 2×256 上重调
  `n_bins / dropout / lr`。本作业未做这轮重调，作为限制写入报告。
- 参数量：TabM+嵌入 146k~148k，仍比 MLP†（california 578k）少 3.9 倍、
  比 TabM-packed（547k）少 3.7 倍，参数效率结论不变。

### E4 执行结果：集成规模 k 分析（2026-11-11，commit `bba1e5a02`）

12/12 成功，10:43–10:59（churn），california k=32 从 21:45 跨夜跑到 10:43（**约 12 小时 39 分钟**）。配置
`E4-tabm-<dataset>.toml` 固定除 k 外的所有超参，以隔离集成规模效应；seed=0。

> **单种子探索性实验**：为控制总耗时，E4 每个 (数据集, k) 只跑 seed=0。因此下表是
> 「固定种子下的趋势」，用于确定 k 的取舍区间，**不构成 k 趋势的统计证据**（E3 只
> 提供了 k=8 的 3 种子水平，没有 k 的跨种子重复）。报告引用时必须标注「seed=0，
> 探索性」，且不能写成稳定规律。

| 数据集 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
| --- | --- | --- | --- | --- | --- | --- |
| california RMSE | 0.48813 | 0.47898 | 0.47730 | 0.47432 | 0.47493 | **0.47190** |
| california params | 69,129 | 70,674 | 73,764 | 79,944 | 92,304 | 117,024 |
| california 墙钟 | 50 s | 2:45 | 6:48 | 7:37 | 17:19 | **12:39:29** |
| churn Accuracy | 0.85100 | 0.85900 | **0.85950** | 0.85700 | 0.85700 | 0.85950 |
| churn params | 71,442 | 73,252 | 76,872 | 84,112 | 98,592 | 127,552 |
| churn 墙钟 | 8 s | 30 s | 44 s | 2:15 | 3:49 | 7:44 |

**结论（C3 部分支持；以下均为 seed=0 的探索性观察）**：

- california 上 k=1 → k=8 的 RMSE 改善是主要部分（−0.0138），k=8 → k=32 只再降 0.0024，
  且 k=16 比 k=8 反而略微变差（+0.0006）。收益递减的形态明显，据此把 k=8 作为本机
  CPU 预算下的截断点；但「收益递减」目前只有单种子支持。
- churn 上 k=1 → k=2 直接跳 0.008，k=2 之后就已经很平（波动 ≤ 0.0025），k=4 达到 0.8595 后
  不再改善。分类任务上集成规模的饱和更快（同样仅 seed=0）。
- 参数量增长近似线性（k 每翻倍，参数量增 ~12k），**墙钟在 california 上呈超线性**：
  k=16 约 17 min，k=32 约 12.7 h（**45× 变慢**，best_step 同为 9412）。这是 CPU 无 GPU 并行时
  `share_training_batches=true` 的已知代价，不影响结论。
- 同一配置 k=8 下，E4 跑出 california RMSE 0.47432，与 E3 seed=0 的 0.474324 基本一致，
  说明流程是确定性的。

### E5 执行结果：效率分解（2026-11-11）

`runs.csv` 里的墙钟把「每步成本」和「早停留下的步数」混在一起，因此另用一个
固定步数的微基准把两者分开：`scripts/benchmark_efficiency.py`，同一份
california 形状的合成负载（8 特征、16,512 行、batch 256、14 线程、dropout=0）。

> **适用范围**：这是**合成负载的固定步数微基准**，只用于比较同一形状下的相对
> 计算成本；它不等于任何数据集上的真实训练总耗时（不含早停步数差异），也不能
> 外推到论文的 GPU 环境。报告只能引用「同批次内的比值」，不能引用绝对秒数。

| 架构 | 参数量 | 每步 ms | 每 epoch 秒 | 推理（千样本/秒） |
| --- | --- | --- | --- | --- |
| plain | 68,353 | 9.12（5.01–10.49） | 0.59 | 528 |
| tabm-mini k=8 | 70,216 | 17.31 | 1.12 | 104 |
| **tabm k=8** | **79,944** | **28.82** | **1.86** | **65** |
| tabm-packed k=8 | 546,824 | 20.11 | 1.30 | 89 |

表中为 3 次重复的中位数。**绝对耗时会随机器的频率/负载漂移**（连跑两批之间 tabm 从
19.05 ms 漂到 28.82 ms），因此只解读同一批次内的比值：TabM/packed 每步 1.43×
（三次分别 1.52 / 1.41 / 1.43），推理 1.36×（1.36 / 1.36 / 1.37），方向稳定。
原始数据见 `results/raw/E5/benchmark.csv` 与 `repeat1..3.csv`。

结论（**必须如实写入报告**）：

- **参数效率成立**：TabM 比 packed 少 6.8 倍参数，这是 C2 的核心。
- **计算效率不成立**：本机 CPU 上 TabM 每步比 packed 慢约 1.43 倍、推理慢约 1.36 倍。
  两者都要为 8 个子模型付出数倍于 plain 的算力，共享权重省的是内存与 I/O 而不是 FLOPs；
  packed 用 grouped linear，TabM 用 broadcast 的 `(B,K,D)` 张量，在无 GPU、无 AMP 的 CPU 上后者更吃亏。
- 因此本项目**不主张**论文 Figure 4 的「更快」结论，只主张「同性能下少 6.8 倍参数」，
  并把时间差异归因于环境（CPU、AMP 关闭、批次共享）写入差异表。

### E6 执行结果：误差分析（2026-11-11）

不重新训练，直接读取 E2/E3/E3b 已保存的 `predictions.npz` 与官方测试标签，
脚本 `scripts/analyze_errors.py`（3 种子，表中为均值，标准差为总体标准差）。

| 数据集 | 方法 | 主指标 | bias | 最差 1% MAE | ECE |
| --- | --- | --- | --- | --- | --- |
| california | mlp | 0.4968 | −0.006 | 2.284 | — |
| california | mlp† | 0.4522 | +0.009 | 2.106 | — |
| california | tabm | 0.4711 | +0.010 | 2.182 | — |
| california | tabm-packed | 0.4881 | +0.003 | 2.265 | — |
| california | tabm+嵌入 | **0.4419** | +0.019 | **2.104** | — |
| churn | mlp | 0.8520 | — | — | 0.0376 |
| churn | mlp† | 0.8600 | — | — | 0.0413 |
| churn | tabm | 0.8587 | — | — | 0.0227 |
| churn | tabm-packed | 0.8570 | — | — | 0.0221 |
| churn | tabm+嵌入 | **0.8628** | — | — | **0.0176** |
| house | mlp | 31005 | −1072 | 205,738 | — |
| house | mlp† | 30912 | +5 | 207,173 | — |
| house | tabm | 30798 | −749 | 206,303 | — |
| house | tabm-packed | **30720** | −1288 | 205,880 | — |

**四点发现（可直接写入报告的「深入分析」）**：

1. **误差随目标幅度增长，相对误差反而下降**。按目标值等样本分十分位（每档 413 / 456 条），
   california 的 MAE 从 0.223 升到 0.638，house 从 6,835 升到 55,688；
   但相对误差是**递减**的：house 第 1 档 47%、第 5 档 26%、第 10 档 31%。
   即高价样本的绝对误差大，模型对它们的相对刻画并不更差；RMSE 主要由最高一档贡献。
   注意 house 的低价档含大量相同取值，故分位按样本秩切分而不是按分位点切分。
2. **house 存在系统性低估**：所有方法的 bias 都为负（−749 ~ −1,288），MLP 最严重。
   这个偏差在只看 RMSE 时被掩盖，是「模型对高价样本欠拟合」的直接证据。
3. **逐样本胜负不等于平均提升**。california 上 TabM 只在 53.7% 的测试样本上优于 MLP，
   但 MSE 比是 1.11（MLP 误差平方和大 11%）；两者误差相关 0.96。
   即 TabM 的收益是**全局小幅改善**，不是「修好某一类难样本」。
   反过来，TabM 输给 MLP† 的样本占 55%，而 MLP† 的优势集中在尾部（最差 1% MAE 2.11 vs 2.18）——
   嵌入的价值主要体现在极端样本上。
4. **集成显著改善概率校准**：churn 的 ECE 从 MLP 的 0.0376 降到 TabM 的 0.0227、
   TabM+嵌入的 0.0176（降幅约 40%~53%），而准确率只差 0.7 个百分点。
   校准表显示 MLP 在 0.2~0.45 区间系统性低估（预测 0.24 而实际发生率 0.31），
   这类偏差会直接影响风控/营销场景的阈值决策，是「集成为什么有用」的一个独立证据。

数据：`results/raw/E6/summary.csv`、`summary_by_seed.csv`、`error_by_decile.csv`、
`calibration.csv`、`pairwise_vs_tabm.csv`。

图（`scripts/plot_e6.py`，只读上述 CSV，matplotlib 3.10.9，200 dpi）：

| 文件 | 内容 | 说明 |
| --- | --- | --- |
| `results/figures/E6/error_by_decile.png` | california / house 的十分位 MAE | house 用对数纵轴 |
| `results/figures/E6/calibration_churn.png` | churn 可靠性图（图例含 ECE） | 对角线为完美校准 |
| `results/figures/E6/params_vs_error.png` | california 参数量 vs RMSE | 横轴对数，含嵌入版 |

### E7 执行结果：独立实现核验（2026-11-11）

`scripts/verify_implementation.py` 用**手写的适配器层**重写 TabM（不导入任何集成层代码），
把官方权重逐层拷入后做三项数值核验；同一逻辑也进了 `tests/test_independent_implementation.py`。

| 检查 | 官方 | 独立实现 | 最大绝对差 | 判定 |
| --- | --- | --- | --- | --- |
| 前向等价 k=1 | 0.13840523 | 0.13840523 | 0.000e+00 | 通过 |
| 前向等价 k=2 | 0.11097854 | 0.11097854 | 0.000e+00 | 通过 |
| 前向等价 k=4 | 0.16245495 | 0.16245495 | 0.000e+00 | 通过 |
| 前向等价 k=8 | 0.11377308 | 0.11377308 | 0.000e+00 | 通过 |
| 参数量公式 k=1 | 438 | 438（公式与枚举一致） | 0 | 通过 |
| 参数量公式 k=8 | 1,152 | 1,152（公式与枚举一致） | 0 | 通过 |
| k=1 退化为 MLP | 0.11170638 | 0.11170638 | 0.000e+00 | 通过 |

手写实现逐层计算

```text
y[b, i, :] = ((x[b, :] * r[i]) @ W.T) * s[i] + bias[i]
```

参数量闭式（`n_blocks` 层、隐层宽 `D`、输入 `F`、输出 `d_out`）：

```text
params = [F*D + k*(F + 2D)] + (n_blocks - 1)*[D*D + k*(D + 2D)] + k*(D + d_out)
```

结论：**差异为 0（不是"小于容差"，而是逐位相同）**，说明我们对 TabM 的理解与官方实现一致，
E2~E6 的所有结论建立在被独立核验过的机制之上，而不是"照抄仓库跑一遍"。
k=1 在把 `r,s` 置 1、`bias` 置为共享偏置后与普通 MLP 输出完全相同，验证了论文「不改变网络结构即可获得集成」的说法。

### E9 执行结果：官方背景分布定位（2026-11-11）

`scripts/locate_effect_size.py` 读取仓库自带的官方 `report.json`，用**先定义后比较**的效应量
定位我们的结果：

- 回归：相对误差下降 `(mlp - tabm) / mlp`（越大越好）；
- 分类：准确率之差 `tabm - mlp`（百分点）。

官方分布（本地仓库自带的 10 个数据集，`0-evaluation/0`，A100 + 完整配置）：

| 任务 | 数据集数 | 中位数 | 范围 | 为负的数据集 |
| --- | --- | --- | --- | --- |
| 回归 | 5 | +4.20% | +0.64% ~ +10.33% | 0 |
| 分类 | 5 | +0.74pp | +0.21pp ~ +2.16pp | 0 |

**10/10 个数据集上 TabM 都优于 MLP**，与本项目 3/3 的方向完全一致。

我们的位置（3 种子均值）：

| 数据集 | 我们的效应量 | 官方同数据集 | 在官方分布中的百分位 |
| --- | --- | --- | --- |
| california | +5.18% | +10.33% | 60% |
| churn | +0.67pp | +0.45pp | 40% |
| house | +0.67% | +4.20% | 20% |

解读：

1. **方向稳健**：官方 10/10、本项目 3/3、E3b 的 3 个种子全部同向，C1 的定性结论不依赖单次运行。
2. **幅度受预算削减影响，且衰减不均匀**。california 只有官方的约一半（k 32→8、3×400→2×256）；
   house 掉到 20 百分位——官方 TabM 在 house 上是 29,876，我们是 30,798，
   而我们的 MLP（31,005）反而略好于官方（31,187），一升一降压缩了效应量。
3. **churn 反而超过官方**（0.67pp vs 0.45pp）：我们的 TabM 与其持平（0.8587 vs 0.8585），
   差距来自我们的 MLP 略弱（0.8520 vs 0.8540），这个量级在种子标准差（0.0036）之内，
   **不应解释为「我们的方法更强」**，只能说明分类任务的效应量本身很小。
4. 因此报告中的规范表述是「**方向一致、幅度处于官方分布的中低区间，与预算削减相符**」，
   而不是「复现了论文的全部效应量」。数据包解压后有 77 个数据集目录，本项目只使用其中 10 个，不能声称覆盖论文的 46 个。

图：`results/figures/E9_effect_size_distribution.png`（灰点为官方 10 个数据集，红色倒三角为我们的 3 个结果）。
表：`results/raw/E9/official_effects.csv`、`results/raw/E9/our_position.csv`。

> 官方 `results/raw/upstream/` 下的配置与结果未修改；本目录只存放可提交的复现配置，原始输出在
> `results/raw/runs/`（run 配置、日志、report/summary、DONE 已入库；权重、预测数组与
> tfevents 由全局 `.gitignore` 规则排除）。

### E1 五种子主比较（E2/E3 追加 seed 3/4，2026-11-12）

动机：原 E2/E3 只有 3 种子；把主比较升到 5 种子以加固 C1 的统计支撑。
新增 12 个 run（commit `fcfa91680`），运行器 `scripts/run_extensions.py`（可中断续跑），
台账追加进 `results/raw/E2/runs.csv`、`results/raw/E3/runs.csv`。

五种子汇总（`results/raw/main5/summary.csv`，advantage = TabM 相对 MLP 的配对差均值，
CI 为 10000 次 bootstrap 95% 区间）：

| 数据集 | 指标 | MLP (mean ± sd) | TabM (mean ± sd) | advantage (95% CI) | TabM 胜出种子 |
| --- | --- | --- | --- | --- | --- |
| california | RMSE ↓ | 0.4941 ± 0.0072 | 0.4699 ± 0.0061 | +0.0242 [0.0203, 0.0283] | 5/5 |
| churn | Accuracy ↑ | 0.8515 ± 0.0029 | 0.8589 ± 0.0014 | +0.0074 [0.0057, 0.0094] | 5/5 |
| house | RMSE ↓ | 31059 ± 127 | 30774 ± 310 | +285.6 [101.5, 469.7] | 5/5 |

结论：C1 在 5 种子下完全成立——三个数据集 15/15 种子同向，三个配对差 CI 均不包含 0。

### E8 训练标签噪声（california，2026-11-12）

**预注册判据（跑之前写定，见 `scripts/run_extensions.py` 头注释）**：若「TabM 在 10%
噪声下 test RMSE 均值低于干净基线，且 3 个种子里至少 2 个与干净基线同向变化」，
则记「TabM 对标签噪声不更敏感」。噪声只加在训练标签上（验证/测试保持干净）：
回归为标准化后高斯噪声 σ=level，实现见 `src/lib/data.py::apply_train_label_noise`；
噪声种子 = 训练种子 + 1000003，独立 PCG64 流，不污染训练随机态
（`tests/test_label_noise.py` 6 用例覆盖）。

结果（`results/raw/E8/summary.csv`，3 种子均值）：

| 噪声 | MLP RMSE | TabM RMSE | MLP 相对干净 | TabM 相对干净 |
| --- | --- | --- | --- | --- |
| 0（干净） | 0.4968 | 0.4711 | — | — |
| 10% | 0.4948 | 0.4703 | −0.0020 | −0.0008 |
| 20% | 0.5037 | 0.4776 | +0.0069 | +0.0065 |

结论（诚实口径）：

1. **10% 噪声**：判据字面满足（TabM 均值更低，2/3 种子同向），但差异仅 ~0.0008，
   远小于种子标准差（±0.004–0.005），且 MLP 也同样「变好」（−0.0020）。
   **规范表述为「10% 噪声下未观察到有意义的差异，证据不足」**，不得解读为
   「噪声改善了性能」。
2. **20% 噪声**（无预注册判据，探索性）：MLP 与 TabM 退化幅度相当（+0.0069 vs
   +0.0065），**TabM 对标签噪声没有特殊的鲁棒性优势**；但 TabM 的优势在两个噪声
   水平下都保持，bootstrap CI 均不含 0（`results/raw/E8/summary.csv`）。
3. 因此本实验对 C1 是**中性偏正**：鲁棒性不是 TabM 优势的来源，优势在噪声下依然存在。

---

## GPU 阶段（E10–E14，2026-11-13～14）

| 项目 | 值 |
| --- | --- |
| 设备 | NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB），AMD Ryzen 7 8845H |
| 环境 | conda `tabm-gpu`：Python 3.10.22、torch 2.3.1+cu121、numpy 1.26.4、scikit-learn 1.7.2、scipy 1.15.3、pandas 2.3.3 |
| 环境快照 | `environment-gpu.yml`、`gpu_info.txt` |
| 分支 / 提交 | `experiment/gpu-fullscale`；`ecea95e85`（E10，24 run）、`22f7ab7da`（E11–E14，141 run） |
| 运行器 | `scripts/run_gpu_matrix.py`（`e10`–`e14` / `all`，支持 `--seeds`、`--datasets`、`--dry-run`） |
| 台账 | `results/raw/gpu/<matrix>/{runs,summary}.csv` |
| 逐 run 输出 | `results/raw/runs/gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.{toml,log}` + `<seed>/report.json` |

`tag` 命名：E10 为 `fp32`/`bf16`；E11 为 `full`；E12 为 `r0`~`r3`；E13 为宽度倍数
（如 `w2.5`）；E14 为 `lr1_dr0.21` 形式。

> E11 使用官方 `results/raw/upstream/tabm/<dataset>/0-evaluation/0.toml`（`share=false`、k=32、3×400、
> 带 weight_decay），与 CPU 阶段的 `tabm-sharetrainingbatches`（`share=true`、3×352）
> **不是同一变体**，跨阶段数值不可直接比较。`all --dry-run` 展开为 171 run
> （E11 含 `microsoft` 的 60 run）；实际运行 E11 时 `microsoft` 未跑，故为 54 run。

### E10 执行结果：硬件一致性与 bf16（2026-11-13，commit `ecea95e85`）

| 项目 | 值 |
| --- | --- |
| 矩阵 | FP32 18（3 数据集 × 2 方法 × 3 种子）+ bf16 6（california × 2 方法 × 3 种子）= 24 |
| 配置 | MLP 用官方 `results/raw/upstream/mlp/<dataset>/0-evaluation/0.toml`，仅把 `amp` 改为 `false`；TabM 用 `E3-tabm-<dataset>.toml`，同样只改 `amp` |
| 结果 | **24/24 成功**；合计 932.4 s，单 run 平均 38.9 s、最长 70.5 s（california TabM bf16 seed 0） |
| 显存 | 采样 99 点（每 15 s），峰值 1322 MiB，中位数 692 MiB |
| 产物 | `results/raw/gpu/e10/{runs,summary}.csv`、`results/raw/gpu/gpu_mem_e10.csv`、`results/raw/gpu/e10_runner.log` |

与 CPU 台账逐种子配对的种子均值（`score` 越大越好）：

| 数据集 | 方法 | CPU 均值 | GPU 均值 | GPU 标准差 | 相对差 |
| --- | --- | --- | --- | --- | --- |
| california | MLP | −0.4968 | −0.4925 | 0.0051 | 0.86% |
| california | TabM | −0.4711 | −0.4733 | 0.0044 | 0.48% |
| churn | MLP | 0.8520 | 0.8593 | 0.0023 | 0.86% |
| churn | TabM | 0.8587 | 0.8582 | 0.0008 | 0.06% |
| house | MLP | −31005 | −31256 | 484 | 0.81% |
| house | TabM | −30798 | −30548 | 359 | 0.81% |

判定：种子均值相对差 0.06%~0.86%，单种子最大 2.57%（california TabM seed 1）；
bf16 与 FP32 的 6 组差值中 4 组 ≤1.5%，最大 2.60%。california 与 house 的
「TabM 优于 MLP」方向不变；churn 的 seed 1/2 出现符号翻转，但幅度（0.0025 / 0.0015）
小于 CPU 端该差值的种子标准差（0.0019），属噪声量级。**CPU 与 GPU 的 1% 级差异不能
归因为单一因素**（浮点路径、cuDNN 算法、库版本均可能参与），本阶段不做因果归因。

### E11 执行结果：官方全规模复现（2026-11-13，commit `22f7ab7da`）

配置直接取官方 `results/raw/upstream/{mlp,tabm}/<dataset>/0-evaluation/0.toml`，保留 `amp = true` 与完整
结构（TabM 为 k=32、`share=false`）。9 个数据集 × 2 方法 × 3 种子 = 54 run，全部 `ok`。

| 数据集 | 方法 | 官方值 | GPU 三种子均值（sd） | 相对官方 | CPU 缩减均值 | GPU 与 CPU 相对差 |
| --- | --- | --- | --- | --- | --- | --- |
| adult | MLP | 0.855353 | 0.854329 (0.0011) | 0.12% | — | — |
| adult | TabM | 0.857503 | 0.856786 (0.0005) | 0.08% | — | — |
| black-friday | MLP | −0.695186 | −0.695254 (0.0004) | 0.01% | — | — |
| black-friday | TabM | −0.686259 | −0.686634 (0.0005) | 0.05% | — | — |
| california | MLP | −0.492681 | −0.494717 (0.0051) | 0.41% | −0.496781 | 0.42% |
| california | TabM | −0.441786 | −0.442241 (0.0008) | 0.10% | −0.471069 | 6.12% |
| churn | MLP | 0.854000 | 0.856833 (0.0025) | 0.33% | 0.852000 | 0.57% |
| churn | TabM | 0.858500 | 0.859667 (0.0003) | 0.14% | 0.858667 | 0.12% |
| covtype2 | MLP | 0.964063 | 0.961214 (0.0020) | 0.30% | — | — |
| covtype2 | TabM | 0.974218 | 0.973965 (0.0001) | 0.03% | — | — |
| diamond | MLP | −0.137776 | −0.140527 (0.0014) | **2.00%** | — | — |
| diamond | TabM | −0.129329 | −0.131169 (0.0012) | **1.42%** | — | — |
| higgs-small | MLP | 0.719837 | 0.720704 (0.0017) | 0.12% | — | — |
| higgs-small | TabM | 0.741458 | 0.740524 (0.0013) | 0.13% | — | — |
| house | MLP | −31187.35 | −31060.81 (447.8) | 0.41% | −31005.46 | 0.18% |
| house | TabM | −29876.04 | −30039.30 (221.8) | 0.55% | −30797.89 | 2.46% |
| otto | MLP | 0.819813 | 0.819462 (0.0015) | 0.04% | — | — |
| otto | TabM | 0.827246 | 0.827354 (0.0019) | 0.01% | — | — |

判定与要点：

- **16/18 组相对官方值 ≤0.55%**，管线、数据与官方实现的一致性得到支持。diamond 两行为
  1.42% 与 2.00%，但该数据集 RMSE 量级 0.13，2.00% 约等于 0.0028，小于该组种子标准差
  （0.0014）与 E10 单种子最大差异（2.57%）。
- **方法排序 9/9 一致**：「MLP 得分 − TabM 得分」在 9 个数据集上全部为负（adult −0.0025、
  black-friday −0.0086、california −0.0525、churn −0.0028、covtype2 −0.0128、diamond −0.0094、
  higgs-small −0.0198、house −1021.5、otto −0.0079）。
- **同配置同种子可复现**：california MLP 的 3 个 GPU 值与 E10 的 bf16 组逐值相同。
- **缩减代价可见**：TabM 的 GPU 全配置与 CPU 缩减值相差 6.12%（california）、2.46%（house），
  属配置规模差异，由 E12 分级量化，不是复现失败。
- 耗时：54 run 合计 40,730 s（11.3 h），平均 754 s，最长 14,999 s（covtype2 TabM）。
  显存峰值 7868 MiB，`covtype2` 之后基本贴近 8 GB 上限，未 OOM。
- **`microsoft` 未跑**：官方配置 TabM k=32、5×544、batch 1024、约 1.1M 行 × 137 特征；
  按 covtype2 吞吐外推单 run 约 12~14 h、6 run 约 3 天，显存几乎必然超过 8 GB。
  因此 E11 覆盖 **9/10 个数据集**，该决定需在差异表与台账中如实列出。

### E12 执行结果：缩减代价拆解（2026-11-14，commit `22f7ab7da`）

california / house × 4 级 × 3 种子 = 24 run，全部 `ok`，合计约 30 min。四级定义：

| 级 | 起点 / 相对上一级的改动 | california 参数量 | house 参数量 |
| --- | --- | --- | --- |
| r0 | CPU 冻结配置 `E3-tabm-<dataset>.toml`（k=8、2×256、`share=true`） | 79,944 | 82,056 |
| r1 | 仅 `k` 8→32 | 117,024 | 119,328 |
| r2 | 再恢复官方 backbone 层数与宽度（california 3×400、house 5×784），仍 `share=true`，沿用 CPU 冻结的 lr/dropout/weight_decay | 438,688 | 2,848,032 |
| r3 | 官方配置 `results/raw/upstream/tabm/<dataset>/0-evaluation/0.toml`：`share=false`，换用官方 lr/dropout/weight_decay | 438,688 | 2,848,032 |

三种子均值（`score`，括号内为标准差）与逐级增量：

| 数据集 | r0 | r1 | r2 | r3 | r0→r3 累计 |
| --- | --- | --- | --- | --- | --- |
| california | −0.471641 (0.0049) | −0.468742 (0.0068) | −0.453582 (0.0046) | −0.442241 (0.0008) | +0.029400（6.2%） |
| house | −31071.7 (130.5) | −30515.9 (145.2) | −30074.4 (67.6) | −30039.3 (221.8) | +1032.4（3.3%） |

判定：

- **r3 与 E11 的 `full` 逐值相同**（california、house 各 3 种子，6/6），说明配置恢复链终点
  与 E11 使用的官方配置完全对齐。
- r0→r3 在两个数据集、3 个种子上全部改善；方向稳定。
- r1→r2（恢复官方层数与宽度）是方向最稳定的一级（6/6 种子改善；california +0.0152、
  house +441.5）。
- **方向不稳的两级需如实记录**：california 的 r0→r1 均值 +0.0029 但仅 1/3 种子改善，
  增量小于种子标准差（0.0049/0.0068）；house 的 r2→r3 均值 +35.1 小于两级标准差
  （67.6/221.8），且仅 1/3 种子改善。不得写成「r1 优于 r0」或「r3 优于 r2」。
- **不能按级归因**：每级同时改动 k、层宽、权重共享与优化器，r2 还把参数规模提高
  5.5 倍（california）与 34.7 倍（house），只能描述配置变化与结果的关联。

### E13 执行结果：等参数量 MLP 对照（2026-11-14，commit `22f7ab7da`）

3 数据集 × 3 候选宽度 × 3 种子 = 27 run，全部 `ok`，合计约 14 min。选定规则在任何测试
指标产生前冻结：按参数量公式离线计算三个候选，取与官方 TabM 参数量最接近的一组，把选定
tag、参数比与匹配区间写入 `results/raw/gpu/e13/frozen_selection.csv`（2026-11-14 17:41:15，
commit `22f7ab7da`）。

| 数据集 | tag | d_block | 冻结参数比 | 实测参数量 | 选定 |
| --- | --- | --- | --- | --- | --- |
| california | w2 | 416 | 0.4049 | 177,633 | |
| california | w2.5 | 520 | 0.6294 | 276,121 | |
| california | **w3** | 624 | 0.9032 | 396,241 | **是** |
| churn | w0.22 | 165 | 0.7217 | 140,087 | |
| churn | **w0.26** | 196 | 1.0138 | 196,786 | **是** |
| churn | w0.3 | 226 | 1.3436 | 260,806 | |
| house | w1.5 | 1272 | 0.5766 | 1,642,153 | |
| house | **w2** | 1696 | 1.0213 | 2,908,641 | **是** |
| house | w2.5 | 2120 | 1.5922 | 4,534,681 | |

9 组实测参数量与冻结阶段的公式预测完全一致，参数比得到实测确认。选定组与基线对照
（基线取自 E11，同平台、同种子数）：

| 数据集 | 选定组 | 官方 MLP | 官方 TabM | TabM − 等参数 MLP |
| --- | --- | --- | --- | --- |
| california | −0.502751 (0.0033) | −0.494717 (0.0051) | −0.442241 (0.0008) | −0.060510 |
| churn | 0.857500 (0.0022) | 0.856833 (0.0025) | 0.859667 (0.0003) | +0.002167 |
| house | −30900.4 (292.1) | −31060.8 (447.8) | −30039.3 (221.8) | +861.1 |

判定：

- **参数对齐后 TabM 仍更好，且 9/9（3 数据集 × 3 种子）方向一致**：california 差 0.0605
  （约等参 MLP RMSE 的 12%）、house 861（2.8%）、churn 0.0022（0.25 个百分点）。
- churn 的绝对差距虽小，但 TabM 种子标准差仅 0.0003，差距约为其 7 倍；只支持方向一致，
  不宜表述为「显著」。
- **改变 MLP 宽度不能复制 TabM 的优势**：california 加宽后比官方 MLP 差 0.0080（3/3 种子），
  churn 调窄后高 0.0007（2/3 种子），house 加宽后高 160（2/3 种子），方向不一致。
- 三个候选的均值跨度（约 0.0042 / 0.0035 / 290）与种子标准差同量级；选定组恰好是三者中
  均值最好的，但这是**事后观察**，不能反过来当作冻结规则的依据。
- 限制：california 的参数比 0.9032 贴近 0.9 下沿，是三个候选中最不理想的一次匹配；
  E13 只覆盖 3 个数据集与固定三档宽度，不得事后扩大候选范围。

### E14 执行结果：超参敏感性（2026-11-14，commit `22f7ab7da`）

california / churn × 9 格点 × 2 种子 = 36 run，全部 `ok`，合计约 40 min。网格为
lr ×{0.5, 1, 2}（相对官方 lr）与 dropout ×{0.10, 官方值, 0.30}；官方 dropout 为
california 0.2077（标签 `dr0.21`）、churn 0.0（`dr0.00`）。

| 排名 | california 格点 | 测试分 | 验证分 | churn 格点 | 测试分 | 验证分 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | lr2_dr0.30 | −0.441436 | −0.449238 | lr2_dr0.10 | 0.862250 | 0.871563 |
| 2 | lr0.5_dr0.30 | −0.441925 | −0.446707 | lr0.5_dr0.00 | 0.861250 | 0.871875 |
| 3 | lr2_dr0.21 | −0.442053 | −0.447944 | lr0.5_dr0.30 | 0.861000 | 0.870938 |
| 4 | **lr1_dr0.21（官方）** | −0.442687 | −0.444602（验证第 1） | lr2_dr0.00 | 0.861000 | 0.870313 |
| 5 | lr0.5_dr0.21 | −0.442829 | −0.445686 | lr0.5_dr0.10 | 0.860500 | 0.873125（验证第 1） |
| 6 | lr1_dr0.30 | −0.444038 | −0.448275 | lr1_dr0.10 | 0.860500 | 0.872188 |
| 7 | lr2_dr0.10 | −0.444638 | −0.446136 | lr2_dr0.30 | 0.860250 | 0.870625 |
| 8 | lr1_dr0.10 | −0.446195 | −0.447968 | **lr1_dr0.00（官方）** | 0.859500 | 0.871875 |
| 9 | lr0.5_dr0.10 | −0.446855 | −0.448153 | lr1_dr0.30 | 0.858750 | 0.870000 |

判定：

- 官方格点与 E11 逐值一致（california `lr1_dr0.21`、churn `lr1_dr0.00`，4/4），说明叠加
  网格没有改动基线配置。
- **影响量级与种子噪声同阶**：测试极差 california 0.005419（约 RMSE 的 1.2%）、churn 0.0035
  （0.35 个百分点），对应种子波动约 0.0033 / 0.0022。
- **排序不可复现**：验证集最优格点在测试集上分别为 california 第 4、churn 第 5；val 与 test
  前三名重合 0/3 与 1/3；按 val 选点的测试损失 0.001251 / 0.00175；两种子的格点排序一致率
  63.9% / 44.4%（后者低于 50%）。
- california 的 `dr0.10` 三格全部落在后三名，说明低于官方 dropout 会拖累表现；churn 上方向
  不一致，不能推广为规律。
- 结论口径：E14 只支持「超参能在噪声量级上移动指标、当前预算下无法稳定选出最优格点」，
  不支持替换官方配置或据此做调参声明；结论不外推到其余 7 个数据集。
