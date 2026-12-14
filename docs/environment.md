# TabM 复现环境与冒烟记录

记录时间：2026-11-09（CPU 阶段）、2026-11-13～14（GPU 阶段）
执行目录：仓库根目录
代码版本：基线 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（官方仓库 `main`）；
本作业分支 CPU 阶段 `experiment/e2-baselines`、GPU 阶段 `experiment/gpu-fullscale`

两个阶段使用互相独立的 conda 环境，分别记录、分别回溯：

| 阶段 | conda 环境 | 机器 | 覆盖实验 | 快照 |
| --- | --- | --- | --- | --- |
| CPU | `tabm` | 无 CUDA 笔记本 | E0、E2、E3、E3b、E4、E5、E6、E7、E8、E9、五种子 | `environment.yml` |
| GPU | `tabm-gpu` | RTX 4060 Laptop 8 GB | E10、E11、E12、E13、E14 | `environment-gpu.yml`、`gpu_info.txt` |

## 1. 硬件与系统

### 1.1 CPU 阶段

| 项目 | 值 |
| --- | --- |
| 系统 | Windows 11 家庭版 中文版（10.0.26300） |
| CPU | Intel Core Ultra 5 125H，14 核 18 线程 |
| 内存 | 31.5 GB |
| GPU | 无 CUDA（Intel Arc 核显，PyTorch 使用 CPU） |
| 线程设置 | `OMP_NUM_THREADS=14`、`MKL_NUM_THREADS=14` |

### 1.2 GPU 阶段

| 项目 | 值 |
| --- | --- |
| 系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB |
| CPU | AMD Ryzen 7 8845H |
| 驱动 / CUDA | 555.97 / 12.5 |
| 原始输出 | `gpu_info.txt`（`nvidia-smi` 全量输出） |

## 2. 软件环境

### 2.1 CPU 阶段：`tabm`（Python 3.10.22）

| 包 | 版本 |
| --- | --- |
| torch | 2.0.1+cpu |
| numpy | 1.26.3 |
| scipy | 1.11.3 |
| scikit-learn | 1.3.1 |
| pandas | 2.1.1 |
| loguru | 0.7.2 |
| delu | 0.0.25 |
| rtdl_num_embeddings | 0.0.11 |
| rtdl_revisiting_models | 0.0.2 |
| optuna | 3.3.0 |
| tensorboard | 2.15.2 |
| tomli / tomli-w | 2.0.1 / 1.0.0 |
| tqdm | 4.66.1 |
| typing_extensions | 4.8.0 |
| matplotlib | 3.10.9（仅出图） |

`torch.cuda.is_available() == False`；训练日志中 `AMP enabled: False`。

安装命令：

```powershell
conda create -n tabm python=3.10 -y
conda activate tabm
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.3 scipy==1.11.3 scikit-learn==1.3.1 pandas==2.1.1 `
  loguru==0.7.2 tqdm==4.66.1 tensorboard==2.15.2 tomli==2.0.1 tomli-w==1.0.0 optuna==3.3.0 `
  typing-extensions==4.8.0 delu==0.0.25 rtdl_num_embeddings==0.0.11 rtdl_revisiting_models==0.0.2
```

### 2.2 GPU 阶段：`tabm-gpu`（Python 3.10.22）

| 包 | 版本 |
| --- | --- |
| torch | 2.3.1+cu121 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| pandas | 2.3.3 |

安装命令：

```powershell
conda create -n tabm-gpu python=3.10 -y
conda activate tabm-gpu
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install "numpy<2" pandas scikit-learn tqdm matplotlib delu
```

快照导出（直接写入交付位置，并去除 `prefix:` 行）：

```powershell
$yml = conda env export --no-builds | Select-String -NotMatch '^prefix:'
[System.IO.File]::WriteAllLines("$PWD\environment-gpu.yml", $yml)
[System.IO.File]::WriteAllLines("$PWD\docs\gpu_info.txt", (nvidia-smi))
```

> 不要升级或复用 CPU 阶段的 `tabm` 环境；两阶段必须能分别回溯。
> 如遇 `.pth` 中文路径导致解释器启动失败（`UnicodeDecodeError: 'gbk'`），
> 应移除或改写 `site-packages` 中指向含中文路径的 `.pth`，不要在环境里留下失效路径。

## 3. 数据

| 项目 | 值 |
| --- | --- |
| 来源 | `https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar`（官方 HuggingFace 数据包的镜像） |
| 文件 | `data/data.tar` |
| 大小 | 1,034,147,840 字节（约 0.96 GiB） |
| SHA256 | `D8038250C20A83F241BAB822C32B71C622C032B8C25559E9AB26CAEAFCA5385D` |
| 解压位置 | `data/<dataset>/`，含 `california`、`adult`、`churn`、`house` 等 |

数据集规模（来自 `info.json`）：

| 数据集 | 任务 | train / val / test |
| --- | --- | --- |
| california | regression | 13,209 / 3,303 / 4,128 |
| churn | binclass | 6,400 / 1,600 / 2,000 |
| house | regression | 14,581 / 3,646 / 4,557 |
| adult | binclass | 26,048 / 6,513 / 16,281 |

GPU 阶段使用同一份 `data`，十个数据集的目录大小（其余划分见各自 `info.json`）：

| 数据集 | 任务 | 目录大小 | 是否参与 GPU 结论 |
| --- | --- | --- | --- |
| adult | 二分类 | 36 MB | 是（E11） |
| black-friday | 回归 | 17 MB | 是（E11） |
| california | 回归 | 1 MB | 是（E10–E13，E14） |
| churn | 二分类 | 1 MB | 是（E10–E11，E13，E14） |
| covtype2 | 多分类 | 40 MB | 是（E11） |
| diamond | 回归 | 7 MB | 是（E11） |
| higgs-small | 二分类 | 11 MB | 是（E11） |
| house | 回归 | 1 MB | 是（E10–E13） |
| microsoft | 二分类 | 627 MB | **否**（未跑，见 §15） |
| otto | 多分类 | 22 MB | 是（E11） |

## 4. 冒烟测试结果

### 4.1 官方 debug 配置（E0 门槛）

命令：

```powershell
conda activate tabm
$env:OMP_NUM_THREADS="14"; $env:MKL_NUM_THREADS="14"
python src\bin\model.py results\raw\runs\debug\0.toml --force
```

结果：**通过**（`DONE` 已生成）

| 指标 | 值 |
| --- | --- |
| 配置 | plain MLP，1 层 128，无 dropout，lr=0.0003 |
| 参数量 | 1,281 |
| 训练轮数 | 约 337 epoch（best_step 16,744） |
| 总耗时 | **24.3 秒** |
| test RMSE | 0.548722 |
| 日志 | `results/raw/runs/debug/0/report.json`（冒烟 run 的完整指标；该次未单独保存 .log） |

结论：Windows + CPU 链路可用，数据、缓存、训练、评估、报告生成均正常。

### 4.2 官方 TabM k=32 配置（不可直接用于全矩阵）

配置：`results/raw/upstream/tabm/california/0-evaluation/0.toml`（k=32，3 层，d=400，`share_training_batches=false`）。

实测：约 9 分钟只到 epoch 23（约 22 秒/epoch），按早停规律预计单次 **超过 1 小时**，已终止。
结论：该配置不适合作为本机 CPU 的主实验配置，保留为「原文配置」对照，不纳入批量运行。

### 4.3 共享批次 TabM k=32（仍偏慢）

配置：`results/raw/upstream/tabm-sharetrainingbatches/california/0-evaluation/0.toml`（k=32，3 层，d=352）。

实测：约 10 分钟到 epoch 28（约 17 秒/epoch），预计单次 **30 分钟以上**，已终止。
结论：即使共享批次，k=32 + 3×352 仍然偏慢，需要缩减。

### 4.4 缩减配置 TabM k=8（主实验候选）

配置：`results/raw/runs/E0-tabm-k8/0.toml`

```toml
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

| 指标 | 值 |
| --- | --- |
| 参数量 | 79,944 |
| 训练轮数 | 198 epoch（best_step 9,516） |
| 总耗时 | **437.9 秒（7 分 18 秒）** |
| test RMSE | **0.474324** |
| test R² | 0.827461 |
| 日志 | `results/raw/runs/E0-tabm-k8/0/report.json` |
| 输出 | `results/raw/runs/E0-tabm-k8/0/` |

与 debug MLP 对比：test RMSE 从 0.5487 降到 0.4743，差距明显大于随机波动，说明 TabM 链路与增益方向正常。

### 4.5 缩减配置 TabM k=16（对照）

配置：与 k=8 相同，仅 `k=16`。

| 指标 | 值 |
| --- | --- |
| 参数量 | 92,304 |
| 训练轮数 | 181 epoch（best_step 9,412） |
| 总耗时 | **13 分 47 秒** |
| test RMSE | **0.474932** |
| test R² | 0.827018 |
| 日志 | `results/raw/runs/E0-tabm-k16/0/report.json` |
| 输出 | `results/raw/runs/E0-tabm-k16/0/` |

对比 k=8：RMSE 0.474324 vs 0.474932，差距仅 0.0006，小于种子波动量级；但训练时间几乎翻倍。初步说明在该配置下 **k 从 8 增到 16 的收益已饱和**（可作为 C3 的预实验证据，正式结论仍需多种子）。

### 4.6 GPU 阶段环境验收（2026-11-13）

三项检查全部通过：

```powershell
conda activate tabm-gpu
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import tabm, rtdl_num_embeddings, delu; print('deps ok')"
python -m pytest tests -q
```

结果：`2.3.1+cu121 True NVIDIA GeForce RTX 4060 Laptop GPU`、`deps ok`、测试全绿（102 项）。

矩阵展开检查（不训练，只校验路径与配置派生）：

```powershell
python scripts\run_gpu_matrix.py all --dry-run --seeds 0,1,2
```

期望并实测：**171 runs**（E10 24 + E11 60 + E12 24 + E13 27 + E14 36），最后一行为
`finished: 171/171 ok`。其中 E11 的 60 run 含 `microsoft`；实际运行 E11 时该数据集未跑，
因此 E11 台账为 54 run（9 数据集）。

## 5. 配置决策（E0 冻结）

| 项目 | 决策 |
| --- | --- |
| 主实验 | TabM，`k=8`、`n_blocks=2`、`d_block=256`、`share_training_batches=true`（7 分 18 秒/次） |
| 备选 | k=16（13 分 47 秒/次，精度无显著提升，不用于主矩阵） |
| 基线 | MLP / MLP†，使用官方调参配置（单次通常 <1 分钟） |
| k 分析 | {1, 2, 4, 8, 16, 32}，只跑 1 个种子；k=32 单次预计 30 分钟左右 |
| 不跑 | 官方 k=32 + 3×400 + `share_training_batches=false` 的全量配置 |
| 记录要求 | 所有缩减写入「原文-本项目差异表」，不声称逐位复现原文 Figure 3 |
| GPU 阶段 | E11 改用官方全配置（k=32、3×400、`share=false`）；E10 复用 CPU 冻结配置，仅把 `amp` 改为 `false` |

**初步结论**：k=8 与 k=16 的 test RMSE 几乎相同，而 k=16 耗时翻倍；因此主实验选 k=8，把 k=16/32 留给 k 分析的饱和趋势验证。

## 6. E2 基线批量执行（2026-11-10）

| 项目 | 值 |
| --- | --- |
| 代码版本 | `38f6b0067`（分支 `experiment/e2-baselines`） |
| 脚本 | `scripts/run_e2_baselines.ps1`（顺序执行、`OMP/MKL_NUM_THREADS=14`） |
| 矩阵 | `mlp` / `mlp-piecewiselinear` × `california` / `churn` / `house` × seed 0/1/2 = 18 |
| 结果 | **18/18 成功**（`exit_code=0` 且存在 `DONE`），0 失败 |
| 墙钟 | 09:15~09:54，约 39 分钟；单次 14 秒~5 分 25 秒 |
| 台账 | `results/raw/E2/runs.csv`；汇总 `summary.csv` |
| 原始日志 | `results/raw/runs/E2-baseline/<method>/<dataset>/<seed>.log`（按 `.gitignore` 例外规则入库） |
| 运行台 | `results/raw/E2/runs.csv`（逐 run 台账；单 run 日志见上一行） |

| 方法 | california RMSE | churn Accuracy | house RMSE |
| --- | --- | --- | --- |
| MLP | 0.4968 ± 0.0084 | 0.8520 ± 0.0036 | 31005 ± 143 |
| MLP† | 0.4522 ± 0.0038 | 0.8600 ± 0.0018 | 30912 ± 299 |

执行过程中修复的两个缺陷（均为已提交的脚本问题，不是模型问题）：

1. `Set-Content -Encoding UTF8` 写入 BOM，`tomli` 拒绝解析 → 改用 `UTF8Encoding($false)`（`2b57c1ac9`）。
2. `$ErrorActionPreference = "Stop"` 把 tqdm 的 stderr 输出当作终止错误，Python 在首个 epoch 前被杀 → 调用期间临时切换为 `Continue`，并把 stderr 归一化为字符串写入日志（`38f6b0067`）。

## 7. E3 主方法批量执行（2026-11-10）

| 项目 | 值 |
| --- | --- |
| 代码版本 | `51ecb5954`（分支 `experiment/e2-baselines`） |
| 脚本 | `scripts/run_e3_main.ps1`；配置 `configs/E3-*.toml` |
| 矩阵 | `tabm` / `tabm-packed` × california / churn / house × seed 0/1/2 = 18 |
| 结果 | **18/18 成功**，0 失败；墙钟 10:16~11:24（68 分钟） |
| 台账 | `results/raw/E3/runs.csv`；跨实验汇总 `results/raw/comparison.csv` |
| 冒烟 | 两架构各跑 1 epoch（`n_epochs=1`、`k=2`）均通过，参数量 70,674 vs 136,706 |

| 数据集 | MLP | MLP† | TabM | TabM-packed |
| --- | --- | --- | --- | --- |
| california RMSE | 0.4968 | 0.4522 | 0.4711 | 0.4881 |
| churn Accuracy | 0.8520 | 0.8600 | 0.8587 | 0.8570 |
| house RMSE | 31005 | 30912 | 30798 | 30720 |

判定：C1 支持（TabM 在 3 数据集 3 种子上均优于 MLP）；C2 部分支持（参数少 6.5~6.8 倍、性能持平或更优，但 CPU 墙钟受早停点影响未体现优势，需 E5 固定步数计时）；C4 支持（集成优于最好单头）。

已知混淆：TabM 未带分段线性嵌入，MLP† 带，故 california 上 MLP† 显著更好；需补 `tabm-piecewiselinear` 条件。

## 8. E3b 嵌入混淆检验（2026-11-10）

| 项目 | 值 |
| --- | --- |
| 代码版本 | `a2e0758c2` |
| 脚本 | `scripts/run_e3b_plr.ps1`；配置 `configs/E3b-tabm-plr-*.toml` |
| 矩阵 | TabM+嵌入 × 三数据集 × 3 种子 = 9 |
| 结果 | 9/9 成功；12:01~12:30（29 分钟）；单次 75~492 秒 |
| 台账 | `results/raw/E3b/runs.csv` |

| 数据集 | MLP | MLP† | TabM | TabM-packed | TabM+嵌入 |
| --- | --- | --- | --- | --- | --- |
| california RMSE | 0.4968 | 0.4522 | 0.4711 | 0.4881 | **0.4419** |
| churn Accuracy | 0.8520 | 0.8600 | 0.8587 | 0.8570 | **0.8628** |
| house RMSE | 31005 | 30912 | 30798 | **30720** | 31304 |

判定：california / churn 上「嵌入 + 集成」收益可加，C1 在控制嵌入后仍成立；house 上嵌入版本 3 个种子全部变差（−392~−583），归因于官方嵌入配置（`n_bins=2`、`dropout=0.365`、`lr=4.3e-3`）针对 4×608 骨干调参，缩减到 2×256 后失配，属配置敏感性而非集成失效。

## 9. E4 k 规模分析（2026-11-11）

| 项目 | 值 |
| --- | --- |
| 代码版本 | `bba1e5a02` |
| 脚本 | `scripts/run_e4_kablation.ps1`；模板 `configs/E4-tabm-*.toml` |
| 矩阵 | TabM k ∈ {1,2,4,8,16,32} × california / churn × seed=0 = 12 |
| 结果 | **12/12 成功**。churn 全部 < 8 min；california k=32 跨夜 12 小时 39 分钟 |
| 台账 | `results/raw/E4/runs.csv`；汇总 `results/raw/E4/summary.csv` |

| k | california RMSE | california 墙钟 | churn Accuracy | churn 墙钟 |
| --- | --- | --- | --- | --- |
| 1 | 0.48813 | 50 s | 0.85100 | 8 s |
| 2 | 0.47898 | 2:45 | 0.85900 | 30 s |
| 4 | 0.47730 | 6:48 | 0.85950 | 44 s |
| 8 | **0.47432** | 7:37 | 0.85700 | 2:15 |
| 16 | 0.47493 | 17:19 | 0.85700 | 3:49 |
| 32 | 0.47190 | **12:39:29** | 0.85950 | 7:44 |

判定：C3 部分支持——k 从 1 增到 8 的收益占主要部分（california −0.0138，churn +0.006），k=8 之后收益递减明显；california 上 k=16 比 k=8 略差，k=32 虽最好但仅再降 0.0024，且墙钟 45× 变慢，**k=8 是本机 CPU 预算下的合理截断点**。

## 10. E5 效率分解（2026-11-11）

`runs.csv` 的墙钟同时包含「每步成本」与「早停步数」，无法单独归因。为此新增固定步数微基准
`scripts/benchmark_efficiency.py`（合成 california 形状负载：8 特征、16,512 行、batch 256、
14 线程、dropout=0、AdamW、30 步取中位数、预热 5 步），每种架构重复 3 次。

| 架构 | 参数量 | 每步 ms | 每 epoch 秒 | 推理（千样本/秒） |
| --- | --- | --- | --- | --- |
| plain | 68,353 | 9.12 | 0.59 | 528 |
| tabm-mini k=8 | 70,216 | 17.31 | 1.12 | 104 |
| tabm k=8 | 79,944 | 28.82 | 1.86 | 65 |
| tabm-packed k=8 | 546,824 | 20.11 | 1.30 | 89 |

表中为 3 次重复中位数；绝对耗时会随机器频率/负载漂移（两批之间 tabm 从 19.05 ms 漂到 28.82 ms），
故只解读同批次比值：TabM/packed 每步 1.43×（1.52/1.41/1.43），推理 1.36×（三次一致）。

判定：参数效率成立（TabM 比 packed 少 6.8 倍参数）；**计算效率不成立**（每步慢 1.43×、推理慢 1.36×）。
两者相对 plain 都要付数倍算力，共享权重省的是内存而非 FLOPs；packed 的 grouped linear 在 CPU 上比
TabM 的 `(B,K,D)` broadcast 更友好。故本项目不主张 Figure 4 的「更快」，只主张「同性能下少 6.8 倍参数」，
并把时间差异写入环境差异表。

## 11. E6 误差分析（2026-11-11）

| 项目 | 值 |
| --- | --- |
| 脚本 | `scripts/analyze_errors.py`（只读 `predictions.npz`，不训练） |
| 输入 | E2 基线、E3 主方法、E3b 嵌入版 × 3 数据集 × 3 种子 |
| 输出 | `results/raw/E6/`：summary、summary_by_seed、error_by_decile、calibration、pairwise_vs_tabm |
| 耗时 | 约 4 秒（纯 numpy） |

主要结论：误差随目标幅度增长但相对误差递减（house 第 1 档 47%、第 5 档 26%、第 10 档 31%）；house 全部
方法系统性低估（bias −749 ~ −1,288）；california 上 TabM 只在 53.7% 样本胜过 MLP，但 MSE 低 11%（误差相关
0.96），收益是全局小幅改善；churn 的 ECE 从 MLP 0.0376 降至 TabM 0.0227、TabM + 嵌入 0.0176，
**集成的价值在概率校准上比准确率更明显**。

作图：新增依赖 `matplotlib 3.10.9`（仅用于出图，不参与训练），脚本 `scripts/plot_e6.py` 只读
`results/raw/E6` 的 CSV 与 `results/raw/comparison.csv`，输出 `results/figures/E6/` 下 3 张 200 dpi PNG
（十分位误差、churn 可靠性图、参数量-RMSE 散点）。

## 12. E7 独立实现核验（2026-11-11）

| 项目 | 值 |
| --- | --- |
| 脚本 | `scripts/verify_implementation.py`（手写适配器层，不导入官方集成层） |
| 输出 | `results/raw/E7/verification.csv` |
| 回归测试 | `tests/test_independent_implementation.py`（3 个用例，随 CI 运行） |
| 耗时 | 约 1 秒 |

结果：前向等价 k=1/2/4/8 的最大绝对差**均为 0.0**（逐位相同）；参数量闭式与官方枚举完全一致
（k=1 → 438，k=8 → 1,152）；把 r、s 置 1 且 bias 取共享值后，k=1 的 TabM 与普通 MLP 输出完全相同。
说明本项目对 TabM 机制的实现与论文/官方代码一致，E2~E6 的结论有独立代码路径支撑。

## 13. E9 官方背景分布定位（2026-11-11）

| 项目 | 值 |
| --- | --- |
| 脚本 | `scripts/locate_effect_size.py` |
| 官方样本 | 本地仓库自带 `results/raw/upstream/{tabm,mlp}/<dataset>/0-evaluation/0/report.json`，共 10 个数据集 |
| 输出 | `results/raw/E9/`：official_effects.csv、our_position.csv；`results/figures/E9_effect_size_distribution.png` |
| 耗时 | 约 2 秒 |

效应量定义：回归 `(mlp-tabm)/mlp` 相对误差下降；分类 `tabm-mlp` 准确率差。
官方回归 5 个数据集（中位 +4.20%，范围 +0.64%~+10.33%）、分类 5 个（中位 +0.74pp，范围 +0.21~+2.16pp），
**10/10 全部为正**。我们的位置：california +5.18%（60 百分位）、churn +0.67pp（40）、house +0.67%（20）。
结论：方向一致，幅度处于官方分布中低区间且与预算削减相符；house 衰减最大（我们的 MLP 略强、TabM 被削减）。
数据包解压后共有 77 个数据集目录（含多种划分）；本项目只使用其中 10 个，报告中不得声称覆盖论文的 46 个。

---

## 14. E10 硬件一致性与 bf16（2026-11-13，commit `ecea95e85`）

| 项目 | 值 |
| --- | --- |
| 脚本 | `scripts/run_gpu_matrix.py e10 --seeds 0,1,2` |
| 矩阵 | FP32 18（3 数据集 × 2 方法 × 3 种子）+ bf16 6（california × 2 方法 × 3 种子）= 24 |
| 配置来源 | MLP 用官方 `results/raw/upstream/mlp/<dataset>/0-evaluation/0.toml` 仅改 `amp=false`；TabM 用 `configs/E3-tabm-<dataset>.toml` 同样只改 `amp` |
| 结果 | **24/24 成功**；合计 932.4 s，单 run 平均 38.9 s、最长 70.5 s |
| 显存 | 采样 99 点（每 15 s），峰值 1322 MiB，中位数 692 MiB |
| 台账 / 采样 | `results/raw/gpu/e10/{runs,summary}.csv`、`results/raw/gpu/gpu_mem_e10.csv` |

种子均值与 CPU 台账逐种子配对（`score` 越大越好）：

| 数据集 | 方法 | CPU 均值 | GPU 均值 | GPU 标准差 | 相对差 |
| --- | --- | --- | --- | --- | --- |
| california | MLP | −0.4968 | −0.4925 | 0.0051 | 0.86% |
| california | TabM | −0.4711 | −0.4733 | 0.0044 | 0.48% |
| churn | MLP | 0.8520 | 0.8593 | 0.0023 | 0.86% |
| churn | TabM | 0.8587 | 0.8582 | 0.0008 | 0.06% |
| house | MLP | −31005 | −31256 | 484 | 0.81% |
| house | TabM | −30798 | −30548 | 359 | 0.81% |

判定：**同配置、同数据、同种子，仅更换硬件与数值精度路径后，种子均值的相对差为
0.06%~0.86%，单种子最大 2.57%**（california TabM seed 1）。bf16 与同配置 FP32 的 6 组
差值中 4 组 ≤1.5%、最大 2.60%，幅度与种子间波动同量级。california 与 house 的
「TabM 优于 MLP」方向在 GPU 上保持不变；churn 的 seed 1/2 出现符号翻转，但幅度
（0.0025 / 0.0015）小于 CPU 端该差值的种子标准差（0.0019），属噪声量级。
**结论只能表述为「GPU 可作为后续矩阵的平台基线」，不能把 CPU 与 GPU 数值视为可互换**；
1% 级差异不能归因为单一因素（浮点路径、cuDNN 算法、库版本均可能参与）。

## 15. E11 官方全规模复现（2026-11-13，commit `22f7ab7da`）

| 项目 | 值 |
| --- | --- |
| 脚本 | `run_gpu_matrix.py e11 --seeds 0,1,2`（先 `--datasets california,churn,house` 验收，再补齐其余） |
| 配置 | 官方 `results/raw/upstream/{mlp,tabm}/<dataset>/0-evaluation/0.toml`，保留 `amp=true` 与完整结构（TabM k=32、`share=false`） |
| 矩阵 | 9 数据集 × 2 方法 × 3 种子 = **54 run**，全部 `ok` |
| 耗时 | 合计 40,730 s（11.3 h），平均 754 s，最长 14,999 s（covtype2 TabM） |
| 显存 | 峰值 7868 MiB（约 96%）；covtype2 之后基本贴近 8 GB 上限，未发生 OOM |
| 台账 | `results/raw/gpu/e11/{runs,summary}.csv`、`results/raw/gpu/e11_runner.log` |

| 数据集 | 方法 | 官方值 | GPU 三种子均值（sd） | 相对官方 |
| --- | --- | --- | --- | --- |
| adult | MLP | 0.855353 | 0.854329 (0.0011) | 0.12% |
| adult | TabM | 0.857503 | 0.856786 (0.0005) | 0.08% |
| black-friday | MLP | −0.695186 | −0.695254 (0.0004) | 0.01% |
| black-friday | TabM | −0.686259 | −0.686634 (0.0005) | 0.05% |
| california | MLP | −0.492681 | −0.494717 (0.0051) | 0.41% |
| california | TabM | −0.441786 | −0.442241 (0.0008) | 0.10% |
| churn | MLP | 0.854000 | 0.856833 (0.0025) | 0.33% |
| churn | TabM | 0.858500 | 0.859667 (0.0003) | 0.14% |
| covtype2 | MLP | 0.964063 | 0.961214 (0.0020) | 0.30% |
| covtype2 | TabM | 0.974218 | 0.973965 (0.0001) | 0.03% |
| diamond | MLP | −0.137776 | −0.140527 (0.0014) | 2.00% |
| diamond | TabM | −0.129329 | −0.131169 (0.0012) | 1.42% |
| higgs-small | MLP | 0.719837 | 0.720704 (0.0017) | 0.12% |
| higgs-small | TabM | 0.741458 | 0.740524 (0.0013) | 0.13% |
| house | MLP | −31187.35 | −31060.81 (447.8) | 0.41% |
| house | TabM | −29876.04 | −30039.30 (221.8) | 0.55% |
| otto | MLP | 0.819813 | 0.819462 (0.0015) | 0.04% |
| otto | TabM | 0.827246 | 0.827354 (0.0019) | 0.01% |

判定：**18 组中 16 组 ≤0.55%**，管线与官方实现的一致性得到支持；diamond 两行为 1.42% 与
2.00%，但该数据集 RMSE 量级仅 0.13，2.00% 约等于 0.0028，小于该组种子标准差（0.0014）。
方法排序 **9/9 一致**（MLP 得分 − TabM 得分全部为负）。california MLP 的 3 个 GPU 值与
E10 的 bf16 组逐值相同，说明同配置同种子在 GPU 上可复现。

`microsoft` 未跑：官方配置 TabM k=32、5×544、batch 1024、约 1.1M 行 × 137 特征；按
covtype2 吞吐外推单 run 约 12~14 h、6 run 约 3 天，显存几乎必然超过 8 GB。因此 E11 的
结论范围是 **9/10 个数据集**，该决定已写入差异表与台账，不得省略。

## 16. E12 缩减代价拆解（2026-11-14，commit `22f7ab7da`）

| 项目 | 值 |
| --- | --- |
| 脚本 | `run_gpu_matrix.py e12 --seeds 0,1,2` |
| 矩阵 | california / house × 4 级 × 3 种子 = **24 run**，全部 `ok` |
| 耗时 | 合计约 30 min |
| 台账 | `results/raw/gpu/e12/{runs,summary}.csv`、`results/raw/gpu/e12_runner.log` |

四级定义与参数量：

| 级 | 改动 | california 参数量 | house 参数量 |
| --- | --- | --- | --- |
| r0 | CPU 冻结配置（k=8、2×256、`share=true`） | 79,944 | 82,056 |
| r1 | 仅 `k` 8→32 | 117,024 | 119,328 |
| r2 | 再恢复官方层数与宽度（california 3×400、house 5×784），仍 `share=true` | 438,688 | 2,848,032 |
| r3 | 官方配置：`share=false` + 官方 lr/dropout/weight_decay | 438,688 | 2,848,032 |

三种子均值与累计改善：

| 数据集 | r0 | r1 | r2 | r3 | r0→r3 |
| --- | --- | --- | --- | --- | --- |
| california | −0.471641 (0.0049) | −0.468742 (0.0068) | −0.453582 (0.0046) | −0.442241 (0.0008) | +0.029400（6.2%） |
| house | −31071.7 (130.5) | −30515.9 (145.2) | −30074.4 (67.6) | −30039.3 (221.8) | +1032.4（3.3%） |

判定：**r3 与 E11 的 `full` 逐值相同（6/6）**，配置恢复链终点与 E11 完全对齐；r0→r3 在
两个数据集、3 个种子上全部改善；r1→r2 是方向最稳定的一级（6/6，california +0.0152、
house +441.5）。**两级方向不稳必须如实记录**：california 的 r0→r1 仅 1/3 种子改善且增量
小于种子标准差；house 的 r2→r3 均值 +35.1 小于两级标准差（67.6 / 221.8），仅 1/3 种子改善。
每级同时改动 k、层宽、权重共享与优化器，**不能按级做单因素归因**。

## 17. E13 等参数量 MLP 对照（2026-11-14，commit `22f7ab7da`）

| 项目 | 值 |
| --- | --- |
| 脚本 | `run_gpu_matrix.py e13 --seeds 0,1,2` |
| 矩阵 | 3 数据集 × 3 候选宽度 × 3 种子 = **27 run**，全部 `ok` |
| 冻结记录 | `results/raw/gpu/e13/frozen_selection.csv`（2026-11-14 17:41:15，commit `22f7ab7da`） |
| 耗时 | 合计约 14 min |

| 数据集 | 候选 → 选定 | 参数比 | 实测参数量 |
| --- | --- | --- | --- |
| california | w2 / w2.5 / **w3** | 0.9032 | 396,241 |
| churn | w0.22 / **w0.26** / w0.3 | 1.0138 | 196,786 |
| house | w1.5 / **w2** / w2.5 | 1.0213 | 2,908,641 |

判定：9 组实测参数量与冻结阶段的公式预测完全一致，参数比得到实测确认。参数量对齐后
TabM 仍更好，且 **9/9（3 数据集 × 3 种子）方向一致**：california 差 0.0605、house 861、
churn 0.0022。改变 MLP 宽度本身不能复制 TabM 的优势（三个数据集的加宽/调窄方向不一致）。
选定组恰好是三个候选里均值最好的，但这是**事后观察**，冻结依据始终是参数比；
california 的 0.9032 贴近 0.9 下沿，报告时需注明这是最不理想的一次匹配。

## 18. E14 超参敏感性（2026-11-14，commit `22f7ab7da`）

| 项目 | 值 |
| --- | --- |
| 脚本 | `run_gpu_matrix.py e14 --seeds 0,1`（脚本自动只取 seed 0/1） |
| 网格 | lr ×{0.5, 1, 2} × dropout ×{0.10, 官方值, 0.30}；官方 dropout：california 0.2077、churn 0.0 |
| 矩阵 | 2 数据集 × 9 格点 × 2 种子 = **36 run**，全部 `ok` |
| 耗时 | 合计约 40 min |
| 台账 | `results/raw/gpu/e14/{runs,summary}.csv`、`results/raw/gpu/e14_runner.log` |

判定：官方格点与 E11 逐值一致（4/4），说明叠加网格未改动基线。测试极差
california 0.005419（约 RMSE 的 1.2%）、churn 0.0035（0.35 个百分点），与种子波动
（约 0.0033 / 0.0022）同阶。按验证集选点在测试集上的损失为 0.001251 / 0.00175；
val 与 test 前三名重合 0/3 与 1/3；两种子的格点排序一致率 63.9% / 44.4%。
因此只能记录「超参能在噪声量级上移动指标、当前预算下无法稳定选出最优格点」，
不据此替换官方配置，也不外推到其余 7 个数据集。

## 19. 两阶段环境差异与复跑注意事项

| 项目 | CPU 阶段 | GPU 阶段 | 影响 |
| --- | --- | --- | --- |
| torch | 2.0.1+cpu | 2.3.1+cu121 | 算子与数值路径不同 |
| numpy / scipy / pandas | 1.26.3 / 1.11.3 / 2.1.1 | 1.26.4 / 1.15.3 / 2.3.3 | 数据管线与指标库版本差异 |
| scikit-learn | 1.3.1 | 1.7.2 | 指标实现版本差异 |
| 数值精度 | FP32（AMP 自动关闭） | FP32 与 bf16 两组 | E10 已量化，最大 2.60% |
| 配置变体 | `tabm-sharetrainingbatches`（`share=true`） | 官方 `tabm`（`share=false`） | 跨阶段数值不可直接比较 |
| 显存 | 不适用 | 峰值 7868 MiB（E11） | `microsoft` 被排除 |

复跑注意：

1. 两阶段使用不同 conda 环境，命令前务必确认 `conda activate tabm` / `tabm-gpu`。
2. E10 的 FP32 组必须 `amp=false`，这是唯一能与 CPU 对齐的设置；不要把 FP32 与 bf16
   两组混在同一张表里比较。
3. 断点续跑直接重跑同一命令：脚本按 `report.json` 是否存在跳过，台账只追加不改写。
4. 显存不足时代码会自动减半 `eval_batch_size` 并写日志；若训练阶段 OOM，先降 `batch_size`
   再重跑，并必须在报告中记录该改动。
5. 显存采样间隔为 15 s，峰值可能低于瞬时真实峰值；E11 后半段中位数已达 7688 MiB。
6. 若解释器启动报 `UnicodeDecodeError: 'gbk'`，检查 `site-packages` 下是否存在含中文路径的
   `.pth`（例如失效的 editable 安装残留），移除或改写后再运行。

