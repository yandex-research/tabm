# 复现说明（REPRODUCTION）

本文件说明如何从零复现本作业的**全部 14 组实验**（E1–E14，另含 E0 预实验与 E3b 子实验）。实验分两个阶段，命令均在
仓库根目录执行，路径以仓库相对位置为准。

| 阶段 | 机器 | 配置规模 | 覆盖实验 |
| --- | --- | --- | --- |
| CPU 阶段 | 无 CUDA 的 Windows 笔记本 | 缩减骨干（k=8、2×256） | E0、E2、E3、E3b、E4、E5、E6、E7、E8、E9 + 五种子主比较 |
| GPU 阶段 | RTX 4060 Laptop 8 GB | 官方全规模配置（k=32、3×400 等）；E10 复测缩减配置 | E10、E11、E12、E13、E14 |

- 论文：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*（ICLR 2025，arXiv:2410.24210）
- 上游仓库：<https://github.com/yandex-research/tabm>
- 复现基线 commit：`b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（2025-11-07）
- 本作业分支：CPU 阶段 `experiment/e2-baselines`；GPU 阶段 `experiment/gpu-fullscale`
- 运行规模：**CPU 81 次训练**（E2 24 + E3 24 + E3b 9 + E4 12 + E8 12；E1 五种子即 E2/E3
  追加的 seed 3/4，已含其中）+
  **GPU 165 次训练**（E10 24 + E11 54 + E12 24 + E13 27 + E14 36），
  合计 246 次；E5/E6/E7/E9 为只读分析，不训练；E0 的冒烟与预实验 3 次不计入统计。

---

## 1. 环境

### 1.1 CPU 阶段硬件

| 项目 | 值 |
| --- | --- |
| 系统 | Windows 11（10.0.26300） |
| CPU | Intel Core Ultra 5 125H，14 核 18 线程 |
| 内存 | 31.5 GB |
| GPU | 无 CUDA（`torch.cuda.is_available() == False`） |
| 线程 | `OMP_NUM_THREADS=14`、`MKL_NUM_THREADS=14` |

### 1.2 CPU 阶段 Python 环境

conda 环境名 `tabm`，Python 3.10.22：

```powershell
conda create -n tabm python=3.10 -y
conda activate tabm
$py = "python"
& $py -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install numpy==1.26.3 scipy==1.11.3 scikit-learn==1.3.1 pandas==2.1.1 `
  loguru==0.7.2 tqdm==4.66.1 tensorboard==2.15.2 tomli==2.0.1 tomli-w==1.0.0 `
  optuna==3.3.0 typing-extensions==4.8.0 delu==0.0.25 `
  rtdl_num_embeddings==0.0.11 rtdl_revisiting_models==0.0.2
# 仅 E6/E9/图 1 出图与 lint 需要，不是训练依赖
& $py -m pip install matplotlib==3.10.9 ruff pytest
```

关键版本：torch 2.0.1+cpu、numpy 1.26.3、scikit-learn 1.3.1、pandas 2.1.1、
tomli 2.0.1、matplotlib 3.10.9。`amp = true` 在无 CUDA 时自动降级，日志显示
`AMP enabled: False`，因此 CPU 阶段所有结果都是 FP32 CPU 结果。

### 1.3 GPU 阶段硬件

| 项目 | 值 |
| --- | --- |
| 系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB） |
| CPU | AMD Ryzen 7 8845H |
| 驱动 / CUDA | 555.97 / 12.5（conda 环境内安装 cu121 版 torch） |
| 快照 | `docs/gpu_info.txt` |

### 1.4 GPU 阶段 Python 环境

conda 环境名 `tabm-gpu`，Python 3.10.22，与 CPU 阶段**完全独立**：

```powershell
conda create -n tabm-gpu python=3.10 -y
conda activate tabm-gpu
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install "numpy<2" pandas scikit-learn tqdm matplotlib delu
```

关键版本：torch 2.3.1+cu121、numpy 1.26.4、scikit-learn 1.7.2、scipy 1.15.3、pandas 2.3.3。
快照见 `environment-gpu.yml`（`conda env export --no-builds`，已去掉 `prefix:` 行）。

三项验收必须全部通过：

```powershell
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import tabm, rtdl_num_embeddings, delu; print('deps ok')"
python -m pytest tests -q
```

期望：版本带 `+cu121`、第二项为 `True`、设备名为 `NVIDIA GeForce RTX 4060 Laptop GPU`、测试全绿。

### 1.5 数据

只需一份 `data`，两个阶段共用：

```powershell
# 官方数据包（HuggingFace 镜像）
curl.exe -L -o data\data.tar https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar
# 校验：1,034,147,840 字节；SHA256 应为 D8038250...385D
Get-FileHash data\data.tar -Algorithm SHA256
tar -xf data\data.tar -C data
```

解压后为 `data/<dataset>/{N_train.npy,y_train.npy,...,info.json}`。两阶段使用的数据集：

| 阶段 | 数据集 | 任务 | 目录大小 |
| --- | --- | --- | --- |
| CPU | california | 回归 | 1 MB |
| CPU | churn | 二分类 | 1 MB |
| CPU | house | 回归 | 1 MB |
| GPU | california、churn、house（同上） | — | — |
| GPU | adult | 二分类 | 36 MB |
| GPU | black-friday | 回归 | 17 MB |
| GPU | covtype2 | 多分类 | 40 MB |
| GPU | diamond | 回归 | 7 MB |
| GPU | higgs-small | 二分类 | 11 MB |
| GPU | otto | 多分类 | 22 MB |
| GPU（未跑） | microsoft | 二分类 | 627 MB |

GPU 阶段实际参与结论的是 **9/10 个数据集**（`microsoft` 未跑，原因见 §6）。
**`data/` 不入库**；`results/raw/runs/` 下每次运行的 TOML、日志、`report.json`、
`summary.json` 与 `DONE` 入库，权重、预测数组与 tfevents 由 `.gitignore` 排除（见仓库根目录规则）。

---

## 2. 一键复跑顺序

按阶段顺序执行即可得到 `results/raw/` 下全部汇总；每一步都幂等，已完成的 run
（存在 `DONE` 或 `report.json`）会被跳过。

### 2.1 CPU 阶段（E0–E9）

```powershell
conda activate tabm
$env:OMP_NUM_THREADS="14"; $env:MKL_NUM_THREADS="14"
$py = (Get-Command python).Source   # run_extensions.py 需要解释器绝对路径

# 0) 冒烟（可选，约 25 秒）
& $py src\bin\model.py results\raw\runs\debug\0.toml --force

# 1) E2 基线：MLP / MLP†，3 数据集 × 3 种子     （实测约 39 分钟）
.\scripts\run_e2_baselines.ps1 -Python $py

# 2) E3 主方法：TabM / TabM-packed，3 数据集 × 3 种子（实测约 68 分钟）
.\scripts\run_e3_main.ps1 -Python $py

# 3) E3b 解混淆：TabM + 分段线性嵌入            （实测约 29 分钟）
.\scripts\run_e3b_plr.ps1 -Python $py

# 4) E4 集成规模：k=1/2/4/8/16/32，2 数据集，seed=0（实测约 13 小时，k=32 占 12 小时 39 分）
.\scripts\run_e4_kablation.ps1 -Python $py

# 5) E1 五种子主比较（为 E2 的 MLP、E3 的 TabM 追加 seed 3/4）与 E8 标签噪声
& $py scripts\run_extensions.py --python $py --part a
& $py scripts\run_extensions.py --python $py --part b
& $py scripts\summarize_extensions.py

# 6) 以下均为只读分析，不重新训练（合计 < 1 分钟）
& $py scripts\benchmark_efficiency.py   # E5 固定步数微基准
& $py scripts\analyze_errors.py         # E6 十分位/校准/配对
& $py scripts\plot_e6.py                # E6 三张图
& $py scripts\verify_implementation.py  # E7 独立实现等价性
& $py scripts\locate_effect_size.py     # E9 官方效应量分布
```

### 2.2 GPU 阶段（E10–E14）

前提：已 checkout `experiment/gpu-fullscale`，工作区干净（台账的 `commit` 取自运行时 HEAD），
`data` 已按 §1.5 拷贝到位。

```powershell
conda activate tabm-gpu
$py = (Get-Command python).Source

# 0) 干跑，确认矩阵展开（共 171 runs：E10 24 + E11 60 + E12 24 + E13 27 + E14 36）
& $py scripts\run_gpu_matrix.py all --dry-run --seeds 0,1,2

# 1) E10 硬件一致性：FP32 18 + bf16 6 = 24 run（实测约 15.5 分钟）
& $py scripts\run_gpu_matrix.py e10 --seeds 0,1,2

# 2) E11 全规模复现：先核心 3 数据集，验收后再补其余（microsoft 不跑，实际 54 run）
& $py scripts\run_gpu_matrix.py e11 --seeds 0,1,2 --datasets california,churn,house
& $py scripts\run_gpu_matrix.py e11 --seeds 0,1,2 --datasets adult,black-friday,covtype2,diamond,higgs-small,otto

# 3) E12 缩减代价：r0→r3，24 run（实测约 30 分钟）
& $py scripts\run_gpu_matrix.py e12 --seeds 0,1,2

# 4) E13 等参数量 MLP：27 run（实测约 14 分钟）
& $py scripts\run_gpu_matrix.py e13 --seeds 0,1,2

# 5) E14 超参敏感性：36 run（脚本自动只取 seed 0/1，实测约 40 分钟）
& $py scripts\run_gpu_matrix.py e14 --seeds 0,1

# 6) 汇总与图
& $py scripts\plot_e11.py               # 图 2：GPU 全配置 vs 官方值
```

矩阵与 run 数：

| 矩阵 | 目的 | 配置来源 | run 数 | 实测耗时 |
| --- | --- | --- | --- | --- |
| E10 | CPU/GPU 一致性与 bf16 影响 | CPU 冻结配置（仅改 `amp`） | 24 | 932 s |
| E11 | 官方全规模主复现 | 官方 `results/raw/upstream/{mlp,tabm}/<ds>/0-evaluation/0.toml` | 54（9 数据集） | 40,730 s |
| E12 | 缩减代价拆解 r0→r3 | `configs/E3-tabm-<ds>.toml` 逐级恢复到官方 | 24 | 约 30 min |
| E13 | 等参数量 MLP 对照 | 官方 `mlp` 配置按宽度倍数缩放 | 27 | 约 14 min |
| E14 | lr × dropout 敏感性 | 官方 `tabm` 配置叠加网格 | 36 | 约 40 min |

`E11` 的 `--datasets` 只对 E10/E11 生效；E14 的种子固定为 0/1（敏感性分析而非显著性检验）。

### 2.3 单次运行模板

```powershell
& $py src\bin\model.py results\raw\runs\E3\tabm\california\0.toml --force
```

`--force` 表示覆盖已有输出；去掉它则对已完成的 run 直接跳过。GPU 阶段由
`scripts/run_gpu_matrix.py` 统一生成配置、捕获日志并写入台账，**不要手工编辑生成物**。

### 2.4 配置从哪来

- **CPU 冻结模板**：`configs/E<实验>-<method>-<dataset>.toml`，共 13 个，文件头注释写明
  官方来源与全部缩减项。
- **CPU runner** 运行时只替换 `seed = ...`（E4 另替换 `k`），并把**实际使用的配置**写到
  `results/raw/runs/<实验>/.../<seed>.toml`；同目录另有 `<seed>.log`、
  `<seed>/report.json`、`<seed>/DONE`。
- **GPU 模板**：E10/E12 从 CPU 冻结配置派生，E11/E13/E14 从官方
  `results/raw/upstream/<method>/<dataset>/0-evaluation/0.toml` 派生，只叠加矩阵指定的 override，
  生成到 `results/raw/runs/gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.toml`。
- **E13 的选定顺序**：必须在看到任何测试指标前，按参数量公式离线算出三个候选宽度，
  取与官方 TabM 参数量最接近的一组，把选定 tag、参数比、匹配区间、时间戳与 commit
  写入 `results/raw/gpu/e13/frozen_selection.csv`，之后才允许查看测试指标。
- 每个 `results/raw/**/runs.csv` 的 `commit` 列记录当次实验的 commit。

---

## 3. 预期结果（用于核对复跑是否成功）

### 3.1 CPU 阶段

均值为 3 种子均值，括号内为总体标准差（ddof=0）。house 为原始目标量纲（约 3.1×10⁴），
不与 california 的 RMSE 直接比较。

| 数据集 | MLP | MLP† | TabM | TabM-packed | TabM+嵌入 |
| --- | --- | --- | --- | --- | --- |
| california RMSE | 0.4968 (0.0084) | 0.4522 (0.0038) | 0.4711 (0.0046) | 0.4881 (0.0023) | **0.4419** (0.0008) |
| churn Accuracy | 0.8520 (0.0036) | 0.8600 (0.0018) | 0.8587 (0.0018) | 0.8570 (0.0023) | **0.8628** (0.0018) |
| house RMSE | 31005 (143) | 30912 (299) | 30798 (388) | **30720** (272) | 31304 (168) |

参数量：TabM 79,944 / 84,112 / 82,056；TabM-packed 546,824 / 565,264 / 563,208
（**少 6.5~6.8 倍**）；TabM+嵌入 146k~148k。

五种子主比较（`results/raw/main5/summary.csv`）：california +0.0242 [0.0203, 0.0283]、
churn +0.0074 [0.0057, 0.0094]、house +285.6 [101.5, 469.7]，15/15 种子同向。

E4（单种子探索性，仅用于确定 k）：

| 数据集 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
| --- | --- | --- | --- | --- | --- | --- |
| california RMSE | 0.48813 | 0.47898 | 0.47730 | 0.47432 | 0.47493 | 0.47190 |
| churn Accuracy | 0.85100 | 0.85900 | 0.85950 | 0.85700 | 0.85700 | 0.85950 |

E8（california，3 种子均值）：干净 0.4711、10% 噪声 0.4703、20% 噪声 0.4776；
MLP 对应 0.4968 / 0.4948 / 0.5037 —— 两模型退化幅度相当。

E5（合成负载、固定步数、3 次重复中位数）：TabM 28.82 ms/step、65 千样本/秒；
TabM-packed 20.11 ms/step、89 千样本/秒 → **每步 1.43×、推理 1.36×**（同批次内比值）。

E7：7 项检查的最大绝对差均为 `0.000e+00`（逐位相同），参数量闭式与枚举一致。

E9：官方 10/10 数据集上 TabM 优于 MLP（回归中位 +4.20%，分类中位 +0.74pp）；
本项目 3/3 同向，位于官方分布的 60/40/20 百分位。

### 3.2 E10 硬件一致性（24 run）

`score` 为「越大越好」，回归任务即负 RMSE。种子均值：

| 数据集 | 方法 | CPU 均值 | GPU 均值 | GPU 标准差 | 相对差 |
| --- | --- | --- | --- | --- | --- |
| california | MLP | −0.4968 | −0.4925 | 0.0051 | 0.86% |
| california | TabM | −0.4711 | −0.4733 | 0.0044 | 0.48% |
| churn | MLP | 0.8520 | 0.8593 | 0.0023 | 0.86% |
| churn | TabM | 0.8587 | 0.8582 | 0.0008 | 0.06% |
| house | MLP | −31005 | −31256 | 484 | 0.81% |
| house | TabM | −30798 | −30548 | 359 | 0.81% |

单种子最大差异 2.57%（california TabM seed 1）。bf16 与 FP32 的 6 组差值中 4 组在 1.5% 以内，
最大 2.60%。显存采样峰值 1322 MiB。california 与 house 上「TabM 优于 MLP」方向不变；
churn 的 seed 1、2 出现符号翻转，但幅度（0.0025/0.0015）小于 CPU 端该差值的种子标准差
（0.0019），属噪声量级。

### 3.3 E11 全规模复现（9 个数据集，54 run）

18 组（9 数据集 × 2 方法）中 **16 组三种子均值相对官方发布值 ≤0.55%**；仅 diamond 两行为
1.42%（TabM）与 2.00%（MLP）——该数据集 RMSE 量级 0.13，2.00% 约等于 0.0028。
「MLP 得分 − TabM 得分」在 9 个数据集上全部为负，即 **9/9 方向一致**。

| 数据集 | MLP 相对官方 | TabM 相对官方 | MLP − TabM |
| --- | --- | --- | --- |
| adult | 0.12% | 0.08% | −0.0025 |
| black-friday | 0.01% | 0.05% | −0.0086 |
| california | 0.41% | 0.10% | −0.0525 |
| churn | 0.33% | 0.14% | −0.0028 |
| covtype2 | 0.30% | 0.03% | −0.0128 |
| diamond | 2.00% | 1.42% | −0.0094 |
| higgs-small | 0.12% | 0.13% | −0.0198 |
| house | 0.41% | 0.55% | −1021.5 |
| otto | 0.04% | 0.01% | −0.0079 |

另外：california MLP 的 3 个 GPU 值与 E10 的 bf16 组逐值相同（同配置同种子在 GPU 上可复现）。
显存峰值 7868 MiB（covtype2 之后基本贴近 8 GB 上限），未发生 OOM。

### 3.4 E12 缩减代价（24 run）

四级配置：r0 = CPU 冻结配置（k=8、2×256、`share=true`）；r1 = 仅 k→32；
r2 = 再恢复官方层数与宽度（california 3×400、house 5×784）；r3 = 官方配置
（`share=false`、官方 lr/dropout/weight_decay）。三种子均值：

| 数据集 | r0 | r1 | r2 | r3 |
| --- | --- | --- | --- | --- |
| california | −0.471641 (0.0049) | −0.468742 (0.0068) | −0.453582 (0.0046) | −0.442241 (0.0008) |
| house | −31071.7 (130.5) | −30515.9 (145.2) | −30074.4 (67.6) | −30039.3 (221.8) |

累计改善 r0→r3：california 0.0294（RMSE 相对改善 6.2%）、house 1032.4（3.3%），
且 **r3 与 E11 的 9 个对应值逐值相同（6/6 组合）**。california 的 r0→r1 与 house 的
r2→r3 方向不稳（分别为 1/3、1/3 种子改善，增量小于种子标准差），不得写成
「r1 优于 r0」或「r3 优于 r2」。

### 3.5 E13 等参数量 MLP（27 run）

冻结记录 `results/raw/gpu/e13/frozen_selection.csv`（2026-11-14 17:41:15，commit `22f7ab7da`）：

| 数据集 | 候选 | 选定 tag | 参数比 | 实测参数量 |
| --- | --- | --- | --- | --- |
| california | w2 / w2.5 / **w3** | w3 | 0.9032 | 396,241 |
| churn | w0.22 / **w0.26** / w0.3 | w0.26 | 1.0138 | 196,786 |
| house | w1.5 / **w2** / w2.5 | w2 | 1.0213 | 2,908,641 |

选定组 vs 官方基线（同平台、3 种子）：参数量对齐后 TabM 仍更好，**9/9 逐种子一致**
（california 差 0.0605、house 861、churn 0.0022）。9 组实测参数量与冻结阶段的公式预测完全一致。
california 的 0.9032 贴近 0.9 下沿，是三个候选中最不理想的一次匹配，报告中需注明。

### 3.6 E14 超参敏感性（36 run）

9 格点 = lr ×{0.5, 1, 2} × dropout ×{0.10, 官方值, 0.30}，2 个数据集 × 2 种子。
官方格点与 E11 逐值一致（4/4）。测试极差：california 0.005419（约 RMSE 的 1.2%）、
churn 0.0035（0.35 个百分点），与种子波动（0.0033 / 0.0022）同阶；val 与 test 前三名
重合 0/3 与 1/3；种子间格点排序一致率 63.9% / 44.4%。结论只支持「超参能在噪声量级上
移动指标、当前预算下无法稳定选出最优格点」。

---

## 4. 结果目录

```text
repo/
├── configs/                      # 13 个冻结配置
├── data/                         # 原始数据（不入库）+ README.md
├── scripts/                      # CPU runner 4 个 + 分析/基准/GPU 运行器
│   ├── run_gpu_matrix.py         # GPU 阶段 E10–E14 统一运行器
│   ├── plot_e6.py                # E6 三张图
│   ├── plot_e11.py               # 图 2：GPU 全配置 vs 官方值
│   └── plot_method_overview.py   # 图 1：数据与计算流程（自绘）
├── src/
│   ├── bin/model.py              # 训练入口
│   ├── lib/                      # 数据、模型、指标
│   └── tools/                    # 上游辅助脚本
├── results/
│   ├── raw/
│   │   ├── E2/{runs,summary}.csv
│   │   ├── E3/{runs,summary}.csv
│   │   ├── E3b/{runs,summary}.csv
│   │   ├── E4/{runs,summary}.csv
│   │   ├── E5/{benchmark,repeat1..3}.csv
│   │   ├── E6/{summary,summary_by_seed,error_by_decile,calibration,pairwise_vs_tabm}.csv
│   │   ├── E7/verification.csv
│   │   ├── E8/{runs,summary}.csv
│   │   ├── E9/{official_effects,our_position}.csv
│   │   ├── main5/{summary,by_seed,paired}.csv
│   │   ├── comparison.csv        # E2/E3/E3b 跨实验汇总
│   │   ├── gpu/
│   │   │   ├── e10..e14/{runs,summary}.csv
│   │   │   ├── e13/frozen_selection.csv
│   │   │   ├── gpu_mem_e10.csv、gpu_mem_e11{,b,c}.csv
│   │   │   ├── e10..e14_runner.log（另有 e11_pause.log）
│   │   │   └── e11/deviation.csv
│   │   ├── runs/                 # 本项目逐 run 输出
│   │   │   ├── E2-baseline/ E3/ E3b/ E4/ E8/
│   │   │   └── gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.{toml,log} + <seed>/report.json
│   │   └── upstream/             # 上游官方结果（只读）
│   └── figures/
│       ├── method_overview.png
│       ├── E6/{error_by_decile,calibration_churn,params_vs_error}.png
│       ├── E9_effect_size_distribution.png
│       └── e11/e11_vs_official.png
```

`results/raw/runs/gpu/**` 的命名约定：`tag` 在 E10 为 `fp32`/`bf16`、E11 为 `full`、
E12 为 `r0`~`r3`、E13 为 `w2`/`w2.5`/`w3`（宽度倍数）、E14 为 `lr1_dr0.21` 形式。

---

## 5. 质量检查

```powershell
conda activate tabm
python -m ruff check scripts tests
python -m ruff format --check scripts tests
python -m pytest -q              # 102 passed
```

CI 定义在 `.github/workflows/ci.yml`（ruff + pytest，Python 3.10）。

### 5.1 干净目录复跑（2026-11-12 实测）

在一份全新的 `git worktree`（`HEAD = f97b68c4e`，不含任何本地运行输出）中，
只拷入 `data/california` 后运行 E2 的 MLP 命令：

```powershell
git worktree add --detach <临时目录> HEAD
# 拷入 data/california 与 results/raw/upstream/mlp/california/0-evaluation/0.toml
python src\bin\model.py results\raw\runs\smoke.toml --force
```

结果：`seed=0`，`test RMSE = 0.49699921464857993`，`n_parameters = 45553`，
训练 30.3 s、端到端 41.3 s。与台账中 E2 `mlp/california/seed=0` 的
`0.49699920415878296` 相差 `1.0e-8`（CPU 多线程归约顺序导致），可视为逐位可复现。

---

## 6. 已知差异与限制（复跑时请一并阅读）

1. **两阶段配置不同**：CPU 阶段固定 `k=8`、`2×256`、`share_training_batches=true`，
   源自官方 `tabm-sharetrainingbatches` 变体；GPU 阶段 E11 使用官方
   `results/raw/upstream/tabm/<dataset>/0-evaluation/0.toml`（`share=false`、k=32、3×400、带 weight_decay）。
   两者**不是同一个变体**，是有意为之，不要「修正」；跨阶段数值不可直接比较。
2. **CPU 基线与主方法的规模不对称**：CPU 阶段 MLP/MLP† 使用官方 tuned 宽度不缩减，
   而 TabM 缩减到 `2×256`，该不对称对 TabM 更严格。
3. **嵌入不对称**：MLP† 带分段线性数值嵌入而 TabM 不带，故 california 上 MLP† 优于
   TabM；E3b 用 `tabm-piecewiselinear` 解混淆，california/churn 上 TabM 反超 MLP†，
   house 上变差（官方嵌入超参是为 4×608 骨干调的，套到 2×256 失效）。
4. **种子数不统一**：CPU 主比较 5 种子；E3b/E8 3 种子；E4 单种子（探索性）；
   GPU 阶段 E10–E13 3 种子、E14 仅 2 种子（敏感性分析）。引用时必须标注种子数。
5. **`microsoft` 未跑**：官方配置 TabM k=32、5×544、batch 1024、约 1.1M 行 × 137 特征，
   按 covtype2 吞吐外推单 run 约 12~14 小时、6 个 run 约 3 天，且显存几乎必然超过 8 GB。
   因此 E11 的覆盖范围是 **9/10 个数据集**，该决定已写入差异表与台账说明。
6. **CPU 与 GPU 的库版本不同**（torch 2.0.1+cpu vs 2.3.1+cu121，scikit-learn 1.3.1 vs 1.7.2，
   scipy 1.11.3 vs 1.15.3，pandas 2.1.1 vs 2.3.3），是 E10 所量化差异的一部分，
   不能把 1% 级差异归因为单一因素。
7. **E12 不能按级归因**：每级同时改动 k、层宽、权重共享与优化器，r2 还把参数规模提高
   5.5 倍（california）与 34.7 倍（house）。
8. **E13 的选定是事前冻结**：california 参数比 0.9032 贴近下沿，但不得事后扩大候选范围。
9. **E14 只覆盖 2 个数据集、2 个种子**，排序不可复现，不得据此替换官方配置。
10. **E5 是合成负载**：只比较同形状下的相对成本，不等于真实训练总耗时，也不外推到 GPU。
11. **效率结论**：CPU 上 TabM 每步比 TabM-packed 慢 1.43×，本项目只主张参数效率
    （少 6.8 倍），不主张论文 Figure 4 的「更快」；GPU 阶段未运行 packed 对照。
12. **未做**：Optuna 重调参、`torch.compile`、多数据集超参搜索、46 个数据集的完整覆盖。

---

## 7. 自检清单

- [x] 数据 SHA256 匹配，划分与官方一致，测试集只用一次
- [x] 每个结果都有「配置 + 日志 + report.json + commit」四件套（CPU 与 GPU 同规则）
- [x] 台账 `runs.csv` 行数等于矩阵 run 数、`status` 全为 `ok`、含 `command` 列
- [x] 种子数按实验标注：5（主比较）/3（E3b、E8、E10–E13）/1（E4）/2（E14）
- [x] 所有结论方向与判据在实验前写定（`G1选题材料.md`；E13 的冻结记录带时间戳与 commit）
- [x] 负结果保留：house 上 MLP† > TabM、E3b house 变差、C2 时间不成立、
      churn 的 GPU 排序翻转、E12 两级方向不稳、E14 排序不可复现
- [x] 102 个测试通过，ruff 全通过，E7 独立实现逐位等价
- [x] GPU 环境快照与 `nvidia-smi` 已入库；两阶段环境分别可回溯
- [x] `microsoft` 未跑、E14 两种子、E4 单种子等限制已写入 §6 并在报告中如实说明
