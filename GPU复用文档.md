# GPU 复用文档

本文件记录在第二台机器（华硕天选 5，锐龙 7 + RTX 4060 Laptop 8GB）上执行 GPU 阶段的**全部操作**：拷什么、装什么、跑什么、产出什么、如何验收。

对应代码分支：`experiment/gpu-fullscale`；已推送的起始提交为 `ea7f3d04f`。运行时脚本会把当前 commit 写入台账。

---

## 0. 这一阶段要回答什么

CPU 阶段已完成 3 数据集、缩减骨干（k=8、2×256）的复现。GPU 阶段补三件事：

1. 证明结论不是硬件产物（E10 硬件一致性）。
2. 在**官方全规模配置**下复现论文主表，覆盖 10 个数据集（E11）。
3. 把"缩减"和"调参"变成受控变量，解释我们与官方的残差（E12/E13/E14）。

> 重要：E11 使用的是官方 `exp/tabm/<dataset>/0-evaluation/0.toml`（`share_training_batches=false`、k=32、3×400、带 weight_decay）。它与 CPU 阶段使用的 `tabm-sharetrainingbatches`（share=true、3×352）**不是同一个变体**。这是有意为之，不要"修正"。

---

## 1. 需要带到新机器的文件

代码通过 git 获取，数据单独拷贝。**不要**拷 `exp/reproduce` 下的旧日志。

| 本机路径 | 操作 | 说明 |
|---|---|---|
| 仓库根 `Tabm/` | `git clone` 或整目录拷贝，然后 `git checkout experiment/gpu-fullscale` | 包含全部脚本、配置、官方 `report.json` |
| `Tabm/paper/data/adult` | 拷贝 | 36 MB |
| `Tabm/paper/data/black-friday` | 拷贝 | 17 MB |
| `Tabm/paper/data/california` | 拷贝 | 1 MB |
| `Tabm/paper/data/churn` | 拷贝 | 1 MB |
| `Tabm/paper/data/covtype2` | 拷贝 | 40 MB |
| `Tabm/paper/data/diamond` | 拷贝 | 7 MB |
| `Tabm/paper/data/higgs-small` | 拷贝 | 11 MB |
| `Tabm/paper/data/house` | 拷贝 | 1 MB |
| `Tabm/paper/data/microsoft` | 拷贝 | 627 MB |
| `Tabm/paper/data/otto` | 拷贝 | 22 MB |

合计约 760 MB。`paper/data` 下其他目录（`classif-*`、`regression-*`）不需要。

官方参照结果随仓库而来，无需额外准备：

```
paper/exp/<method>/<dataset>/0-evaluation/0/report.json
```

### 1.1 文件的三类状态（检查缺失前先对照这张表）

| 类别 | 文件 | 获取方式 | 现在是否应该存在 |
| --- | --- | --- | --- |
| A. 随 git 分支而来 | `paper/scripts/run_gpu_matrix.py`、`paper/bin/`、`paper/configs/E3-*.toml`、`paper/exp/<method>/<ds>/0-evaluation/` | `git checkout experiment/gpu-fullscale` | **应该存在**；若不存在，说明远端或分支不对，见步骤 0 |
| B. 手工拷贝 | `paper/data/<10 个数据集>` | U 盘/网络拷贝 | 应该在，但**不会**出现在 git 里（`.gitignore` 第 159 行 `data`） |
| C. 运行后产生 | `paper/results/gpu/**`、`paper/exp/reproduce/gpu/**`、`paper/configs/environment-gpu.yml`、`paper/configs/gpu_info.txt` | 由脚本与命令生成 | **现在不应存在**，跑完才有 |

> 如果 B 类缺失，实验无法启动；如果 C 类缺失，属于正常状态，不要去找。

---

## 2. 环境搭建

在 `Tabm/` 根目录执行：

```powershell
conda create -n tabm-gpu python=3.10 -y
conda activate tabm-gpu
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install "numpy<2" pandas scikit-learn tqdm matplotlib delu
```

验收（三项都必须满足）：

```powershell
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import tabm, rtdl_num_embeddings, delu; print('deps ok')"
python -m pytest tests -q
```

期望：版本号带 `+cu121`、`True`、`NVIDIA GeForce RTX 4060 Laptop GPU`；测试全绿。

导出环境快照（直接写到交付位置）：

```powershell
$yml = conda env export --no-builds | Select-String -NotMatch '^prefix:'
[System.IO.File]::WriteAllLines("$PWD\paper\configs\environment-gpu.yml", $yml)
[System.IO.File]::WriteAllLines("$PWD\paper\configs\gpu_info.txt", (nvidia-smi))
```

> 不要升级或复用本机的 `tabm`（CPU）环境；两边环境必须能分别回溯。

---

## 3. 实验总览

脚本：[`paper/scripts/run_gpu_matrix.py`](file:///f:/study/大三上/数据分析课设/Tabm/paper/scripts/run_gpu_matrix.py)

| 矩阵 | 目的 | 配置来源 | run 数 | 写入报告 |
|---|---|---|---|---|
| E10 | 硬件一致性（FP32）与 bf16 影响 | CPU 阶段冻结配置 | 18 + 6 | 新增小节"硬件一致性" |
| E11 | 官方全规模主复现 | 官方 `exp/{mlp,tabm}/<ds>/0-evaluation/0.toml` | 60 | 新章"全规模复现"主表 |
| E12 | 缩减代价拆解 r0→r3 | `configs/E3-tabm-<ds>.toml` 逐项恢复至官方 | 24 | 瀑布图 |
| E13 | 等参数量 MLP 对照 | 官方 `mlp` 配置加宽 | 27 | 4.3 节补充表 |
| E14 | lr × dropout 敏感性 | 官方 `tabm` 配置 | 36 | 热力图 |
| 合计 | | | **171（上限估算）** | |

> 171 只是上限估算，不是必须完成的硬指标。先跑 E10 实测耗时、显存峰值与稳定性，再决定 E11–E14 的实际范围；缩小矩阵时须事先写清理由与范围。

E14 默认只跑 seed 0/1（`--seeds` 里会被自动过滤），因为它是敏感性分析而非显著性检验。

所有 run 的目录约定：

```
paper/exp/reproduce/gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.toml
paper/exp/reproduce/gpu/<matrix>/<method>/<dataset>/<tag>/<seed>.log
paper/exp/reproduce/gpu/<matrix>/<method>/<dataset>/<tag>/<seed>/report.json
paper/results/gpu/<matrix>/runs.csv
paper/results/gpu/<matrix>/summary.csv
```

`tag` 的含义：E10 为 `fp32`/`bf16`；E11 为 `full`；E12 为 `r0`~`r3`；E13 为 `w2`/`w2.5`/`w3`（宽度倍数）；E14 为 `lr0.5_dr0.10` 形式。

---

## 4. 执行步骤

所有命令的工作目录是 `Tabm/paper`。按顺序执行，**每个阶段验收通过后再进入下一阶段**。

### 步骤 0：把分支指到 fork，而不是上游

上游 `yandex-research/tabm` 没有本项目的提交，只有 fork `hsq486/tabm` 才有。先确认远端：

```powershell
git -C .. remote -v
git -C .. branch -r
```

若列表里没有 `mine`（或没有指向 `hsq486/tabm` 的远端），补一个：

```powershell
git -C .. remote add mine https://github.com/hsq486/tabm.git
```

拉到 GPU 分支并切过去：

```powershell
git -C .. fetch mine experiment/gpu-fullscale
git -C .. checkout -B experiment/gpu-fullscale FETCH_HEAD
git -C .. log -1 --oneline
```

期望最后一行是 `ea7f3d04f feat(gpu): add the E10-E14 matrix runner for the second machine`，并且：

```powershell
Test-Path ..\paper\scripts\run_gpu_matrix.py   # 期望 True
```

若你克隆的本来就是 fork（`origin` 指向 `hsq486/tabm`），把上面的 `mine` 换成 `origin` 即可。

### 步骤 1：确认分支与提交

```powershell
git -C .. status --short --branch
git -C .. log -1 --oneline
```

期望：分支为 `experiment/gpu-fullscale`，HEAD 为 `ea7f3d04f`，工作区干净。台账里的 `commit` 取自运行时 HEAD，工作区必须干净，否则结果无法对应代码版本。若 `paper/data/` 未拷贝完整，此处的 `status` 会显示为未跟踪文件，属正常。

### 步骤 2：干跑，检查矩阵展开

```powershell
python scripts/run_gpu_matrix.py all --dry-run --seeds 0,1,2
```

期望最后一行：`171 runs`，以及 `finished: 171/171 ok`。任一路径或配置异常都应在这一步发现。

### 步骤 3：E10 硬件一致性

```powershell
python scripts/run_gpu_matrix.py e10 --seeds 0,1,2
```

完成后检查 `paper/results/gpu/e10/runs.csv`：24 行、`status` 全为 `ok`。

判据（报告口径，**不设硬性通过线**）：

- FP32 组（18 run）：逐 `(dataset, method, seed)` 配对 CPU 台账，报告四项——绝对差、相对差、分类准确率的百分点差、逐种子方向与方法排序是否变化。
- bf16 组（6 run）：与同配置 FP32 的差单独成表，并确认 `report.json` 或日志记录了实际使用的 dtype。
- 0.2% 与 1% 只作为异常排查的提示阈值：超过后先查配置、数据版本与数值精度，再说明它对结论的影响；只有方法差距远大于种子波动时才把排序变化当作实质证据。

### 步骤 4：E11 主复现（先 3 个数据集）

```powershell
python scripts/run_gpu_matrix.py e11 --seeds 0,1,2 --datasets california,churn,house
```

闸门检查（seed 0 与官方 `report.json` 对比）：

```powershell
python -c "import json,pathlib as P; o=P.Path('exp'); r=P.Path('exp/reproduce/gpu/e11'); [print(d, round(json.loads((o/'tabm'/d/'0-evaluation/0/report.json').read_text())['metrics']['test']['score'],6), round(json.loads((r/'tabm'/d/'full/0/report.json').read_text())['metrics']['test']['score'],6)) for d in ['california','churn','house']]"
```

参考值（官方）：california −0.441786、churn 0.8585、house −29876.04。这里**不设统一通过线**，按下述口径记录：

- 逐数据集列官方值、GPU 三种子均值/标准差、CPU 缩减结果与配置差异，说明方向一致性与效应量；
- 偏差较大时按数据版本（文件大小、行数）、torch/CUDA 版本、配置逐项排查，**不得通过调参追逐官方测试分数**；
- 出现方向翻转或量级异常时先停下，带回 `report.json`、日志和 `gpu_info.txt` 分析，再决定是否扩展十数据集。

### 步骤 5：E11 补齐 10 个数据集

```powershell
python scripts/run_gpu_matrix.py e11 --seeds 0,1,2
```

脚本会跳过已完成的 run，只补剩余 42 个。

### 步骤 6：E12 缩减代价

```powershell
python scripts/run_gpu_matrix.py e12 --seeds 0,1,2
```

产出 24 run：`r0`=CPU 阶段缩减配置，`r1`=+k32，`r2`=+3×400（house 取官方对应值），`r3`=+share=false 与官方 lr/dropout/weight_decay（即官方配置）。

判读：逐级列出 r0→r3 各自恢复了哪些设置（k、层数与宽度、权重共享、优化器参数）。性能**可能非单调**：每一级同时改动多个因素，因此只能描述配置变化与结果的关联，**不能表述为单因素因果**；回退结果如实保留，不平滑、不删除。若要声称某一因素的作用，需另设只改该因素的对照。

### 步骤 7：E13 等参数量对照

```powershell
python scripts/run_gpu_matrix.py e13 --seeds 0,1,2
```

宽度倍数：california 2.0/2.5/3.0，churn 0.22/0.26/0.30，house 1.5/2.0/2.5（基准为官方 MLP 的 `d_block`）。churn 的倍数小于 1 是刻意的：官方 MLP 为 6×752（2.85M 参数），官方 TabM 为 4×192（0.19M 参数），等参数对照必须把 MLP 调窄；否则三个点都会是 TabM 的 15~33 倍，参数比不可能落在 0.9~1.1。参数量取自 `exp/{mlp,tabm}/<ds>/0-evaluation/0/report.json` 的 `n_parameters`。

选取规则（必须在看到任何测试指标前冻结）：先按参数量公式离线计算三个候选宽度的参数总量，取与官方 TabM 参数量最接近的一组作为"等参数 MLP"，把选定 tag、参数比与匹配区间写进记录，之后才允许查看测试指标。若没有候选落在 0.9~1.1，如实报告最近的一组与偏差，**不得事后扩大候选范围直到找到有利对照**。其余两组保留为敏感性证据。

### 步骤 8：E14 超参敏感性

```powershell
python scripts/run_gpu_matrix.py e14 --seeds 0,1
```

9 个格点 × 2 数据集 × 2 种子 = 36 run。MLP 的分数不随 TabM 超参变化，直接使用 E11 的 MLP 结果作对照。

判读：用**验证集**指标判断格点表现与是否优于指定基线；测试集只用于最终冻结方案的呈现，不参与选格点或改判据。报告完整 9 格点（lr、dropout、种子、验证/测试指标）、方向稳定比例，并说明两个种子所能支持的有限结论。

### 步骤 9：汇总与打包

```powershell
python scripts/run_gpu_matrix.py all --dry-run --seeds 0,1,2   # 仅确认无遗漏
```

逐矩阵检查：

```powershell
Get-ChildItem paper/results/gpu -Recurse -Filter summary.csv
Get-ChildItem paper/results/gpu -Recurse -Filter runs.csv | ForEach-Object { $_.FullName; (Import-Csv $_ | Group-Object status | Select-Object Name,Count) }
```

---

## 5. 输出文件要求

| 路径 | 产生方式 | 必须满足 |
|---|---|---|
| `paper/exp/reproduce/gpu/.../<seed>.toml` | 脚本生成 | 不手工编辑；`seed` 与文件名一致；overrides 可见 |
| `paper/exp/reproduce/gpu/.../<seed>.log` | 重定向 | 非空；含 tqdm 进度与最终指标行 |
| `paper/exp/reproduce/gpu/.../<seed>/report.json` | `model.py` | 含 `metrics.test.score`、`n_parameters`、`best_step`、`config` |
| `paper/results/gpu/<matrix>/runs.csv` | 脚本追加 | 15 列（含 `command`）；UTF-8 无 BOM；`status` 全 `ok`；`report` 为仓库相对路径 |
| `paper/results/gpu/<matrix>/summary.csv` | 脚本汇总 | 每个 run 一行；按 `method,dataset,tag,seed` 可排序 |
| `paper/configs/environment-gpu.yml` | `conda env export` | 无 `prefix:` 行；含 torch 与 CUDA 版本 |
| `paper/configs/gpu_info.txt` | `nvidia-smi` | 含驱动版本、显存、GPU 名称 |

`runs.csv` 列定义：

```
timestamp,commit,matrix,method,dataset,tag,seed,device,amp,torch,
exit_code,duration_sec,status,report,command
```

禁止事项：

- 不用 `--force` 覆盖已完成且验收通过的 run；需要重跑时先说明原因并在台账追加而不是改写。
- 不手工修改 `summary.csv`；数字一律从 `report.json` 聚合。
- 不把测试集结果用于挑选超参数；E14 的格点选择只能看 `metrics.val`。

---

## 6. 交付检查（回到本机后逐条核对）

> 这里检查"是否留下了足够证据"，不设硬性的数值通过线。

| 项 | 必须留下的证据 |
|---|---|
| E10 | 18 个 FP32 配对表（绝对差、相对差、分类准确率百分点差、逐种子方向与排序变化）+ 6 个 bf16 与 FP32 的差值 + 实际 dtype 记录 |
| E11 | 10 数据集 × 2 方法 × 3 种子全部 ok；逐数据集列官方值、GPU 三种子均值/标准差、CPU 缩减值 |
| E12 | 24 run 全部 ok；每级恢复项清单 + 逐级结果 + 任何回退的如实记录 |
| E13 | 每个数据集三个候选的参数量与**查看测试指标前**冻结的选定 tag + 参数比 |
| E14 | 完整 9 格点（含验证/测试指标）+ 方向稳定比例 + 两种子局限说明 |
| 台账 | 各矩阵 `runs.csv` 行数等于该矩阵 run 数、0 个 `failed`、含 `command` 列 |
| 环境 | `environment-gpu.yml` 与 `gpu_info.txt` 已入库 |

---

## 7. 带回本机的内容

```
paper/scripts/run_gpu_matrix.py
paper/configs/environment-gpu.yml
paper/configs/gpu_info.txt
paper/results/gpu/**            （runs.csv + summary.csv）
paper/exp/reproduce/gpu/**      （*.toml + report.json + *.log）
```

建议打包为一个 zip，或直接在 GPU 机器上提交到同一分支并推送：

```powershell
git -C .. add paper/scripts paper/configs paper/results/gpu paper/exp/reproduce/gpu
git -C .. commit -m "chore(gpu): record the full-scale reproduction results"
git -C .. push
```

回报本机时至少给出：每个矩阵的 run 数/失败数、E11 seed0 与官方的最大相对差、E12 的四级分数、E13 的参数量匹配情况、E14 的符号稳定比例。

---

## 8. 常见问题

**显存不足（8GB）**：代码会在评估阶段自动减半 `eval_batch_size` 并打日志；训练阶段若 OOM，先降 `batch_size` 再重跑，**必须在报告里记录该改动**，否则与官方不可比。优先怀疑 `microsoft`、`higgs-small`、`covtype2`。

**AMP**：`amp = true` 且 CUDA 可用时自动用 bf16。E10 的 FP32 组必须 `amp = false`，这是唯一能"和 CPU 对齐"的设置；不要把两组混在一张表里。

**断点续跑**：直接重跑同一命令。脚本按 `report.json` 是否存在跳过，台账只追加。

**编码问题**：配置文件以 UTF-8 无 BOM 写入；日志用 UTF-8。若用记事本打开出现乱码，不要另存，直接用 VS Code。

**结果异常**：先看 `<seed>.log` 末尾 30 行，再看 `report.json` 里的 `epoch_size`、`best_step`。`best_step` 等于 `epoch_size × patience` 说明训练提前停止，属于超参不匹配的信号，要记录而不是隐藏。

**散热**：插电、性能模式、关闭休眠；不要在用电池时跑 E11，GPU 降频会让 `duration_sec` 失去意义。

---

## 9. 与本机报告的对应

| 产物 | 回填位置 |
|---|---|
| E10 对照表 | 新增"硬件一致性"小节，说明 CPU 结论非环境产物 |
| E11 主表 | 新增章"全规模复现"，含 10 数据集三列（官方/本机/CPU 缩减） |
| E12 四级 | 缩减代价瀑布图，改写附录 D 的"规模差异"行 |
| E13 | 4.3 参数效率补充"等参数量 MLP"一行 |
| E14 热力图 | 新增"超参敏感性"小节，支撑"优势不依赖精调" |
| 全部 | 摘要、结论、6.1/6.2 的定性表述同步更新 |
