# TabM 参数高效集成复现（课程实践项目）

本仓库是《数据分析与数据挖掘实践》期末复现作业的完整交付包：在**无 CUDA 的 CPU 笔记本**与**单卡 8 GB GPU**上分两阶段复现 ICLR 2025 论文 TabM 的核心主张，并对每一步给出可回溯的配置、日志、台账与自动化测试。

---

## 1. 项目简介

### 1.1 复现对象

- 论文：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*
- 核心对象：TabM 及其变体（TabM、TabM-packed、TabM + 分段线性嵌入）
- 对照方法：官方调参 MLP、MLP†（带分段线性数值嵌入）

TabM 的核心思想是用一个共享骨干网络同时产生 k 个子模型的输出（BatchEnsemble 式参数高效集成），在不显著增加参数量的前提下获得集成的收益。本项目复现并检验四条主张：

| 编号 | 主张 | 本项目检验方式 |
| --- | --- | --- |
| C1 | 相同协议下 TabM 优于普通 MLP | CPU 3 数据集 × 5 种子 + GPU 9 数据集 × 3 种子 |
| C2 | 权重共享在参数更少时性能持平或更好 | TabM vs TabM-packed 参数量与指标对比 + 固定步数微基准 |
| C3 | 集成规模 k 增大带来收益 | k ∈ {1,2,4,8,16,32} 扫描 |
| C4 | 集成优于最好的单个子模型 | 集成预测 vs 单头预测的逐样本比较 |

### 1.2 项目定位与目标

- **可复跑**：从零创建环境、下载数据、按脚本生成全部结果，不依赖任何手工中间产物。
- **可追溯**：每条结果对应一个实际使用的 TOML、一份日志、一个 `report.json`，台账记录运行时 commit。
- **如实报告**：负结果、无法复现的模块与数值偏差全部保留并给出解释，不把缩减配置的结果冒充论文原配置。
- **完整覆盖 14 组实验**：E1–E14（另含 E0 预实验与 E3b 子实验），分 CPU 与 GPU 两个阶段。

### 1.3 实验规模

| 阶段 | 机器 | 配置规模 | 覆盖实验 | 训练 run |
| --- | --- | --- | --- | --- |
| CPU | 无 CUDA 的 Windows 11 笔记本 | 缩减骨干（k=8、2×256） | E0、E2、E3、E3b、E4、E5、E6、E7、E8、E9、E1 五种子 | 81（E0 的 3 次预实验不计入） |
| GPU | RTX 4060 Laptop 8 GB | 官方全规模配置（k=32、3×400 等）；E10 复测缩减配置 | E10、E11、E12、E13、E14 | 165 |

合计 **246 次训练 run**（CPU 81 + GPU 165）。其中 E5–E7、E9 为只读分析，不训练；E11 覆盖 9/10 个数据集（`microsoft` 未跑，原因见 §9）。E1 的 12 次即 E2/E3 追加的 seed 3/4，已包含在 CPU 81 内，不重复计数；E0 的 3 次预实验不进入统计。

### 1.4 仓库结构

```text
tabm/
├── src/
│   ├── tabm.py                 # 官方 TabM 包实现（未改动）
│   ├── tabm_reference.py       # E7 独立实现核验用的参考实现
│   ├── bin/model.py            # 训练入口（新增可选 label_noise）
│   ├── lib/                    # 数据、模型、训练工具（data.py 新增噪声函数）
│   ├── tools/                  # 上游数据/环境辅助脚本
│   ├── pixi.toml / pixi.lock / environment.yaml / pyproject.toml   # 上游工具链
├── configs/                    # 13 个冻结 TOML（与上游配置快照分离）
├── data/                       # 原始数据（不入库）+ README.md 数据卡
├── results/
│   ├── raw/                    # 汇总 CSV、逐 run 的 TOML/日志/report.json、上游官方结果
│   │   ├── runs/               # 本项目 E1–E14 的逐 run 输出
│   │   └── upstream/           # 上游官方 exp/ 结果（只读，供 E9/E11 对照）
│   └── figures/                # 报告与 README 使用的图
├── scripts/                    # 16 个运行器 / 分析 / 绘图脚本（含统一出图 make_figures.py）
├── tests/                      # 102 个自动化测试 + Markdown 代码块检查器
├── docs/                       # 复跑手册、环境记录、报告、GPU 记录、上游 README
├── notebooks/                  # 上游示例 notebook（tabm_demo.ipynb，已清理输出）
├── environment.yml / environment-gpu.yml
├── README.md / LICENSE / pyproject.toml / Makefile / uv.lock / .python-version
```

---

## 2. 原论文完整引用

Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling.* In The Thirteenth International Conference on Learning Representations (ICLR 2025). arXiv:2410.24210.

```bibtex
@inproceedings{gorishniy2025tabm,
  title     = {TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling},
  author    = {Gorishniy, Yury and Kotelnikov, Akim and Babenko, Artem},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2410.24210}
}
```

本项目复现基线为论文官方仓库 commit `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`，对应论文 ICLR 2025 正式版（arXiv v3）。

---

## 3. 官方资源链接

| 资源 | 地址 | 说明 |
| --- | --- | --- |
| 论文 | <https://arxiv.org/abs/2410.24210> | ICLR 2025，arXiv v3 |
| 官方代码 | <https://github.com/yandex-research/tabm> | Apache-2.0；本项目未改动核心 `src/tabm.py` |
| 本项目仓库（fork） | <https://github.com/hsq486/tabm> | 分支 `experiment/gpu-fullscale`；含两阶段配置、脚本、结果与文档 |
| 复现基线 | <https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c> | 本项目开始前的上游快照 |
| 官方数据页 | <https://huggingface.co/datasets/rototoHF/tabm-data> | 论文作者发布的数据包 |
| 数据直链 | <https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar> | 约 0.96 GiB |
| 国内镜像 | <https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar> | 本项目实际使用 |
| 许可 | 代码 Apache-2.0；数据与论文版权归原作者 | 原 `LICENSE` 原样保留；使用请引用原文 |

数据包 SHA256：

```text
D8038250C20A83F241BAB822C32B71C622C032B8C25559E9AB26CAEAFCA5385D
```

### 3.1 版权与使用范围

- **版权与许可证**：本仓库保留上游 `LICENSE`（Apache License 2.0）原文，未删除、未替换、未改名核心实现 `src/tabm.py`；新增的配置、脚本、测试与文档同样按 Apache-2.0 发布。`git diff -M b53fd7cf2 -- tabm.py src/tabm.py` 只输出 `similarity index 100%` 的纯重命名（内容零改动），可据此证明没有把原作者代码改名为自研实现。
- **使用范围**：本项目仅用于课程学习与研究性复现，不用于商业再分发，也不声称替代原论文或官方实现。引用本仓库时请同时引用原论文；数据的使用条件以 HuggingFace 数据集页面为准。
- **结果归属**：CPU/GPU 训练结果由本项目成员在自有机器上实际运行产生；上游仓库自带的官方训练产物未被冒充为本项目结果。

---

## 4. 环境依赖要求

### 4.1 操作系统

| 项目 | 要求 |
| --- | --- |
| 实测系统 | Windows 11 家庭中文版（10.0.26300），PowerShell 5.1 |
| 推荐 | Windows 10/11 + PowerShell 5.1 及以上 |
| 其它平台 | Linux/macOS 可运行核心 Python 流程，但 `scripts/*.ps1` 需改写为等价 shell 命令；本项目未在其它平台验证 |

### 4.2 Python 与核心框架

| 项目 | CPU 阶段（`tabm`） | GPU 阶段（`tabm-gpu`） |
| --- | --- | --- |
| Python | 3.10.22 | 3.10.22 |
| PyTorch | 2.0.1+cpu | 2.3.1+cu121 |
| numpy | 1.26.3 | 1.26.4 |
| scipy | 1.11.3 | 1.15.3 |
| scikit-learn | 1.3.1 | 1.7.2 |
| pandas | 2.1.1 | 2.3.3 |
| 精度 | FP32（AMP 自动关闭） | E11–E14 使用 AMP/bf16；E10 含 FP32 与 bf16 两组 |

说明：上游 `pyproject.toml` 声明 `requires-python >=3.9`，但本项目只在 Python 3.10 上验证；建议固定 3.10，避免与 torch 2.0/2.3 的未验证组合。两阶段环境必须分开，不能互相升级覆盖。

### 4.3 CUDA 与驱动

- GPU 阶段使用 PyTorch 官方 **cu121** wheel，CUDA 运行时随 wheel 安装，**无需单独安装 CUDA Toolkit**。
- NVIDIA 驱动需支持 CUDA 12.x；实测驱动 **555.97**（`nvidia-smi` 报告 CUDA 12.5）。
- CPU 阶段不需要任何 NVIDIA 驱动。

### 4.4 硬件配置

| 阶段 | 最低配置 | 推荐配置 | 说明 |
| --- | --- | --- | --- |
| CPU | 8 GB 内存、8 线程、约 10 GB 磁盘 | 16 GB 内存、14 线程、20 GB 磁盘 | 实测 Intel Core Ultra 5 125H（14 核 18 线程）、31.5 GB；E4 的 k=32 单次约 12.7 小时 |
| GPU | NVIDIA 显卡 ≥ 8 GB 显存、16 GB 内存、20 GB 磁盘 | RTX 4060 Laptop 8 GB 及以上 | 实测 RTX 4060 Laptop 8188 MiB、AMD Ryzen 7 8845H；E11 峰值显存 7868 MiB |

> 只有 CPU 也可以完成 E0–E9；E10–E14 使用官方全规模配置，在纯 CPU 上耗时不可接受，需 NVIDIA GPU。

---

## 5. 环境搭建与数据准备步骤

以下命令均从**仓库根目录**开始。

### 5.1 CPU 环境（E0–E9）

```powershell
conda create -n tabm python=3.10 -y
conda activate tabm

# 1) CPU 版 PyTorch
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu

# 2) 论文实验所需依赖（与 environment.yml 快照一致）
python -m pip install numpy==1.26.3 scipy==1.11.3 scikit-learn==1.3.1 pandas==2.1.1 `
  loguru==0.7.2 tqdm==4.66.1 tensorboard==2.15.2 tomli==2.0.1 tomli-w==1.0.0 optuna==3.3.0 `
  typing-extensions==4.8.0 delu==0.0.25 rtdl_num_embeddings==0.0.11 rtdl_revisiting_models==0.0.2

# 3) 出图与测试
python -m pip install matplotlib==3.10.9 pytest
```

说明：`src/bin/model.py` 直接使用仓库内的 `src/lib`，CPU 阶段不需要 `pip install -e .`；这与 CPU 环境快照中的 `rtdl_num_embeddings==0.0.11` 一致。

### 5.2 GPU 环境（E10–E14）

```powershell
conda create -n tabm-gpu python=3.10 -y
conda activate tabm-gpu

# 1) CUDA 12.1 版 PyTorch
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# 2) 以可编辑方式安装本仓库（同时安装 tabm 包依赖）
python -m pip install -e .

# 3) 补齐训练与出图依赖（与 environment-gpu.yml 快照一致）
python -m pip install numpy==1.26.4 scipy==1.15.3 scikit-learn==1.7.2 pandas==2.3.3 `
  tqdm matplotlib==3.10.9 delu==0.0.26 rtdl_num_embeddings==0.0.12 pytest
```

说明：GPU 环境对应 `environment-gpu.yml`；若 `pip install -e .` 拉取了更新的 `rtdl_num_embeddings`，第 3 步会将其固定回 0.0.12。

### 5.3 下载与放置数据（两个阶段共用一份）

```powershell
# 1) 下载（约 0.96 GiB；国内网络建议使用镜像）
curl.exe -L -o data\data.tar https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar

# 2) 校验：大小应为 1,034,147,840 字节，SHA256 应等于 §3 的值
(Get-Item data\data.tar).Length
Get-FileHash data\data.tar -Algorithm SHA256

# 3) 解压到 data
tar -xf data\data.tar -C data

# 4) 确认目录结构
Get-ChildItem data\california
```

解压后每个数据集形如 `data/<dataset>/{X_num_train.npy, X_num_val.npy, X_num_test.npy, Y_train.npy, Y_val.npy, Y_test.npy, info.json, READY}`。`data/` 已被 `.gitignore` 排除，不进入版本库。

### 5.4 环境自检

```powershell
# CPU
conda activate tabm
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest tests -q

# GPU
conda activate tabm-gpu
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import tabm, rtdl_num_embeddings, delu; print('deps ok')"
python -m pytest tests -q
```

预期：CPU 输出 `2.0.1+cpu False`；GPU 输出 `2.3.1+cu121 True NVIDIA GeForce RTX 4060 Laptop GPU`；两阶段测试均为 **102 passed**。

---

## 6. 完整执行命令

以下命令在**仓库根目录**执行。先设置解释器变量，避免脚本中的默认绝对路径与本机不一致：

```powershell
$py = (Get-Command python).Source
$env:OMP_NUM_THREADS="14"; $env:MKL_NUM_THREADS="14"   # CPU 阶段建议；按实际核心数调整
```

若 PowerShell 禁止运行脚本，先执行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 6.1 冒烟测试

```powershell
& $py src\bin\model.py results\raw\runs\debug\0.toml --force
```

作用：用官方 debug 配置跑通数据加载、训练、评估、报告生成全链路。约 24 秒，输出 `results/raw/runs/debug/0/{DONE,report.json}`，test RMSE 约 0.5487。

### 6.2 主实验（CPU 阶段，E0–E9）

```powershell
# E2 基线：MLP / MLP†，3 数据集 × 3 种子（约 39 分钟）
.\scripts\run_e2_baselines.ps1 -Python $py

# E3 主方法：TabM / TabM-packed，3 数据集 × 3 种子（约 68 分钟）
.\scripts\run_e3_main.ps1 -Python $py

# E3b 嵌入解混淆：TabM + 分段线性嵌入，3 数据集 × 3 种子（约 29 分钟）
.\scripts\run_e3b_plr.ps1 -Python $py

# E4 集成规模：k=1/2/4/8/16/32，2 数据集，seed=0（约 13 小时，k=32 占 12 小时 39 分）
.\scripts\run_e4_kablation.ps1 -Python $py

# E1 五种子主比较：为 E2 的 MLP、E3 的 TabM 追加 seed 3/4（约 32 分钟）
& $py scripts\run_extensions.py --python $py --part a

# E8 训练标签噪声：california，噪声 10%/20%，3 种子（约 55 分钟）
& $py scripts\run_extensions.py --python $py --part b

# 生成五种子与 E8 汇总表
& $py scripts\summarize_extensions.py
```

注意事项：

- 所有脚本幂等：已存在 `DONE` 的 run 会被跳过，可中断后续跑。
- `run_extensions.py` 的 `--python` 必须是解释器**绝对路径**，否则脚本会拒绝运行；`--part a` 只跑 E1，`--part b` 只跑 E8，省略则两者都跑。
- E4 极慢，若只关心主结论可跳过，直接使用仓库已入库的 `results/raw/E4/`。

### 6.3 评测与汇总分析

```powershell
# E5 固定步数微基准（合成负载，约 1 分钟）
& $py scripts\benchmark_efficiency.py

# E6 误差结构、校准与逐样本胜负（复用 E2/E3/E3b 的预测，约 10 秒）
& $py scripts\analyze_errors.py

# E7 独立实现与参数量闭式核验（约 5 秒）
& $py scripts\verify_implementation.py

# E9 把本项目效应量放到官方 10 数据集分布中（约 10 秒）
& $py scripts\locate_effect_size.py
```

说明：E6 读取 `results/raw/runs/**/predictions.npz`，该文件不入库；新克隆仓库需先完成 E2/E3/E3b 训练。`results/raw/comparison.csv` 为已入库的跨实验汇总，E6 出图与 E9 会读取它。

### 6.4 图表生成

```powershell
# E6 三张图：十分位误差、churn 校准、参数-误差关系
& $py scripts\plot_e6.py

# 图 1：CPU 阶段方法与参数量总览
& $py scripts\plot_method_overview.py
```

### 6.5 主实验与图表（GPU 阶段，E10–E14）

```powershell
conda activate tabm-gpu
$py = (Get-Command python).Source

# 0) 干跑：只校验矩阵展开与路径，不训练（应为 171 runs）
& $py scripts\run_gpu_matrix.py all --dry-run --seeds 0,1,2

# 1) E10 CPU/GPU 一致性 + bf16：24 run（约 15.5 分钟）
& $py scripts\run_gpu_matrix.py e10 --seeds 0,1,2

# 2) E11 官方全规模：先核心 3 数据集验收
& $py scripts\run_gpu_matrix.py e11 --seeds 0,1,2 --datasets california,churn,house

# 3) E11 其余 6 个数据集（务必显式列出，避免误跑 microsoft）
& $py scripts\run_gpu_matrix.py e11 --seeds 0,1,2 --datasets adult,black-friday,covtype2,diamond,higgs-small,otto

# 4) E12 缩减代价 r0→r3：24 run（约 30 分钟）
& $py scripts\run_gpu_matrix.py e12 --seeds 0,1,2

# 5) E13 等参数量 MLP 对照：27 run（约 14 分钟）
& $py scripts\run_gpu_matrix.py e13 --seeds 0,1,2

# 6) E14 超参敏感性：36 run（脚本自动只取 seed 0/1，约 40 分钟）
& $py scripts\run_gpu_matrix.py e14 --seeds 0,1

# 7) 图 2：GPU 全配置 vs 官方值
& $py scripts\plot_e11.py
```

注意事项：

- E11 不传 `--datasets` 会展开全部 10 个数据集（含 `microsoft`），单 run 预计 12–14 小时且 8 GB 显存不足；本项目只跑 9 个。
- `--seeds` 对 E14 会被脚本自动过滤为 `{0,1}`；`--datasets` 只对 E10/E11 生效。
- `--force` 会覆盖已有输出；正常续跑不要加。
- 运行器会把实际使用的 TOML 写到 `results/raw/runs/gpu/<matrix>/.../<seed>.toml`，不要手工编辑生成物。

### 6.6 单次运行模板

```powershell
& $py src\bin\model.py results\raw\runs\E3\tabm\california\0.toml --force
```

去掉 `--force` 时，若输出目录已有 `DONE` 则跳过。

---

## 7. 执行结果说明

指标口径：`report.json` 中 `metrics.test.score` 为「越大越好」，回归任务取负 RMSE，因此分析表中回归列均为负数；本 README 与报告在展示 RMSE 时已还原为正数。种子数：E1 为 5，E2/E3 的 MLP/TabM 为 5、MLP†/TabM-packed 为 3，E3b/E8 为 3，E4 为 1（探索性），E10–E13 为 3，E14 为 2。

### 7.1 命令耗时与产物对照

| 命令 | 预计耗时 | 主要输出 | 成功特征 |
| --- | --- | --- | --- |
| 冒烟 `src/bin/model.py results/raw/runs/debug/0.toml` | 约 24 秒 | `results/raw/runs/debug/0/report.json`、`DONE` | test RMSE ≈ 0.5487 |
| `run_e2_baselines.ps1` | 约 39 分钟（18 run） | `results/raw/E2/{runs,summary}.csv` | `runs.csv` 最终 24 行，全部 `status=ok` |
| `run_e3_main.ps1` | 约 68 分钟（18 run） | `results/raw/E3/{runs,summary}.csv` | `runs.csv` 最终 24 行 |
| `run_e3b_plr.ps1` | 约 29 分钟 | `results/raw/E3b/{runs,summary}.csv` | 9 行全 `ok` |
| `run_e4_kablation.ps1` | 约 13 小时 | `results/raw/E4/{runs,summary}.csv` | 12 行；k 越大耗时越陡 |
| `run_extensions.py --part a` | 约 32 分钟 | 追加到 `results/raw/E2/runs.csv` 与 `results/raw/E3/runs.csv`，汇总到 `results/raw/main5/` | `main5/summary.csv` 3 行，15/15 同向 |
| `run_extensions.py --part b` | 约 55 分钟 | `results/raw/E8/{runs,by_seed,summary}.csv` | 12 行全 `ok` |
| `summarize_extensions.py` | 少于 5 秒 | `results/raw/main5/{summary,by_seed,paired}.csv`、`results/raw/E8/{by_seed,summary}.csv` | 行数与种子数一致 |
| `benchmark_efficiency.py` | 约 1 分钟 | `results/raw/E5/benchmark.csv` | 4 行（plain、tabm-mini、tabm、tabm-packed） |
| `analyze_errors.py` | 约 10 秒 | `results/raw/E6/*.csv` | `summary.csv` 每数据集/方法一行 |
| `verify_implementation.py` | 约 5 秒 | `results/raw/E7/verification.csv` | 7 项检查，最大绝对差 0 |
| `locate_effect_size.py` | 约 10 秒 | `results/raw/E9/{official_effects,our_position}.csv`、`results/figures/E9_effect_size_distribution.png` | 本项目 3/3 落在官方分布内 |
| `plot_e6.py` | 少于 5 秒 | `results/figures/E6/*.png` | 3 张图生成 |
| `plot_method_overview.py` | 少于 5 秒 | `results/figures/method_overview.png` | 图 1 生成 |
| `run_gpu_matrix.py e10` | 约 15.5 分钟（932 s） | `results/raw/gpu/e10/{runs,summary}.csv`、`gpu_mem_e10.csv` | 24/24 `ok`，峰值显存 1322 MiB |
| `run_gpu_matrix.py e11`（核心 3 数据集） | 未单独计时（先验收） | 同上，先写入核心数据集的 18 行 | 18/18 `ok` 后再继续 |
| `run_gpu_matrix.py e11`（全量 9 数据集） | 约 11.3 小时（40,730 s） | `results/raw/gpu/e11/{runs,summary}.csv`、`results/figures/e11/` | 54/54 `ok`，峰值显存 7868 MiB |
| `run_gpu_matrix.py e12` | 约 30 分钟 | `results/raw/gpu/e12/{runs,summary}.csv` | 24/24 `ok` |
| `run_gpu_matrix.py e13` | 约 14 分钟 | `results/raw/gpu/e13/{runs,summary}.csv`、`frozen_selection.csv` | 27/27 `ok` |
| `run_gpu_matrix.py e14` | 约 40 分钟 | `results/raw/gpu/e14/{runs,summary}.csv` | 36/36 `ok` |
| `plot_e11.py` | 少于 5 秒 | `results/raw/gpu/e11/deviation.csv`、`results/figures/e11/e11_vs_official.png` | 18 行偏差表 + 图 2 |

注：E2/E3 的 24 行包含 E1 追加的 seed 3/4；若只运行 §6.2 的前两条命令而不跑 E1，台账分别为 18 行，这是预期行为。

### 7.2 关键预期数值

CPU 阶段（表中为 E2/E3 首轮 3 种子均值，括号内为标准差；MLP 与 TabM 的 5 种子值见下方 main5 行。house 为原始目标量纲）：

| 数据集 | MLP | MLP† | TabM | TabM-packed | TabM+嵌入 |
| --- | --- | --- | --- | --- | --- |
| california RMSE | 0.4968 (0.0084) | **0.4522** (0.0038) | 0.4711 (0.0046) | 0.4881 (0.0023) | **0.4419** (0.0008) |
| churn Accuracy | 0.8520 (0.0036) | 0.8600 (0.0018) | 0.8587 (0.0018) | 0.8570 (0.0023) | **0.8628** (0.0018) |
| house RMSE | 31005 (143) | 30912 (299) | 30798 (388) | **30720** (272) | 31304 (168) |

五种子主比较（`results/raw/main5/summary.csv`）：california +0.0242 [0.0203, 0.0283]、churn +0.0074 [0.0057, 0.0094]、house +285.6 [101.5, 469.7]，**15/15 种子同向**。

E4（单种子探索性）：california 从 k=1 的 0.48813 降到 k=8 的 0.47432，k=32 为 0.47190；k=16 与 k=8 几乎持平但耗时翻倍。

E8（california，3 种子均值）：TabM 干净 0.4711、10% 噪声 0.4703、20% 噪声 0.4776；MLP 对应 0.4968 / 0.4948 / 0.5037，两模型退化幅度相当。

E5：TabM 28.82 ms/step、65 千样本/秒；TabM-packed 20.11 ms/step、89 千样本/秒，即 CPU 上 TabM 每步慢 1.43×、推理慢 1.36×。

E7：7 项独立实现检查的最大绝对差均为 `0.000e+00`。

E9：官方 10/10 数据集上 TabM 优于 MLP；本项目 3/3 同向，位于官方分布的 60/40/20 百分位。

GPU 阶段：

- **E10**（CPU/GPU 一致性）：同配置同种子的种子均值相对差 0.06%~0.86%，单种子最大 2.57%；bf16 与 FP32 的 6 组差最大 2.60%，与种子波动同阶。
- **E11**（官方全规模）：18 组中 **16 组 ≤0.55%**（diamond 两行 1.42%/2.00%，绝对值约 0.0028，小于该组种子标准差）；MLP 与 TabM 的方法方向 **9/9 一致**；california MLP 的 GPU 值与 E10 的 bf16 组逐值相同。
- **E12**（缩减代价）：r0→r3 在 california 改善 6.2%、house 3.3%；r3 与 E11 的 `full` 逐值相同（6/6）；每级同时改动 k、层宽、共享方式与优化器，**不能按级单因素归因**。
- **E13**（等参数量）：三个数据集的实际参数量与冻结阶段公式预测完全一致（参数比 california 0.9032、churn 1.0138、house 1.0213）；参数对齐后 TabM 仍 **9/9 更好**。
- **E14**（超参敏感性）：测试极差 california 0.005419、churn 0.0035，与种子波动同阶；按验证集选点在测试集上的损失 0.001251 / 0.00175；两种子格点排序一致率 63.9% / 44.4%。

---

## 8. 修改说明（相对官方仓库）

### 8.1 修改的上游文件

| 文件 | 修改内容 | 原因与影响 |
| --- | --- | --- |
| `README.md` | 用本复现说明替换上游项目主页 | 上游 README 面向库用户；本文件面向课程复现，覆盖环境、数据、命令、结果、限制 |
| `.gitignore` | 新增 `results/raw/runs/**/*.log`、`summary.json` 白名单与 `results/raw/**/*.csv` 白名单；新增 `.ruff_cache/` | 让报告中的每个数字都能追溯到入库的逐 run 配置/日志/报告；权重、预测数组、tfevents 仍被排除 |
| `pyproject.toml` | 新增 `[tool.pytest.ini_options]` 与 `[tool.ruff]` 配置（排除上游实现与生成物） | 使 `python -m pytest tests -q` 在仓库根目录可直接运行，并使 `ruff check .` / `ruff format --check .` 全仓通过 |
| `src/pyproject.toml` | 在原有 ruff 配置中排除 `bin/`、`lib/`、`tabm.py` | 仓库级检查不再扫描上游实现；上游文件保持字节不变 |
| `src/bin/model.py` | 新增顶层可选配置 `label_noise`；在回归标签标准化后、仅对训练标签加噪；验证/测试标签保持干净；`report.json` 记录该值 | 支撑 E8 标签噪声实验，同时不改变早停与测试口径 |
| `src/lib/data.py` | 新增 `apply_train_label_noise()`：回归加高斯噪声、分类按概率翻转；使用独立 `PCG64(seed+1000003)`，不污染全局随机状态 | 保证噪声由 run seed 决定，且模型初始化与干净 run 保持一致 |
| `.python-version` | `3.9.21` → `3.10` | 与 `requires-python = ">=3.10,<3.12"`、CI 与两阶段环境一致；代码使用 `int \| None` 等 3.10 语法，3.9 会在导入时失败 |

核心实现 `src/tabm.py` **未修改**。由于本项目把上游根级 `tabm.py` 重排到 `src/`，直接用
`git diff b53fd7cf2 -- src/tabm.py` 会把新路径当作新增文件；请用识别重命名的命令验证：

```powershell
git diff -M b53fd7cf2 -- tabm.py src/tabm.py
```

输出只有 `similarity index 100%` / `rename from tabm.py` / `rename to src/tabm.py`，即内容零改动。
等价地，两个 blob 哈希相同也能证明：

```powershell
git hash-object src/tabm.py          # 当前文件
git rev-parse b53fd7cf2:tabm.py      # 上游快照；二者相同即字节一致
```

`src/lib/deep.py`、`src/bin/{go,tune,ensemble,evaluate}.py` 同样未改动。

### 8.2 新增的文件与目录

| 路径 | 内容 | 作用 |
| --- | --- | --- |
| `configs/*.toml` | 13 个冻结配置（E0 ×2、E3 ×3、E3-packed ×3、E3b ×3、E4 ×2） | 文件头注释标明官方来源与全部缩减项 |
| `environment.yml`、`environment-gpu.yml`、`gpu_info.txt` | 两阶段环境快照与 `nvidia-smi` 原始输出 | 环境可回溯；仅作参考，不建议一键 `conda env create`（含本机 prefix/本地包信息） |
| `docs/environment.md`、`README.md` | 环境记录、配置来源、逐实验结果 | 复现文档 |
| `scripts/{run_e2_baselines,run_e3_main,run_e3b_plr,run_e4_kablation}.ps1` | CPU 批量运行器（4 个） | 顺序执行、捕获日志、写台账、支持断点续跑 |
| `scripts/run_extensions.py` | E1 五种子与 E8 标签噪声 | 只追加 seed 3/4 与噪声条件，不重跑已有 run |
| `scripts/run_gpu_matrix.py` | GPU E10–E14 矩阵运行器 | 从冻结/官方配置派生，叠加 override，写台账与日志 |
| `scripts/summarize_extensions.py` | E1/E8 与阶段一汇总 | 生成 `main5/`、`E8/` 的 by_seed/summary/paired，以及由逐 run `report.json` 重建的 `E2/`、`E3/` summary |
| `scripts/benchmark_efficiency.py`、`analyze_errors.py`、`verify_implementation.py`、`locate_effect_size.py` | E5/E6/E7/E9 分析 | 只读分析，不重新训练 |
| `scripts/plot_e6.py`、`plot_method_overview.py`、`plot_e11.py`、`make_figures.py` | 图表 | 从 CSV 直接出图，`make_figures.py` 一条命令重建全部报告图 |
| `scripts/clean_tooling_failures.py` | 台账清理 | 分离 0 秒退出的启动器故障记录，不计入结论 |
| `tests/`（6 个文件，102 个用例） | 配置、指标、模型等价性、标签噪声、独立实现 | 防止配置漂移与实现回归 |
| `src/tabm_reference.py` | E7 用的独立参考实现（自写，非第三方） | 仅用于逐位核验，不参与任何训练或结果产出 |
| `src/bin/__init__.py` | 使 `bin` 成为合法 Python 包 | 支持 `python -m bin.model` 与 `python src/bin/model.py` 两种入口；上游脚本字节不变 |
| `.github/workflows/ci.yml` | 持续集成 | 安装依赖并运行 pytest/ruff |
| `docs/REPRODUCTION.md`、`docs/DECLARATION.md`、`docs/课程报告_终稿.md/.docx` | 复跑手册、诚信声明、课程报告 | 交付文档 |

**关于非官方实现**：本项目没有引入任何第三方非官方 TabM 实现。E7 的 `tabm_reference.py` 是本项目为核验目的手写的独立实现：它按论文公式重写 BatchEnsemble 适配器 `y[b,i,:] = ((x[b,:]⊙r_i)@Wᵀ)⊙s_i + b_i` 与参数量闭式，不导入官方集成层代码；把官方权重拷入后，k∈{1,2,4,8} 的前向输出与官方 `tabm.py` 最大绝对差为 `0.000e+00`。因此它只用于证明「我们对论文方法的理解与官方实现一致」，不替代官方实现，也不进入任何结论数值。

运行产物（`results/raw/runs/**` 的 TOML/日志/`report.json`/`summary.json`/`DONE`、`results/raw/**`）虽然入库，但它们是**结果**而非代码改动；`data/`、权重、预测数组、tfevents 不入库。

---

## 9. 常见问题与已知限制

### 9.1 已知限制

1. **`microsoft` 未运行**：官方配置为 TabM k=32、5×544、batch 1024、约 1.1M 行 × 137 特征；按 covtype2 吞吐外推单 run 约 12–14 小时、6 run 约 3 天，且 8 GB 显存不足。因此 E11 的结论范围是 **9/10 个数据集**，报告中不得声称覆盖全部 10 个。
2. **CPU 阶段使用缩减骨干**：主方法为 k=8、2×256、`share_training_batches=true`，绝对数值不可与论文 Figure 3 逐点对齐；CPU 结果只做同协议内部比较，官方配置的复现看 GPU 阶段 E11。
3. **两阶段数值不可直接混用**：torch 2.0.1+cpu 与 2.3.1+cu121、numpy/pandas/sklearn 版本均不同；E10 已量化该差异（种子均值 0.06%~0.86%，单种子最大 2.57%），需要跨平台比较时应以 E10 为误差边界。
4. **E12 不能按级单因素归因**：r0→r3 的每一级同时改动 k、层宽、权重共享与优化器；两级方向不稳（california r0→r1 仅 1/3 种子改善，house r2→r3 均值小于两级标准差）已如实记录。
5. **E13 的 california 匹配偏紧**：参数比 0.9032 贴近 0.9 下沿，是最不理想的一次匹配；报告需注明。
6. **E14 只有 2 个种子**：用于敏感性而非显著性检验，两种子格点排序一致率 63.9%/44.4%，不能据此替换官方配置。
7. **E3b 的 house 负结果**：官方嵌入超参针对 4×608 骨干调参，套到 2×256 后三个种子全部变差；这属于配置对骨干规模的敏感性，不能单独归因于嵌入模块。
8. **E4 为单种子探索性实验**：只用于确定 k 与观察饱和趋势，不作为统计证据。

### 9.2 常见问题

**Q1：E11 干跑显示 171 runs，但台账只有 165？**
A：171 包含 E11 的全部 10 个数据集（60 run）；实际运行显式排除了 `microsoft`，所以 E11 为 54 run，GPU 合计 165。

**Q2：为什么 CPU 与 GPU 的结果不一样？**
A：库版本、浮点路径与精度不同（CPU FP32，GPU 混合精度）。E10 专门量化了这一点；不要把两阶段数值当作可互换，跨阶段比较需附 E10 的误差范围。

**Q3：PowerShell 提示无法加载 `run_e2_baselines.ps1`？**
A：执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`，并确认已 `conda activate tabm`。

**Q4：脚本报 `Python executable not found`？**
A：脚本默认使用当前 `PATH` 中的 `python`。若需指定解释器，请显式传入 `-Python $py`（PS1）或 `--python $py`（`run_extensions.py`），其中 `$py = (Get-Command python).Source`。

**Q5：数据下载慢或 SHA256 不符？**
A：优先使用 `hf-mirror.com` 镜像；校验文件大小必须为 1,034,147,840 字节，SHA256 必须为 §3 的值。不符时删除后重新下载，不要解压到已有半成品目录。

**Q6：E6 报缺少预测文件？**
A：`predictions.npz` 被 `.gitignore` 排除。先重跑 E2、E3、E3b 生成预测，再运行 `analyze_errors.py`。

**Q7：GPU 显存不足（OOM）？**
A：确认显存 ≥8 GB、关闭其它占用 GPU 的程序；不要运行 `microsoft`；E11 峰值已达 7868 MiB，余量很小。

**Q8：训练中断后要重跑吗？**
A：不需要。各脚本检测 `DONE` 后跳过已完成 run；GPU 运行器不加 `--force` 即可续跑。

**Q9：Windows 上 Python 解释器启动即报 `UnicodeDecodeError: 'gbk'`？**
A：这是 `site-packages` 中存在指向含中文路径的 `.pth` 文件导致。删除或改名该 `.pth`，并尽量把仓库与 conda 环境放在纯 ASCII 路径下。

**Q10：`pip install -e .` 在 CPU 环境中把 `rtdl_num_embeddings` 升到 0.0.12 了？**
A：CPU 阶段不需要 `pip install -e .`；按 §5.1 安装 `0.0.11` 即可。GPU 阶段按 §5.2 使用 `-e .`（对应 0.0.12）。

**Q11：可以只跑其中一部分实验吗？**
A：可以。CPU 阶段各脚本相互独立；GPU 阶段按矩阵选择 `e10`–`e14`。但 E6/E9 依赖 E2/E3/E3b 的输出与 `results/raw/comparison.csv`，E12/E13/E14 的解释依赖 E11 的基线。

**Q12：如何确认复跑成功？**
A：逐项对照 §7 的耗时、产物路径与关键数值；同时运行 `python -m pytest tests -q`（应为 102 passed）与 `git diff b53fd7cf2 -- tabm.py`（应为空）。

**Q13：本仓库是否把官方代码改名后当成自己实现？**
A：没有。上游 `LICENSE`（Apache-2.0）原样保留，核心 `src/tabm.py` 与 `src/lib/deep.py` 等未改动，`git diff -M b53fd7cf2 -- tabm.py src/tabm.py` 仅显示 `similarity index 100%` 的纯重命名；本项目的改动仅限 §8.1 列出的 7 个文件，新增内容也按 Apache-2.0 发布。答辩时可逐条对照 §8 的文件清单与 `git log`。

---

## 10. 测试与代码检查命令

本仓库遵循课程指导书与工程规范要求，提供三类可直接运行的质量检查命令。所有命令均在仓库根目录执行，无需切换到子目录。

### 10.1 静态检查与格式化

```bash
# 仓库级静态检查（ruff，含 isort I、flake8-bugbear B 与 E/F/UPP/RUF/ARG）
python -m ruff check .

# 格式化检查（只报告、不改文件）
python -m ruff format --check .

# 应用格式化（改写项目 Python 文件）
python -m ruff format .
```

预期结果：**All checks passed!** 与 **25 files already formatted**。上游代码（`src/lib/`、`src/tabm.py`、`src/bin/{ensemble,evaluate,go,tune}.py`、`src/tools/`）在 `pyproject.toml` 的 `extend-exclude` 中明确排除，保持字节不变；`src/lib/__init__.py` 的 `from .deep import *` 是上游既有写法，用 `per-file-ignores` 豁免。

### 10.2 单元测试与端到端冒烟

```bash
# 102 个测试，覆盖配置、指标、模型等价性、标签噪声、独立实现与 Markdown 代码块
python -m pytest -q

# 其中的 E2E 冒烟训练（不跑大数据、不跑长训练，约 1 秒）
python src/bin/model.py results/raw/runs/debug/0.toml --force
```

预期结果：`102 passed`；冒烟训练生成 `results/raw/runs/debug/0/DONE` 与 `report.json`，exit code 0。

关于测试组织：规范建议的 `tests/unit`、`tests/integration` 分层在本项目中采用**扁平但按文件职责划分**的方式（`test_configs` / `test_metrics` / `test_label_noise` / `test_model_reference` / `test_independent_implementation` 为单元测试，`test_code_blocks` 为文档一致性检查）。原因是本项目 2 人小组、用例总数 102、单文件职责清晰，扁平结构更易定位与维护；这是规范中允许按项目规模裁剪的项，特此说明。

### 10.3 干净目录复跑验证

为验证仓库不依赖任何本地路径或环境缓存，项目组已在**全新临时目录**做过一次最小集合复跑：从仓库复制 `src/`、`configs/`、`results/raw/runs/debug/0.toml`、`data/california`、`pyproject.toml`、`README.md` 到一个临时目录，然后在该目录中运行：

```bash
python src/bin/model.py results/raw/runs/debug/0.toml --force
```

该命令 exit code 0、生成 `DONE` 标记与完整 `report.json`，证明：**① 入口脚本不依赖相对仓库根之外的 sys.path；② 配置中的数据路径是相对的；③ 仓库可在任何 Python 3.10 + tabm-gpu 依赖齐全的环境中直接运行**。相关证据见课程报告附录 F 的"干净目录复跑"一行。

---

## 11. 团队分工与贡献

本项目由两名成员在同一台笔记本（CPU 阶段）与同一台 GPU 机器（GPU 阶段）上协作完成。分工与可核查证据如下（详细矩阵见课程报告附录 I）：

| 工作包 | 主要负责人 | 协助方 | 可核查证据 |
| --- | --- | --- | --- |
| 论文阅读、复现协议、方法图 | 何水晴 | 董欣 | 课程报告 §2、图 1（`scripts/plot_method_overview.py`）、附录 B/C |
| 环境搭建、数据准备、测试脚手架 | 董欣 | 何水晴 | `environment.yml`、`tests/` 目录、`docs/environment.md` |
| CPU 阶段实验（E0–E9） | 何水晴 | 董欣 | `results/raw/runs/` CPU 目录下 81 个 run 台账 |
| GPU 阶段实验（E10–E14） | 董欣 | 何水晴 | `results/raw/runs/` GPU 目录下 165 个 run 台账 |
| 深入分析脚本与图表 | 董欣 | 何水晴 | `scripts/plot_e6.py`、`scripts/plot_e11.py`、`scripts/plot_method_overview.py` 等 |
| 报告撰写与润色 | 共同 | — | `docs/课程报告_终稿.md` 与两份 docx 终稿 |
| 代码卫生（ruff/pytest） | 董欣 | 何水晴 | `pyproject.toml`、`tests/`、`scripts/benchmark_efficiency.py` |
| 合规性修正（绝对路径、DECLARATION、raw results） | 共同 | — | `docs/DECLARATION.md`、`environment.yml`、`scripts/summarize_extensions.py` |

> 说明：贡献按"负责/协助/审阅"三级记录，只陈述事实、不要求平均分配。提交日志（`git log --all --author`）与各工作包下的脚本头注释可以交叉验证。

---

## 引用与致谢

如果本仓库对你的工作有帮助，请引用原论文：

```bibtex
@inproceedings{gorishniy2025tabm,
  title     = {TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling},
  author    = {Gorishniy, Yury and Kotelnikov, Akim and Babenko, Artem},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2410.24210}
}
```

代码基于 Yandex Research 的官方实现（Apache-2.0），数据由论文作者发布。本仓库仅新增课程复现所需的配置、脚本、测试、结果与文档，核心模型实现未改动。
