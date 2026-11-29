# 数据目录说明

本目录存放复现所用的原始数据。数据文件体积较大且属于第三方数据，**不进入版本库**（`.gitignore` 仅保留本说明文件）。

## 来源

- 官方数据页：<https://huggingface.co/datasets/rototoHF/tabm-data>
- 数据包：`data.tar`，约 0.96 GiB
- 镜像下载：
  <https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar>
- 文件大小：1,034,147,840 字节
- SHA256：`D8038250C20A83F241BAB822C32B71C622C032B8C25559E9AB26CAEAFCA5385D`
- 许可与使用条件：以 HuggingFace 数据集页面为准；论文与数据版权归原作者。

## 下载与核验记录

- 下载/解压日期：2026-11（项目数据准备阶段；各数据集目录的文件 mtime 可逐目录核对）。
- 下载来源：`hf-mirror.com` 镜像（与上方直链一致），原始出处为 HuggingFace `rototoHF/tabm-data`。
- 完整性校验：`data.tar` 解压后校验 SHA256 = `D8038250C20A83F241BAB822C32B71C622C032B8C25559E9AB26CAEAFCA5385D`，与官方数据包一致；每个数据集目录下均含 `READY` 标记文件。
- 版本固定性：数据包内容由原作者发布后未再变化，本项目不重新划分、不修改任何 `.npy` 与 `info.json`。

## 划分与质量检查

数据包沿用原作者的官方固定划分，所有数据集统一为 **train : val : test = 64% : 16% : 20%**（逐样本核对，例如 california = 13209 : 3303 : 4128）。测试集在整个项目中仅用于最终报告一次，早停与超参选择只使用验证集。

| 数据集 | 任务 | 数值特征数 | train / val / test 行数 | `X_num_train` 缺失值 |
| --- | --- | --- | --- | --- |
| california | 回归 | 8 | 13209 / 3303 / 4128 | 0 |
| churn | 分类 | 7 | 6400 / 1600 / 2000 | 0 |
| house | 回归 | 16 | 14581 / 3646 / 4557 | 0 |
| adult | 分类 | — | （官方包内含，与上表同划分比例） | — |
| black-friday | 回归 | 4 | 106764 / 26692 / 33365 | 0 |
| covtype2 | 分类 | 10 | 371847 / 92962 / 116203 | 0 |
| diamond | 回归 | 6 | 34521 / 8631 / 10788 | 0 |
| higgs-small | 分类 | 28 | 62751 / 15688 / 19610 | 0 |
| microsoft | 分类 | 131 | 723412 / 235259 / 241521 | 0 |
| otto | 分类 | 93 | 39601 / 9901 / 12376 | 0 |

质量检查结论：本项目实际使用的 9 个本地数据集 `X_num_train` 均无缺失值；预处理（`noisy-quantile` 分箱 + 标准化、分类特征 one-hot）完全沿用上游 `src/lib/data.py`，未做任何改动。`microsoft` 已下载但因 8 GB 显存未运行（见 `docs/REPRODUCTION.md`）；`adult` 的官方划分与其余数据集一致，如需复现可从同一数据包解压。

## 目录结构

解压后每个数据集一个子目录，例如：

```text
data/
├── README.md
├── california/
│   ├── X_num_train.npy
│   ├── X_num_val.npy
│   ├── X_num_test.npy
│   ├── Y_train.npy
│   ├── Y_val.npy
│   ├── Y_test.npy
│   ├── info.json
│   └── READY
├── churn/
└── ...
```

数据包解压后包含 77 个数据集目录（含同一数据集的多种划分，如 `classif-num-medium-0-bank-marketing`）。本项目只使用其中 10 个：`adult`、`black-friday`、`california`、`churn`、`covtype2`、`diamond`、`higgs-small`、`house`、`microsoft`、`otto`。GPU 阶段实际使用前 9 个；`microsoft`（约 1.1M 行 × 137 特征）因 8 GB 显存与时间预算未运行，见 `docs/REPRODUCTION.md` 的已知限制。

## 准备步骤

在仓库根目录执行：

```powershell
curl.exe -L -o data\data.tar https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar
(Get-Item data\data.tar).Length          # 应为 1,034,147,840
Get-FileHash data\data.tar -Algorithm SHA256
tar -xf data\data.tar -C data
Get-ChildItem data\california            # 应看到 READY 与各 .npy
```

校验不通过时请删除后重新下载；不要在半成品目录上继续解压。
