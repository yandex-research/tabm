# 贡献指南（CONTRIBUTING）

本项目是 TabM（ICLR 2025）的课程复现工程（2 人小组），在 fork `hsq486/tabm` 上开发，遵循《课程期末项目 Python/GitHub 工程代码规范》。
`main` 只保留可运行、可复现的版本；所有改动经分支 + PR 合入。

## 1. 分支策略

| 分支 | 用途 | 命名示例 |
| --- | --- | --- |
| `main` | 稳定、可演示、可验收 | `main` |
| `feature/` | 新增功能、新实验脚本 | `feature/14-gpu-e11` |
| `fix/` | 缺陷修复 | `fix/27-ledger-bom` |
| `docs/` | 文档修改 | `docs/contributing` |
| `experiment/` | 探索性实验，结论稳定后整理并合入 | `experiment/gpu-fullscale` |

约定：

- 从**最新 `main`** 开分支，分支生命周期不超过一个任务。
- 不要直接在 `main` 上提交。
- 合并前至少由另一位成员审阅 diff（口头或 PR 评论均可），确认不改变上游 `src/tabm.py` 的字节内容。
- 合并后**立即删除分支**（本地与远端）。

## 2. 提交信息

格式 `type(scope): summary`，`type` 取 `feat` / `fix` / `docs` / `test` / `refactor` / `perf` / `ci` / `chore`。

```text
feat(gpu): add the E10-E14 matrix runner for the second machine
fix(results): use repo-relative ledger paths and BOM-free CSV
docs(report): sync appendix G-I into docx
chore(ruff): exclude upstream modules from repo-wide lint
test(metrics): cover roc-auc key normalization
```

一次提交只解决一个逻辑问题；禁止 `update`、`修改一下`、`final`、「修改文档」「更新」这类无法定位范围的提交信息。

## 3. Pull Request

1. 有对应 Issue 时在正文写 `Closes #<编号>`。
2. 推送后创建 PR，标题写结果而不是动作。
3. 正文必填四项：变更内容、验证方法、结果影响、风险。
4. 等 CI（ruff + pytest）通过；实验相关 PR 附指标对比。
5. 合并方式统一用 Squash merge，合并后删除分支。

## 4. 提交前自检

```bash
conda activate tabm
python -m ruff check .                 # 与 CI 一致
python -m ruff format --check .
python -m pytest -q                    # 96 个用例
git diff -M b53fd7cf2 -- tabm.py src/tabm.py   # 只能是 similarity index 100% 的纯重命名
```

GPU 机器上的环境见 `environment-gpu.yml`，CPU 机器见 `docs/environment.md`。

## 5. 数据与产物

- `data/` 不进入 Git（`.gitignore` 中的 `data` 规则），按 `docs/REPRODUCTION.md` 第 2 节获取并校验 SHA256。
- `results/raw/runs/**/report.json` 与 `results/raw/**/runs.csv` 是实验证据，**要提交**。
- 中间 checkpoint、日志（`*.log`）、`data.tar` 不提交。
- 图表由脚本生成，提交脚本与指标表，不只提交图片。

## 6. 学术诚信

- 上游 `LICENSE`（Apache-2.0）与版权声明不得删除或替换。
- 不得修改 `src/tabm.py`、`src/lib/deep.py` 等上游核心实现；确有需要时，必须在 `docs/DECLARATION.md` 与报告 §3.8 同时登记为「上游文件修改」。
- 原始结果（`results/raw/**`）不得手工改写数值；汇总表必须由脚本从逐 run `report.json` 重建。
- 不得提交个人绝对路径、账号、密钥或隐私数据。

## 7. 版本标签

交付版本打 `v1.0.0` 标签（`git tag -a v1.0.0 -m "course deliverable"`），标签内容须与报告、`README.md` 一致。

## 8. 历史说明

- PR [#1](https://github.com/hsq486/tabm/pull/1)、[#2](https://github.com/hsq486/tabm/pull/2) 按上述流程合并，含 CI 记录。
- `acc2663f1`（5 种子主对比与 E8 标签噪声）是早期流程未固化时的本地合并，未走 PR；此后所有改动统一走分支 + PR + CI。
