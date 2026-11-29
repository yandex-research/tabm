# 贡献指南（CONTRIBUTING）

本项目为课程实践项目（2 人小组），遵循《课程期末项目 Python/GitHub 工程代码规范》。以下约定适用于后续所有改动。

## 分支与合并

- `main` 只保留可运行、可复现的版本；实验性改动在短分支进行，例如 `experiment/gpu-fullscale`。
- 合并前至少由另一位成员审阅 diff（口头或 PR 评论均可），确认不改变上游 `src/tabm.py` 的字节内容。

## 提交信息

使用 Conventional Commits 风格，一提交只做一件事：

```text
feat(e11): add GPU full-config runner for 9 datasets
fix(runner): avoid UTF-8 BOM in runs.csv ledger
docs(report): sync appendix G-I into docx
chore(ruff): exclude upstream modules from repo-wide lint
test(metrics): cover roc-auc key normalization
```

禁止使用「修改文档」「更新」这类无法定位范围的提交信息。

## 提交前自检

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
git diff -M b53fd7cf2 -- tabm.py src/tabm.py   # 只能是 similarity index 100% 的纯重命名
```

## 学术诚信

- 上游 `LICENSE`（Apache-2.0）与版权声明不得删除或替换。
- 不得修改 `src/tabm.py`、`src/lib/deep.py` 等上游核心实现；确有需要时，必须在 `docs/DECLARATION.md` 与报告 §3.8 同时登记为「上游文件修改」。
- 原始结果（`results/raw/**`）不得手工改写数值；汇总表必须由脚本从逐 run `report.json` 重建。
- 不得提交个人绝对路径、账号、密钥或隐私数据。

## 版本标签

交付版本打 `v1.0.0` 标签（`git tag -a v1.0.0 -m "course deliverable"`），标签内容须与报告、`README.md` 一致。
