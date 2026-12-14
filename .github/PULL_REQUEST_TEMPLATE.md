## 变更说明

<!-- 一句话说明本 PR 做了什么、为什么 -->

## 影响范围

- [ ] 仅文档
- [ ] 脚本 / 测试
- [ ] 配置
- [ ] 触及上游文件（需在 `docs/DECLARATION.md` 与报告 §3.8 同步登记）

## 自检清单

- [ ] `python -m ruff check .` 通过
- [ ] `python -m ruff format --check .` 通过
- [ ] `python -m pytest -q` 通过（102 passed）
- [ ] `git diff -M b53fd7cf2 -- tabm.py src/tabm.py` 只显示纯重命名（无内容改动）
- [ ] 未提交个人绝对路径 / 密钥 / 数据集 / 权重
- [ ] 若改了 `results/raw/`，数值由脚本生成而非手工编辑

## 复现证据

<!-- 贴关键命令、exit code、产物路径或截图 -->
