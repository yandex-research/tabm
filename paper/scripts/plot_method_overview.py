# ruff: noqa: RUF001
"""Draw the self-made method/data-flow diagram used as Figure 1.

The diagram is conceptual: it describes the pipeline implemented by
`paper/bin/model.py` and the TabM forward pass from the paper's Section 3.3.
It contains no experimental numbers.

Example:
    python paper/scripts/plot_method_overview.py
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BOXES = {
    'data': (1.8, 4.55, '原始表格数据\n10 个数据集 · 官方划分'),
    'prep': (5.4, 4.55, '预处理\n分箱 · 标准化 · one-hot'),
    'backbone': (9.0, 4.55, '共享骨干 W\nn_blocks × d_block'),
    'heads': (12.6, 4.55, 'k 个预测头\nr_i, s_i, b_i'),
    'train': (12.6, 2.55, '训练\n同一 batch 联合反传'),
    'early': (9.0, 2.55, '验证集早停\npatience = 16'),
    'ens': (5.4, 2.55, '集成预测\nk 头平均'),
    'test': (5.4, 1.05, '测试集评价（一次）\nRMSE ↓ / Accuracy ↑'),
}
ARROWS = [
    ('data', 'prep'),
    ('prep', 'backbone'),
    ('backbone', 'heads'),
    ('heads', 'train'),
    ('train', 'early'),
    ('early', 'ens'),
    ('ens', 'test'),
]
WIDTH, HEIGHT = 3.0, 1.2


def main() -> None:
    output = Path(__file__).resolve().parents[1] / 'results' / 'figures'
    output.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(13.8, 5.6))
    axis.set_xlim(0, 14.6)
    axis.set_ylim(0.3, 6.2)
    axis.axis('off')

    for x, y, label in BOXES.values():
        box = FancyBboxPatch(
            (x - WIDTH / 2, y - HEIGHT / 2),
            WIDTH,
            HEIGHT,
            boxstyle='round,pad=0.12,rounding_size=0.12',
            linewidth=1.0,
            edgecolor='#2980b9',
            facecolor='#eaf2fb',
        )
        axis.add_patch(box)
        axis.text(x, y, label, ha='center', va='center', fontsize=10.0, color='#1b2631')

    for source, target in ARROWS:
        x1, y1, _ = BOXES[source]
        x2, y2, _ = BOXES[target]
        if y1 == y2:
            direction = 1 if x2 > x1 else -1
            start = (x1 + direction * (WIDTH / 2 + 0.15), y1)
            end = (x2 - direction * (WIDTH / 2 + 0.15), y2)
        else:
            direction = -1 if y2 < y1 else 1
            start = (x1, y1 + direction * (HEIGHT / 2 + 0.15))
            end = (x2, y2 - direction * (HEIGHT / 2 + 0.15))
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle='-|>',
            mutation_scale=16,
            linewidth=1.2,
            color='#566573',
            shrinkA=0,
            shrinkB=0,
        )
        axis.add_patch(arrow)

    figure.tight_layout()
    figure.savefig(output / 'method_overview.png', dpi=300)
    plt.close(figure)
    print(f'Wrote {output / "method_overview.png"}')


if __name__ == '__main__':
    main()
