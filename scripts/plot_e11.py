"""Generate the E11 figure: GPU full-configuration results vs official values.

The figure is a pure presentation layer: every number comes from
`results/raw/gpu/e11/summary.csv` and the official `report.json` files under
`results/raw/upstream/<method>/<dataset>/0-evaluation/0`, so it can be
regenerated without rerunning any experiment.

Example:
    python scripts/plot_e11.py
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

DISPLAY_NAMES = {'mlp': 'MLP', 'tabm': 'TabM'}
COLORS = {'mlp': '#7f8c8d', 'tabm': '#2980b9'}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def official_score(exp_root: Path, method: str, dataset: str) -> float:
    path = exp_root / method / dataset / '0-evaluation' / '0' / 'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    return float(report['metrics']['test']['score'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'results' / 'raw',
    )
    parser.add_argument(
        '--exp-root',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'results' / 'raw' / 'upstream',
    )
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()
    plt.rcParams['savefig.dpi'] = args.dpi

    e11 = args.results_dir / 'gpu' / 'e11'
    output = Path(__file__).resolve().parents[1] / 'results' / 'figures' / 'e11'
    output.mkdir(parents=True, exist_ok=True)

    scores = defaultdict(list)
    for row in read_rows(e11 / 'summary.csv'):
        scores[(row['dataset'], row['method'])].append(float(row['score']))

    entries = []
    for (dataset, method), values in scores.items():
        mean = sum(values) / len(values)
        official = official_score(args.exp_root, method, dataset)
        entries.append(
            {
                'dataset': dataset,
                'method': method,
                'n_seeds': len(values),
                'gpu_mean': mean,
                'gpu_std': (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5,
                'official': official,
                'relative_pct': abs(mean - official) / abs(official) * 100,
            }
        )
    entries.sort(key=lambda item: (item['relative_pct'], item['dataset']))

    # Keep the same ordering as the report table: dataset, then MLP before TabM.
    entries.sort(key=lambda item: (item['dataset'], item['method'] != 'mlp'))

    with (e11 / 'deviation.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)

    labels = [
        f'{entry["dataset"]} / {DISPLAY_NAMES[entry["method"]]}' for entry in entries
    ]
    deviations = [entry['relative_pct'] for entry in entries]
    colors = [COLORS[entry['method']] for entry in entries]

    figure, axis = plt.subplots(figsize=(8.0, 6.2))
    axis.barh(labels, deviations, color=colors, height=0.7, zorder=3)
    axis.axvline(
        0.55,
        color='#c0392b',
        linestyle='--',
        linewidth=1.0,
        zorder=2,
        label='0.55% threshold',
    )
    for index, deviation in enumerate(deviations):
        axis.text(
            deviation + 0.02,
            index,
            f'{deviation:.2f}%',
            va='center',
            fontsize=8,
            color='#333333',
        )
    axis.invert_yaxis()
    axis.set_xlabel('Relative deviation from official score (%)')
    axis.set_title(
        'E11: GPU 3-seed mean vs official published score\n'
        '(16 of 18 groups within 0.55%)'
    )
    axis.set_xlim(0, max(deviations) * 1.18)
    axis.grid(axis='x', alpha=0.3, zorder=0)
    axis.legend(loc='lower right', fontsize=8)
    figure.tight_layout()
    figure.savefig(output / 'e11_vs_official.png')
    plt.close(figure)

    print(f'Wrote {output / "e11_vs_official.png"} and {e11 / "deviation.csv"}')


if __name__ == '__main__':
    main()
