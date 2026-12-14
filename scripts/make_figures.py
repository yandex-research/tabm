"""Regenerate every figure used by the report from the committed CSVs.

Each plot script already reads from `results/raw/` and writes to
`results/figures/`; this file is the single, reviewable entry point so
that the figures can be rebuilt with one command instead of remembering
which `plot_*.py` to run.

Usage:
    python scripts/make_figures.py            # rebuild all figures
    python scripts/make_figures.py --only e6  # rebuild one group
    python scripts/make_figures.py --help

Figure groups and their producers:
    overview -> plot_method_overview.py -> results/figures/method_overview.png
    e6       -> plot_e6.py              -> results/figures/E6/*.png
    e9       -> locate_effect_size.py   -> results/figures/E9_*.png
    e11      -> plot_e11.py             -> results/figures/e11/*.png
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

GROUPS = {
    'overview': ('plot_method_overview.py', []),
    'e6': ('plot_e6.py', []),
    'e9': ('locate_effect_size.py', []),
    'e11': ('plot_e11.py', []),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--only',
        nargs='+',
        choices=sorted(GROUPS),
        help='Rebuild only the listed groups (default: all).',
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=200,
        help='Output DPI, forwarded to each plot script (default: 200).',
    )
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    groups = args.only if args.only else sorted(GROUPS)
    failures = []

    for name in groups:
        script, extra = GROUPS[name]
        cmd = [sys.executable, str(scripts_dir / script), *extra, f'--dpi={args.dpi}']
        print(f'[make_figures] {name}: {" ".join(cmd)}')
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        if proc.returncode != 0:
            failures.append(name)
            print(f'  FAILED (exit {proc.returncode})')
            print(proc.stderr[-1500:])
        else:
            print('  ok')

    if failures:
        print(f'\n[make_figures] failed groups: {failures}')
        return 1
    print('\n[make_figures] all figures rebuilt.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
