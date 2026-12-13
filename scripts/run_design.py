#!/usr/bin/env python3
"""Run the shared-model CLI with package paths and the bundled checkpoint."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--excel-path', default=str(ROOT / 'examples/pairs.csv'))
    parser.add_argument('--working-dir', default=str(ROOT / 'results/design'))
    parser.add_argument('--overlap-shared-checkpoint',
                        default=str(ROOT / 'data/checkpoints/guided/model_epoch_1.pth'))
    args, remaining = parser.parse_known_args()
    command = [sys.executable, str(ROOT / 'code/design/guided/run_overlap_cli.py')]
    for name, value in vars(args).items():
        command.extend(['--' + name.replace('_', '-'), str(Path(value).expanduser().resolve())])
    command.extend(['--no-auto-setup', *remaining])
    env = os.environ.copy()
    env.setdefault('TORCH_HOME', str(ROOT / 'data/predictors/torch'))
    env.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
