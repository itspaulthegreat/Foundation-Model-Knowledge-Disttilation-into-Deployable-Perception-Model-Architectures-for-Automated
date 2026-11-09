#!/usr/bin/env python3
"""Evaluate EMA checkpoints and write mIoU scalars to TensorBoard.

This script finds all `epoch_*_ema.pth` files in a work directory, runs
`tools/test.py` with `--eval mIoU` for each checkpoint, and writes the
resulting mIoU values into a TensorBoard event file.

Usage:
    python tools/eval_ema_miou_tf_log.py \
        work_dirs_full/allepochs_4_BS_LATEST/ImageNet/full_baseline_with_ckpnt \
        projects/configs/flashocc/flashocc-r50-full-noaug.py \
        --out-dir work_dirs_full/allepochs_4_BS_LATEST/ImageNet/full_baseline_with_ckpnt/tf_logs \
        --tag val/mIoU

If config is omitted, the script will auto-detect the first .py file in the
work directory.

The output TensorBoard folder is created if missing.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate EMA checkpoints and write mIoU values to TensorBoard.'
    )
    parser.add_argument(
        'work_dir',
        help='Directory containing epoch_*_ema.pth checkpoints and optionally a config .py file.',
    )
    parser.add_argument(
        'config',
        nargs='?', 
        default=None,
        help='Optional config .py file path. If omitted, the script auto-detects a config in work_dir.',
    )
    parser.add_argument(
        '--out-dir',
        default=None,
        help='Output directory for TensorBoard event file. Defaults to <work_dir>/tf_logs_ema.',
    )
    parser.add_argument(
        '--tag',
        default='val/mIoU',
        help='Scalar tag for the TensorBoard event (default: val/mIoU).',
    )
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Remove existing TensorBoard event files in the output directory before writing new ones.',
    )
    parser.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='GPU id to use when running tools/test.py.',
    )
    parser.add_argument(
        '--launcher',
        default='none',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        help='Launcher mode passed to tools/test.py (default: none).',
    )
    parser.add_argument(
        '--cache-file',
        default=None,
        help='Optional JSON cache file path to resume evaluation if interrupted.',
    )
    parser.add_argument(
        '--cuda-visible-devices',
        default=None,
        help='CUDA_VISIBLE_DEVICES value for the subprocess running tools/test.py.',
    )
    args, extra_args = parser.parse_known_args()
    args.extra_args = extra_args
    return args


def find_ema_checkpoints(work_dir: Path):
    pattern = str(work_dir / 'epoch_*_ema.pth')
    ckpts = list(map(Path, sorted(Path(work_dir).glob('epoch_*_ema.pth'))))

    def epoch_num(path: Path):
        match = re.search(r'epoch_(\d+)_ema\.pth$', path.name)
        return int(match.group(1)) if match else -1

    return sorted(ckpts, key=epoch_num)


def find_config(work_dir: Path):
    configs = sorted(work_dir.glob('*.py'))
    return configs[0] if configs else None


def run_test(test_script: Path, config: Path, checkpoint: Path, gpu_id: int, launcher: str, extra_args, cuda_visible_devices=None):
    cmd = [sys.executable, str(test_script), str(config), str(checkpoint), '--eval', 'mIoU', '--gpu-id', str(gpu_id), '--launcher', launcher]
    if extra_args:
        cmd += extra_args

    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(cuda_visible_devices)

    print(f'\nRunning: {" ".join(map(str, cmd))}')
    if cuda_visible_devices is not None:
        print(f'Using CUDA_VISIBLE_DEVICES={cuda_visible_devices}')

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    output = result.stdout + result.stderr

    if result.returncode != 0:
        print(f'ERROR: tools/test.py failed for checkpoint {checkpoint}', file=sys.stderr)
        print(output, file=sys.stderr)
        raise RuntimeError(f'tools/test.py failed for {checkpoint}')

    miou = parse_miou_from_output(output)
    if miou is None:
        print('WARNING: could not parse mIoU from test output. Last 80 lines:', file=sys.stderr)
        print('\n'.join(output.splitlines()[-80:]), file=sys.stderr)
        raise RuntimeError(f'Failed to parse mIoU from checkpoint {checkpoint}')

    return miou


def parse_miou_from_output(output: str):
    # Preferred output line format from the Occ evaluation helper:
    #   ===> mIoU of 6019 samples: 32.08
    match = re.search(r'mIoU of \d+ samples:\s*([\d.]+)', output)
    if match:
        return float(match.group(1))

    # Fallback to printed dict or JSON-like line
    match = re.search(r'["\']mIoU["\']\s*[:=]\s*([\d.]+)', output)
    if match:
        return float(match.group(1))

    return None


def write_tensorboard(out_dir: Path, epoch_mioup: dict, tag: str, clean: bool):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        from tensorboardX import SummaryWriter

    out_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for old in out_dir.glob('events.out.tfevents*'):
            old.unlink()

    with SummaryWriter(log_dir=str(out_dir)) as writer:
        for epoch in sorted(epoch_mioup.keys()):
            writer.add_scalar(tag, epoch_mioup[epoch], epoch)

    print(f'Wrote {len(epoch_mioup)} scalar entries to {out_dir}')


def load_cache(cache_file: Path):
    if cache_file.exists():
        with cache_file.open('r') as f:
            raw = json.load(f)
        return {int(k): float(v) for k, v in raw.items()}
    return {}


def save_cache(cache_file: Path, epoch_miou: dict):
    with cache_file.open('w') as f:
        json.dump({str(k): v for k, v in sorted(epoch_miou.items())}, f, indent=2)


def main():
    args = parse_args()
    work_dir = Path(args.work_dir).expanduser().resolve()
    if not work_dir.exists():
        raise FileNotFoundError(f'Work directory not found: {work_dir}')

    config_path = Path(args.config).expanduser().resolve() if args.config else None
    if config_path is None:
        config_path = find_config(work_dir)
        if config_path is None:
            raise FileNotFoundError(
                'No config file found in work_dir. Pass the config path explicitly.'
            )
        print(f'Auto-detected config: {config_path}')

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else work_dir / 'tf_logs_ema'
    test_script = Path(__file__).resolve().parent / 'test.py'
    if not test_script.exists():
        raise FileNotFoundError(f'Could not find tools/test.py at {test_script}')

    cache_file = Path(args.cache_file).expanduser().resolve() if args.cache_file else work_dir / 'ema_miou_cache.json'
    epoch_results = load_cache(cache_file) if cache_file else {}

    ckpts = find_ema_checkpoints(work_dir)
    if not ckpts:
        raise RuntimeError(f'No EMA checkpoints found in {work_dir}')

    print(f'Found {len(ckpts)} EMA checkpoints in {work_dir}')

    for ckpt in ckpts:
        epoch_match = re.search(r'epoch_(\d+)_ema\.pth$', ckpt.name)
        epoch = int(epoch_match.group(1)) if epoch_match else None
        if epoch is None:
            continue

        if epoch in epoch_results:
            print(f'Epoch {epoch:2d}: cached mIoU = {epoch_results[epoch]:.4f}')
            continue

        miou = run_test(
            test_script,
            config_path,
            ckpt,
            args.gpu_id,
            args.launcher,
            args.extra_args,
            cuda_visible_devices=args.cuda_visible_devices,
        )
        epoch_results[epoch] = miou
        if cache_file:
            save_cache(cache_file, epoch_results)
        print(f'Epoch {epoch:2d}: mIoU = {miou:.4f}')

    write_tensorboard(out_dir, epoch_results, args.tag, args.clean)

    if cache_file:
        print(f'Cached epoch results to {cache_file}')


if __name__ == '__main__':
    main()
