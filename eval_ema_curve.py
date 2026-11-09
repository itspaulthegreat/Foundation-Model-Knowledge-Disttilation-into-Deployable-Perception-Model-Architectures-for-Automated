"""
Retroactively build an EMA mIoU-per-epoch TensorBoard curve.

For a given experiment work_dir, finds all epoch_*_ema.pth files,
runs the standard test on each, and writes results to:
    <work_dir>/tf_logs_ema/

Existing tf_logs/ is NEVER touched.

Usage (single experiment):
    python eval_ema_curve.py \
        work_dirs_full/allepochs_4_BS/full_e0E \
        work_dirs_full/allepochs_4_BS/full_e0E/0E-flashocc-r50-full-ufm-resize-baseline.py

Usage (multiple experiments at once):
    python eval_ema_curve.py \
        work_dirs_full/allepochs_4_BS/full_e0E \
        work_dirs_full/allepochs_4_BS/full_e0E/0E-flashocc-r50-full-ufm-resize-baseline.py \
        --also \
        work_dirs_full/allepochs_4_BS/full_e1 \
        work_dirs_full/allepochs_4_BS/full_e1/1-flashocc-r50-full-ufm-resize-baseline.py
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys


def find_ema_checkpoints(work_dir):
    pattern = os.path.join(work_dir, 'epoch_*_ema.pth')
    ckpts = glob.glob(pattern)

    def epoch_num(p):
        m = re.search(r'epoch_(\d+)_ema\.pth', os.path.basename(p))
        return int(m.group(1)) if m else -1

    return sorted(ckpts, key=epoch_num)


def find_config(work_dir):
    """Auto-detect the config .py saved in work_dir."""
    configs = glob.glob(os.path.join(work_dir, '*.py'))
    if configs:
        return configs[0]
    return None


def run_test(config, ckpt):
    """Run tools/test.py and return the per-class IoU dict + mIoU."""
    cmd = [
        sys.executable, '-u', 'tools/test.py',
        config, ckpt,
        '--eval', 'mIoU',
    ]
    print(f'\n  Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr

    metrics = {}
    # Parse lines like:  ===> car - IoU = 44.36
    for line in output.splitlines():
        m = re.search(r'===>\s+(\S+)\s+-\s+IoU\s+=\s+([\d.]+)', line)
        if m:
            metrics[m.group(1)] = float(m.group(2))
        # Parse mIoU line:  ===> mIoU of 6019 samples: 32.08
        m2 = re.search(r'mIoU of \d+ samples:\s+([\d.]+)', line)
        if m2:
            metrics['mIoU'] = float(m2.group(1))

    if 'mIoU' not in metrics:
        print('  WARNING: could not parse mIoU from output. Stdout:')
        print(output[-3000:])  # last 3000 chars

    return metrics


def write_tb(log_dir, epoch_results):
    """Write metrics dict {epoch: {name: val}} to TensorBoard event file."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        from tensorboardX import SummaryWriter

    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    for epoch, metrics in sorted(epoch_results.items()):
        for name, val in metrics.items():
            writer.add_scalar(f'ema_val/{name}', val, epoch)
    writer.close()
    print(f'\nTensorBoard logs written to: {log_dir}')


def process_experiment(work_dir, config):
    ckpts = find_ema_checkpoints(work_dir)
    if not ckpts:
        print(f'No _ema.pth files found in {work_dir}')
        return

    print(f'\n{"="*60}')
    print(f'Experiment: {work_dir}')
    print(f'Config:     {config}')
    print(f'Found {len(ckpts)} EMA checkpoints')
    print(f'{"="*60}')

    # Cache file so we can resume if interrupted
    cache_path = os.path.join(work_dir, 'ema_curve_cache.json')
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            epoch_results = {int(k): v for k, v in json.load(f).items()}
        print(f'Loaded {len(epoch_results)} cached results from {cache_path}')
    else:
        epoch_results = {}

    for ckpt in ckpts:
        epoch = int(re.search(r'epoch_(\d+)_ema\.pth', os.path.basename(ckpt)).group(1))
        if epoch in epoch_results:
            print(f'  Epoch {epoch:2d}: (cached) mIoU = {epoch_results[epoch].get("mIoU", "?"):.4f}')
            continue

        metrics = run_test(config, ckpt)
        epoch_results[epoch] = metrics

        # Save cache after each epoch so we can resume
        with open(cache_path, 'w') as f:
            json.dump(epoch_results, f, indent=2)

        if 'mIoU' in metrics:
            print(f'  Epoch {epoch:2d}: mIoU = {metrics["mIoU"]:.4f}')

    log_dir = os.path.join(work_dir, 'tf_logs_ema')
    write_tb(log_dir, epoch_results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work_dir', help='Experiment work_dir')
    parser.add_argument('config', nargs='?', default=None,
                        help='Config .py (auto-detected if not given)')
    parser.add_argument('--also', nargs='*', metavar='WORK_DIR_OR_CONFIG',
                        help='Additional pairs of work_dir config to process')
    args = parser.parse_args()

    # Build list of (work_dir, config) pairs
    pairs = []

    config = args.config or find_config(args.work_dir)
    if config is None:
        print(f'ERROR: No config found in {args.work_dir}. Pass it explicitly.')
        sys.exit(1)
    pairs.append((args.work_dir, config))

    if args.also:
        if len(args.also) % 2 != 0:
            print('ERROR: --also expects pairs of work_dir config')
            sys.exit(1)
        for i in range(0, len(args.also), 2):
            wd, cfg = args.also[i], args.also[i + 1]
            pairs.append((wd, cfg))

    for work_dir, config in pairs:
        process_experiment(work_dir, config)


if __name__ == '__main__':
    main()
