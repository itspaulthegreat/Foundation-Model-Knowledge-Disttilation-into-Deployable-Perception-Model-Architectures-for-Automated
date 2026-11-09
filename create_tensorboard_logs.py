#!/usr/bin/env python3
"""
Convert JSON training logs to TensorFlow event files (TensorBoard compatible).
Organizes experiments by groups: charts/group_name/experiment_name/tf_logs/

Usage:
    source .venv/bin/activate
    python3 create_tensorboard_logs.py --groups baseline distillation \
        --experiments full_30 full_35 full_11 full_28
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Tuple
import sys

try:
    import tensorflow as tf
    from tensorboard.plugins.scalar import metadata as scalar_metadata
except ImportError:
    print("ERROR: TensorFlow/TensorBoard not found. Run: source .venv/bin/activate")
    sys.exit(1)


def parse_log_file(log_path: Path) -> Dict[int, float]:
    """Extract validation mIoU values from JSON log file (epoch -> mIoU)."""
    miou_data = {}
    try:
        with open(log_path, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry.get('mode') == 'val' and 'mIoU' in entry:
                        epoch = entry.get('epoch', -1)
                        miou_data[epoch] = entry['mIoU']
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return {}
    return miou_data


def find_log_file(exp_dir: Path) -> Path:
    """Find the largest *.log.json file in experiment directory."""
    log_files = list(exp_dir.glob('*.log.json'))
    if not log_files:
        return None
    return max(log_files, key=lambda p: p.stat().st_size)


def create_tensorboard_logs(experiments: Dict[str, Tuple[str, Dict[int, float]]], 
                           charts_dir: Path) -> None:
    """
    Create TensorBoard event files organized by groups using TensorFlow's SummaryWriter.
    
    Args:
        experiments: {exp_name: (group_name, {epoch: mIoU})}
        charts_dir: Base charts directory
    """
    
    for exp_name, (group_name, miou_data) in experiments.items():
        if not miou_data:
            print(f"✗ {exp_name}: no data", file=sys.stderr)
            continue
        
        # Create folder structure: charts/group/experiment/tf_logs/
        exp_dir = charts_dir / group_name / exp_name / "tf_logs"
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Use TensorFlow's SummaryWriter
            writer = tf.summary.create_file_writer(str(exp_dir))
            
            with writer.as_default():
                # Write mIoU for each epoch
                for epoch in sorted(miou_data.keys()):
                    miou_value = miou_data[epoch]
                    # Use epoch as the step value
                    with tf.summary.record_if(True):
                        tf.summary.scalar('mIoU', miou_value, step=epoch)
            
            writer.close()
            
            print(f"✓ {group_name:15s} / {exp_name:15s} : {len(miou_data):3d} epochs → {exp_dir}", 
                  file=sys.stderr)
        
        except Exception as e:
            print(f"✗ {exp_name}: {e}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description='Create TensorBoard-compatible logs from training JSON logs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create logs and organize by groups
  python3 create_tensorboard_logs.py \\
      --groups baseline distillation \\
      --experiments full_30 full_11 full_35 \\
      --group-assignment baseline full_30 full_11 baseline full_35
  
  # Then view in TensorBoard:
  tensorboard --logdir=./charts

Output structure:
  charts/
    baseline/
      full_30/
        tf_logs/
          events.out.tfevents.*
      full_11/
        tf_logs/
          events.out.tfevents.*
    distillation/
      full_35/
        tf_logs/
          events.out.tfevents.*
        """
    )
    
    parser.add_argument(
        '--experiments', 
        nargs='+', 
        required=True,
        help='Experiment names to process'
    )
    parser.add_argument(
        '--groups',
        nargs='+',
        required=True,
        help='Group names to organize experiments into'
    )
    parser.add_argument(
        '--group-assignment',
        nargs='+',
        help='Assignment of each experiment to group. E.g., baseline full_30 baseline full_11 distill full_35'
    )
    parser.add_argument(
        '--base-dir',
        default='./work_dirs_full/allepochs_4_BS_LATEST/ImageNet',
        help='Base directory containing experiments'
    )
    parser.add_argument(
        '--charts-dir',
        default='./charts',
        help='Output directory for organized charts'
    )
    
    args = parser.parse_args()
    
    # Build experiment -> (group, data) mapping
    base_dir = Path(args.base_dir)
    charts_dir = Path(args.charts_dir)
    
    experiments = {}
    
    # Parse group assignments
    if args.group_assignment:
        # Format: group1 exp1 group1 exp2 group2 exp1 ...
        assignments = args.group_assignment
        if len(assignments) % 2 != 0:
            print("ERROR: --group-assignment must have even number of elements (group exp pairs)", 
                  file=sys.stderr)
            return 1
        
        for i in range(0, len(assignments), 2):
            group = assignments[i]
            exp_name = assignments[i + 1]
            if exp_name not in args.experiments:
                print(f"WARNING: {exp_name} not in experiments list", file=sys.stderr)
                continue
            
            exp_dir = base_dir / exp_name
            log_file = find_log_file(exp_dir)
            if log_file:
                data = parse_log_file(log_file)
                if data:
                    experiments[exp_name] = (group, data)
    else:
        # No assignment - use round-robin or first group
        group = args.groups[0]
        for exp_name in args.experiments:
            exp_dir = base_dir / exp_name
            log_file = find_log_file(exp_dir)
            if log_file:
                data = parse_log_file(log_file)
                if data:
                    experiments[exp_name] = (group, data)
    
    if not experiments:
        print("No experiments loaded!", file=sys.stderr)
        return 1
    
    print(f"\nCreating TensorBoard logs in: {charts_dir}/", file=sys.stderr)
    print("-" * 80, file=sys.stderr)
    
    # Create TensorFlow event files
    create_tensorboard_logs(experiments, charts_dir)
    
    print("-" * 80, file=sys.stderr)
    print(f"\n✓ TensorBoard logs created!", file=sys.stderr)
    print(f"\nView with:", file=sys.stderr)
    print(f"  source .venv/bin/activate", file=sys.stderr)
    print(f"  tensorboard --logdir=./charts", file=sys.stderr)
    print()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
