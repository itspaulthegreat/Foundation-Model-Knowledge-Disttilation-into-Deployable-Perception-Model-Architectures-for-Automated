#!/usr/bin/env python3
"""
Generate comparison tables for validation mIoU from JSON training logs.
Supports multiple output formats: table, csv, json.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Tuple
import sys


def parse_log_file(log_path: Path) -> Dict[int, float]:
    """Extract validation mIoU values from JSON log file."""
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


def get_stats(data: Dict[int, float]) -> Dict:
    """Calculate statistics for mIoU data."""
    if not data:
        return {'final': None, 'avg': None, 'max': None, 'min': None, 'count': 0}
    
    values = list(data.values())
    epochs = sorted(data.keys())
    return {
        'final': data.get(max(epochs)) if epochs else None,
        'avg': sum(values) / len(values),
        'max': max(values),
        'min': min(values),
        'count': len(values),
        'max_epoch': max(epochs) if epochs else None,
    }


def print_table(experiments: Dict[str, Dict[int, float]]) -> None:
    """Print ASCII table comparison."""
    if not experiments:
        print("No data found!")
        return
    
    print("\n" + "=" * 100)
    print("VALIDATION mIoU COMPARISON TABLE")
    print("=" * 100)
    
    # Find all epochs
    all_epochs = sorted(set(epoch for data in experiments.values() for epoch in data.keys()))
    
    # Print header
    header = "Epoch" + "".join(f" | {name:>12}" for name in experiments.keys())
    print(header)
    print("-" * len(header))
    
    # Print rows
    for epoch in all_epochs:
        row = f"{epoch:5d}" + "".join(
            f" | {experiments[name].get(epoch, float('nan')):>12.4f}" 
            if epoch in experiments[name] else f" | {'—':>12}"
            for name in experiments.keys()
        )
        print(row)
    
    # Print statistics
    print("\n" + "=" * 100)
    print("STATISTICS")
    print("=" * 100)
    
    stat_header = "Metric" + "".join(f" | {name:>12}" for name in experiments.keys())
    print(stat_header)
    print("-" * len(stat_header))
    
    for metric in ['final', 'avg', 'max', 'min', 'count', 'max_epoch']:
        row = f"{metric:6s}" + "".join(
            f" | {str(get_stats(experiments[name]).get(metric, '—')):>12}"
            for name in experiments.keys()
        )
        print(row)
    
    print("=" * 100 + "\n")


def to_csv(experiments: Dict[str, Dict[int, float]]) -> str:
    """Generate CSV format."""
    if not experiments:
        return ""
    
    # Find all epochs
    all_epochs = sorted(set(epoch for data in experiments.values() for epoch in data.keys()))
    
    lines = []
    # Header
    lines.append("Epoch," + ",".join(experiments.keys()))
    
    # Data rows
    for epoch in all_epochs:
        row = [str(epoch)]
        for name in experiments.keys():
            value = experiments[name].get(epoch)
            row.append(str(value) if value is not None else "")
        lines.append(",".join(row))
    
    # Statistics rows
    lines.append("")
    lines.append("Metric," + ",".join(experiments.keys()))
    
    for metric in ['final', 'avg', 'max', 'min']:
        row = [metric]
        for name in experiments.keys():
            stats = get_stats(experiments[name])
            value = stats.get(metric)
            row.append(str(value) if value is not None else "")
        lines.append(",".join(row))
    
    return "\n".join(lines)


def to_json(experiments: Dict[str, Dict[int, float]]) -> str:
    """Generate JSON format."""
    output = {}
    for name, data in experiments.items():
        output[name] = {
            'data': {int(k): v for k, v in data.items()},
            'stats': get_stats(data),
        }
    return json.dumps(output, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description='Compare validation mIoU from training logs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Print table to terminal
  python3 plot_validation_miou_cli.py --experiments full_30 full_35
  
  # Save to CSV
  python3 plot_validation_miou_cli.py --experiments full_30 full_35 --output results.csv --format csv
  
  # Save to JSON
  python3 plot_validation_miou_cli.py --experiments full_30 full_35 --output results.json --format json
        """
    )
    
    parser.add_argument(
        '--experiments', 
        nargs='+', 
        required=True,
        help='Experiment names to compare'
    )
    parser.add_argument(
        '--base-dir',
        default='./work_dirs_full/allepochs_4_BS_LATEST/ImageNet',
        help='Base directory containing experiments'
    )
    parser.add_argument(
        '--output',
        help='Output file (if specified). Format determined by extension or --format flag'
    )
    parser.add_argument(
        '--format',
        choices=['table', 'csv', 'json'],
        default='table',
        help='Output format (default: table for terminal display)'
    )
    
    args = parser.parse_args()
    
    # Load data
    experiments = {}
    base_dir = Path(args.base_dir)
    
    for exp_name in args.experiments:
        exp_dir = base_dir / exp_name
        log_file = find_log_file(exp_dir)
        
        if log_file:
            data = parse_log_file(log_file)
            if data:
                experiments[exp_name] = data
                print(f"✓ {exp_name}: {len(data)} validation entries", file=sys.stderr)
            else:
                print(f"✗ {exp_name}: no validation data in log", file=sys.stderr)
        else:
            print(f"✗ {exp_name}: no log file found", file=sys.stderr)
    
    if not experiments:
        print("No data loaded!", file=sys.stderr)
        return 1
    
    # Determine output format
    output_format = args.format
    if args.output and not args.format:
        if args.output.endswith('.csv'):
            output_format = 'csv'
        elif args.output.endswith('.json'):
            output_format = 'json'
    
    # Generate output
    if output_format == 'csv':
        content = to_csv(experiments)
    elif output_format == 'json':
        content = to_json(experiments)
    else:
        # Table format (print directly)
        print_table(experiments)
        return 0
    
    # Write or print output
    if args.output:
        with open(args.output, 'w') as f:
            f.write(content)
        print(f"Saved to: {args.output}", file=sys.stderr)
    else:
        print(content)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
