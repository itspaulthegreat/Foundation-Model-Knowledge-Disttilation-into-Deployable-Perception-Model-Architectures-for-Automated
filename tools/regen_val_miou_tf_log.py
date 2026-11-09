import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Regenerate val/mIoU TensorBoard scalars from a JSON training log.'
    )
    parser.add_argument(
        'log_json',
        type=Path,
        nargs='+',
        help='One or more JSON log files containing validation mIoU entries.'
    )
    parser.add_argument(
        'out_dir',
        type=Path,
        help='Output directory for the new TensorBoard event file.',
    )
    parser.add_argument(
        '--tag',
        default='val/mIoU',
        help='Scalar tag to write to TensorBoard (default: val/mIoU).'
    )
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Remove existing event files in out_dir before writing new ones.',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.clean:
        for old_file in args.out_dir.glob('events.out.tfevents*'):
            old_file.unlink()

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        raise ImportError('torch.utils.tensorboard is required to write event files.')

    entries = []
    seen_epochs = set()
    for log_json in args.log_json:
        if not log_json.exists():
            raise FileNotFoundError(f'Log file not found: {log_json}')
        with log_json.open('r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get('mode') == 'val' and 'mIoU' in record:
                    epoch = int(record.get('epoch', -1))
                    if epoch < 0:
                        continue
                    value = float(record['mIoU'])
                    if epoch in seen_epochs:
                        continue
                    seen_epochs.add(epoch)
                    entries.append((epoch, value))

    if not entries:
        raise RuntimeError(
            f'No validation mIoU entries found in {args.log_json}')

    entries.sort(key=lambda x: x[0])

    with SummaryWriter(log_dir=str(args.out_dir)) as writer:
        for epoch, value in entries:
            writer.add_scalar(args.tag, value, epoch)

    print(f'Wrote {len(entries)} {args.tag} entries to {args.out_dir}')
    if args.clean:
        print('Old TensorBoard event files were removed before writing.')
    print('Use TensorBoard on the parent folder or this folder directly.')