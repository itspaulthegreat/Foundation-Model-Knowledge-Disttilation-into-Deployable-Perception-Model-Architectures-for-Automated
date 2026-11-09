import argparse
import json
import re
from pathlib import Path

MIOU_RE = re.compile(r'("mIoU"\s*:\s*)([+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Replace validation mIoU entries in training log JSON files with EMA mIoU values.'
    )
    parser.add_argument(
        '--log-json',
        nargs='+',
        required=True,
        help='One or more original training log JSON files containing val/mIoU records.'
    )
    parser.add_argument(
        '--ema-json',
        nargs='+',
        required=True,
        help='One or more EMA log JSON files containing val/mIoU records for EMA checkpoints.'
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='Directory to write replaced log files into. If omitted, files are written as <orig>.ema.json unless --inplace is set.',
    )
    parser.add_argument(
        '--inplace',
        action='store_true',
        help='Overwrite the original log JSON files in place after replacement.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print the epoch mapping and file actions without writing files.',
    )
    return parser.parse_args()


def load_epoch_miou_mapping(ema_files):
    mapping = {}
    duplicates = []
    for path in ema_files:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'EMA log file not found: {path}')
        with path.open('r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f'Invalid JSON in {path} at line {line_number}: {exc}'
                    )
                epoch = entry.get('epoch')
                if epoch is None:
                    continue
                if 'mIoU' not in entry:
                    continue
                if epoch in mapping:
                    duplicates.append((epoch, path))
                mapping[epoch] = float(entry['mIoU'])
    return mapping, duplicates


def format_miou_with_precision(original_value, new_value):
    text = str(original_value)
    match = re.search(r'\.(\d+)', text)
    if not match:
        return json.dumps(new_value, ensure_ascii=False)
    precision = len(match.group(1))
    formatted = f'{new_value:.{precision}f}'
    return formatted


def replace_miou_in_file(src_path, dst_path, epoch_to_miou):
    records_replaced = 0
    with src_path.open('r', encoding='utf-8') as src, dst_path.open('w', encoding='utf-8') as dst:
        for line_number, line in enumerate(src, start=1):
            line_stripped = line.rstrip('\n')
            if not line_stripped.strip():
                dst.write(line)
                continue
            try:
                record = json.loads(line_stripped)
            except json.JSONDecodeError:
                dst.write(line)
                continue

            if record.get('mode') == 'val' and 'epoch' in record and 'mIoU' in record:
                epoch = int(record['epoch'])
                if epoch in epoch_to_miou:
                    original_value = record['mIoU']
                    new_value = epoch_to_miou[epoch]
                    formatted_miou = format_miou_with_precision(original_value, new_value)
                    # Replace only the mIoU field text inside the original JSON line,
                    # preserving the exact formatting and decimal length.
                    def repl(match):
                        return match.group(1) + formatted_miou

                    line_replaced = MIOU_RE.sub(repl, line_stripped, count=1)
                    if line_replaced == line_stripped:
                        # Fallback if regex didn't match, write a canonical JSON line.
                        record['mIoU'] = new_value
                        line_replaced = json.dumps(record, ensure_ascii=False)
                    dst.write(line_replaced + '\n')
                    records_replaced += 1
                    continue
            dst.write(line)
    return records_replaced


def main():
    args = parse_args()
    if args.inplace and args.out_dir is not None:
        raise ValueError('Cannot use --inplace and --out-dir together.')

    epoch_to_miou, duplicates = load_epoch_miou_mapping(args.ema_json)
    if not epoch_to_miou:
        raise RuntimeError('No EMA mIoU entries were found in the provided EMA JSON file(s).')

    if args.dry_run:
        print('Loaded EMA epoch -> mIoU mapping:')
        for epoch in sorted(epoch_to_miou):
            print(f'  epoch {epoch}: {epoch_to_miou[epoch]}')
        if duplicates:
            print('\nDuplicate EMA epoch entries detected (last one wins):')
            for epoch, path in duplicates:
                print(f'  epoch {epoch} from {path}')

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    for src in args.log_json:
        src_path = Path(src)
        if not src_path.exists():
            raise FileNotFoundError(f'Input log file not found: {src_path}')

        if args.inplace:
            dst_path = src_path.with_suffix(src_path.suffix + '.tmp')
        elif args.out_dir is not None:
            dst_path = args.out_dir / src_path.name
        else:
            dst_path = src_path.with_name(src_path.stem + '.ema' + src_path.suffix)

        if args.dry_run:
            print(f'Would process {src_path} -> {dst_path}')
            continue

        replaced_count = replace_miou_in_file(src_path, dst_path, epoch_to_miou)
        print(f'Wrote {dst_path} ({replaced_count} val/mIoU records replaced).')

        if args.inplace:
            src_path.unlink()
            dst_path.rename(src_path)
            print(f'Overwrote {src_path} in place.')


if __name__ == '__main__':
    main()
