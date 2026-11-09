"""Walk a parent directory of config work-dirs (full_25, full_26, ...), and for
each one run `tools/test.py --eval mIoU` on the epoch_21_ema.pth and
epoch_24_ema.pth checkpoints (whichever exist), saving full stdout (including
per-class IoU lines) into a new file inside that config's folder.

Usage:
    python tools/eval_ema_epochs.py /path/to/parent_dir [--gpu 0]

Example:
    python tools/eval_ema_epochs.py RESULTS/work_dirs_full/allepochs_4_BS_LATEST --gpu 0
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

try:
    import hjson
except ImportError:
    hjson = None

EPOCHS = [21, 24]


def _parse_statuses_from_txt(out_file_txt):
    statuses = {}
    try:
        with open(out_file_txt, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except Exception:
        return statuses

    current_epoch = None
    current_data = None

    def _finish_epoch():
        nonlocal current_epoch, current_data
        if current_epoch is None or current_data is None:
            return
        existing = statuses.get(current_epoch)
        if existing is not None and existing.get('mIoU') is not None and current_data.get('mIoU') is None:
            current_epoch = None
            current_data = None
            return
        if 'status' not in current_data:
            current_data['status'] = 'Unknown'
        statuses[current_epoch] = current_data
        current_epoch = None
        current_data = None

    for line in lines:
        epoch_match = re.search(r'^\s*Epoch:\s*(\d+)\s*\(ema\)', line, re.IGNORECASE)
        if epoch_match:
            _finish_epoch()
            current_epoch = int(epoch_match.group(1))
            current_data = {'epoch': current_epoch}
            continue

        if current_epoch is None:
            continue

        if re.search(r'Status:\s*SKIPPED', line, re.IGNORECASE):
            current_data['status'] = 'Skipped'
            _finish_epoch()
            continue

        exit_match = re.search(r'Exit code:\s*(\d+)', line)
        if exit_match:
            code = int(exit_match.group(1))
            current_data['status'] = 'Done' if code == 0 else 'Failed'
            _finish_epoch()
            continue

        class_match = re.search(r'===>\s*(.+?)\s*-\s*IoU\s*=\s*([0-9.]+)', line)
        if class_match:
            name = class_match.group(1).strip()
            value = float(class_match.group(2))
            current_data.setdefault('per_class_iou', {})[name] = value
            continue

        miou_match = re.search(r'===>\s*mIoU of \d+ samples:\s*([0-9.]+)', line)
        if miou_match:
            current_data['mIoU'] = float(miou_match.group(1))
            continue

        dict_match = re.search(r"\{'mIoU'\s*:\s*([0-9.]+)\}", line)
        if dict_match:
            current_data['mIoU'] = float(dict_match.group(1))
            continue

    _finish_epoch()
    return statuses


def _parse_eval_stdout(stdout):
    per_class_iou = {}
    miou = None
    for line in stdout.splitlines():
        class_match = re.search(r'===>\s*(.+?)\s*-\s*IoU\s*=\s*([0-9.]+)', line)
        if class_match:
            per_class_iou[class_match.group(1).strip()] = float(class_match.group(2))
            continue
        miou_match = re.search(r'===>\s*mIoU of \d+ samples:\s*([0-9.]+)', line)
        if miou_match:
            miou = float(miou_match.group(1))
            continue
        dict_match = re.search(r"\{'mIoU'\s*:\s*([0-9.]+)\}", line)
        if dict_match:
            miou = float(dict_match.group(1))
            continue
    result = {}
    if per_class_iou:
        result['per_class_iou'] = per_class_iou
    if miou is not None:
        result['mIoU'] = miou
    return result


def _load_statuses(out_file_txt, out_file_json):
    statuses = {}
    if os.path.isfile(out_file_json):
        try:
            with open(out_file_json, 'r', encoding='utf-8') as f:
                data = hjson.load(f) if hjson is not None else json.load(f)
            for item in data:
                if not isinstance(item, dict):
                    continue
                if 'epoch' in item and 'status' in item:
                    statuses[int(item['epoch'])] = item
        except Exception:
            statuses = {}

    if os.path.isfile(out_file_txt):
        txt_statuses = _parse_statuses_from_txt(out_file_txt)
        for ep, status in txt_statuses.items():
            existing = statuses.get(ep, {})
            if existing.get('mIoU') is None:
                statuses[ep] = status

    if statuses and (not os.path.isfile(out_file_json) or not _compare_statuses_json(out_file_json, statuses)):
        _save_statuses(out_file_json, statuses)

    return statuses


def _compare_statuses_json(out_file_json, statuses):
    try:
        with open(out_file_json, 'r', encoding='utf-8') as f:
            data = hjson.load(f) if hjson is not None else json.load(f)
        existing = {int(item['epoch']): item for item in data if isinstance(item, dict) and 'epoch' in item and 'status' in item}
        return existing == statuses
    except Exception:
        return False


def _save_statuses(out_file_json, statuses):
    data = [statuses[ep] if isinstance(statuses[ep], dict) else {'epoch': int(ep), 'status': statuses[ep]} for ep in sorted(statuses)]
    try:
        with open(out_file_json, 'w', encoding='utf-8') as f:
            if hjson is not None:
                f.write(hjson.dumps(data, indent=2))
            else:
                json.dump(data, f, indent=2)
            f.write('\n')
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent_dir', help='directory containing full_XX folders')
    parser.add_argument('--gpu', default='0', help='CUDA device id to use')
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_py = os.path.join(repo_root, 'tools', 'test.py')
    if not os.path.isfile(test_py):
        print(f'ERROR: could not find tools/test.py at {test_py}', file=sys.stderr)
        sys.exit(1)

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = args.gpu

    cfg_dirs = sorted(d for d in glob.glob(os.path.join(args.parent_dir, 'full_*')) if os.path.isdir(d))
    if not cfg_dirs:
        print(f'No full_* folders found under {args.parent_dir}', file=sys.stderr)
        sys.exit(1)

    for cfg_dir in cfg_dirs:
        name = os.path.basename(cfg_dir)

        py_files = sorted(glob.glob(os.path.join(cfg_dir, '*.py')))
        if not py_files:
            print(f'[{name}] SKIP: no config .py file found')
            continue
        if len(py_files) > 1:
            print(f'[{name}] WARNING: multiple .py files found, using the first: {py_files[0]}')
        cfg_file = py_files[0]

        out_file_txt = os.path.join(cfg_dir, 'percls_eval_results.txt')
        out_file_json = os.path.join(cfg_dir, 'percls_eval.json')
        statuses = _load_statuses(out_file_txt, out_file_json)

        with open(out_file_txt, 'a', encoding='utf-8') as f:
            for ep in EPOCHS:
                if statuses.get(ep, {}).get('mIoU') is not None:
                    print(f'[{name}] epoch {ep}: SKIP (already evaluated)')
                    continue

                ckpt = os.path.join(cfg_dir, f'epoch_{ep}_ema.pth')

                if not os.path.isfile(ckpt):
                    print(f'[{name}] epoch {ep}: SKIP (no epoch_{ep}_ema.pth)')
                    f.write('====================================================\n')
                    f.write(f'Config:     {name}\n')
                    f.write(f'Epoch:      {ep} (ema)\n')
                    f.write(f'Checkpoint: {ckpt}\n')
                    f.write('Status:     SKIPPED (checkpoint not found)\n')
                    f.write('====================================================\n\n')
                    f.flush()
                    statuses[ep] = {'epoch': ep, 'status': 'Skipped'}
                    _save_statuses(out_file_json, statuses)
                    continue

                print(f'[{name}] epoch {ep}: running eval on {os.path.basename(ckpt)} ...')
                f.write('====================================================\n')
                f.write(f'Config:     {name}\n')
                f.write(f'Epoch:      {ep} (ema)\n')
                f.write(f'Checkpoint: {ckpt}\n')
                f.write(f'Config file: {cfg_file}\n')
                f.write('====================================================\n')
                f.flush()

                result = subprocess.run(
                    [sys.executable, test_py, cfg_file, ckpt, '--eval', 'mIoU'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                )
                f.write(result.stdout)
                f.write('----------------------------------------------------\n')
                f.write(f'Exit code: {result.returncode}\n\n')
                f.flush()

                if result.returncode != 0:
                    print(f'[{name}] epoch {ep}: FAILED (exit {result.returncode}) - see {out_file_txt}')
                    statuses[ep] = {'epoch': ep, 'status': 'Failed'}
                else:
                    parsed = _parse_eval_stdout(result.stdout)
                    entry = {'epoch': ep, 'status': 'Done'}
                    if 'per_class_iou' in parsed:
                        entry['per_class_iou'] = parsed['per_class_iou']
                    if 'mIoU' in parsed:
                        entry['mIoU'] = parsed['mIoU']
                    print(f'[{name}] epoch {ep}: done')
                    statuses[ep] = entry
                _save_statuses(out_file_json, statuses)

    print('All done. Results saved as percls_eval_results.txt inside each config folder.')


if __name__ == '__main__':
    main()
