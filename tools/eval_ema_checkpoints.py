# Copyright (c) OpenMMLab. All rights reserved.
"""Evaluate every `epoch_N_ema.pth` in a work_dir and write the results as a
NEW JSON log, in the exact same per-line schema mmcv's TextLoggerHook already
uses for validation records — so it is a drop-in input to
`tools/regen_val_miou_tf_log.py` (and any other tool that reads mmcv-style
log.json files) without changing a single line of that script.

Why this exists
----------------
The training-time log.json (e.g. `20260621_175809.log.json`) only contains
`{"mode": "val", "epoch": N, ..., "mIoU": X}` entries computed from the
REGULAR (non-EMA) weights, because `EvalHook` runs validation against
`runner.model` before `EMASwapHook` swaps in the EMA weights for that epoch
(swap happens in `after_train_epoch` at BELOW_NORMAL priority, i.e. after
`CheckpointHook`/`MEGVIIEMAHook` save both `epoch_N.pth` and
`epoch_N_ema.pth`, but the *validation* pass itself already ran on the
regular weights beforehand in most configs — see EMASwapHook's docstring for
the exact hook ordering). Since every epoch's EMA weights were saved to disk
as `epoch_N_ema.pth`, this script re-runs the identical evaluation
(`tools/test.py`'s code path: build model, `load_checkpoint`, `single_gpu_test`,
`dataset.evaluate(..., metric=['mIoU'])`) against each EMA checkpoint and
writes a SEPARATE log.json with the EMA mIoU values, so you get an
EMA-vs-epoch curve without touching the original log or re-running training.

Usage
-----
    python tools/eval_ema_checkpoints.py \\
        projects/configs/flashocc/flashocc-r50-full-noaug.py \\
        work_dirs_full/flashocc-r50-full-noaug \\
        --orig-log work_dirs_full/flashocc-r50-full-noaug/20260621_175809.log.json

Resumable: re-running skips epochs already present in --out unless
--overwrite is passed. Use --dry-run to preview which epochs would run
without touching the GPU.
"""
import argparse
import glob
import json
import os
import re
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model

import mmdet
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.datasets import replace_ImageToTensor

if mmdet.__version__ > '2.23.0':
    from mmdet.utils import setup_multi_processes
else:
    from mmdet3d.utils import setup_multi_processes

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


CKPT_RE = re.compile(r'^epoch_(\d+)_ema\.pth$')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate every epoch_N_ema.pth in a work_dir and write '
                    'a val/mIoU log.json matching the mmcv TextLoggerHook schema.'
    )
    parser.add_argument('config', help='config file used for training')
    parser.add_argument('work_dir', help='dir containing epoch_N_ema.pth files')
    parser.add_argument(
        '--out', default=None,
        help='output log.json path (default: <work_dir>/ema_val.log.json)')
    parser.add_argument(
        '--orig-log', nargs='+', default=None,
        help='one or more original training log.json files — if given, iter/lr '
            'are copied from the matching val entry for each epoch (cosmetic; '
            'not required for regen_val_miou_tf_log.py, which only needs '
            'mode/epoch/mIoU)')
    parser.add_argument(
        '--epochs', default='all',
        help='which epochs to evaluate: "all" (default, every epoch_*_ema.pth '
            'found), a single number, a range "1-24", or a comma list '
            '"1,5,10-12"')
    parser.add_argument(
        '--eval', type=str, nargs='+', default=['mIoU'],
        help='evaluation metric(s), same as tools/test.py --eval (default: mIoU)')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--fuse-conv-bn', action='store_true')
    parser.add_argument(
        '--no-aavt', action='store_true',
        help='do not align after view transformer (same flag as tools/test.py)')
    parser.add_argument(
        '--overwrite', action='store_true',
        help='re-evaluate epochs already present in --out instead of skipping them')
    parser.add_argument(
        '--dry-run', action='store_true',
        help='print which epochs/checkpoints would be evaluated and exit')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='override config settings, same syntax as tools/test.py')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def parse_epoch_spec(spec, available):
    """'all' | '24' | '1-24' | '1,5,10-12' -> sorted list of ints, filtered to `available`."""
    if spec == 'all':
        return sorted(available)
    wanted = set()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            lo, hi = part.split('-')
            wanted.update(range(int(lo), int(hi) + 1))
        else:
            wanted.add(int(part))
    return sorted(wanted & set(available))


def find_ema_checkpoints(work_dir):
    """{epoch_int: abs_path} for every epoch_N_ema.pth in work_dir."""
    found = {}
    for f in sorted(os.listdir(work_dir)):
        m = CKPT_RE.match(f)
        if m:
            found[int(m.group(1))] = os.path.join(work_dir, f)
    return found


def load_existing_epochs(out_path):
    """Epochs already present as a val/mIoU record in --out (for resuming)."""
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get('mode') == 'val' and 'mIoU' in rec and 'epoch' in rec:
                done.add(int(rec['epoch']))
    return done


def load_orig_meta(orig_log_paths):
    """epoch -> {'iter':, 'lr':} scraped from the original val entries, if given."""
    meta = {}
    if not orig_log_paths:
        return meta
    if isinstance(orig_log_paths, str):
        orig_log_paths = [orig_log_paths]

    for orig_log_path in orig_log_paths:
        if not orig_log_path:
            continue
        if not os.path.exists(orig_log_path):
            warnings.warn(f'orig log not found: {orig_log_path}')
            continue
        with open(orig_log_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get('mode') == 'val' and 'epoch' in rec:
                    epoch = int(rec['epoch'])
                    entry = meta.setdefault(epoch, {})
                    if 'iter' in rec:
                        entry['iter'] = rec['iter']
                    if 'lr' in rec:
                        entry['lr'] = rec['lr']
    return meta


def build_header(cfg, args, exp_name):
    """Best-effort mmcv-style header line (line 1). Non-fatal if it fails —
    regen_val_miou_tf_log.py doesn't require it; it's purely for consistency
    with the original log's shape when eyeballing the file."""
    try:
        env_info = '\n'.join(f'{k}: {v}' for k, v in mmcv.collect_env().items())
    except Exception:
        env_info = None
    header = {'seed': args.seed, 'exp_name': exp_name, 'ckpt_type': 'ema'}
    if env_info is not None:
        header['env_info'] = env_info
    try:
        header['config'] = cfg.pretty_text
    except Exception:
        pass
    return header


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)

    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir).split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)
        else:
            _module_dir = os.path.dirname(args.config).split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    cfg.gpu_ids = [args.gpu_id]

    ckpts = find_ema_checkpoints(args.work_dir)
    if not ckpts:
        raise FileNotFoundError(
            f'No epoch_N_ema.pth files found in {args.work_dir}')

    out_path = args.out or os.path.join(args.work_dir, 'ema_val.log.json')
    already_done = set() if args.overwrite else load_existing_epochs(out_path)
    orig_meta = load_orig_meta(args.orig_log)

    target_epochs = parse_epoch_spec(args.epochs, ckpts.keys())
    todo = [e for e in target_epochs if e not in already_done]

    print(f'[eval_ema] work_dir={args.work_dir}')
    print(f'[eval_ema] found {len(ckpts)} epoch_*_ema.pth: {sorted(ckpts)}')
    print(f'[eval_ema] target epochs (--epochs {args.epochs!r}): {target_epochs}')
    print(f'[eval_ema] already in {out_path}: {sorted(already_done)}')
    print(f'[eval_ema] will evaluate: {todo}')

    if args.dry_run:
        for e in todo:
            print(f'  [dry-run] epoch {e}: {ckpts[e]}')
        return

    if not todo:
        print('[eval_ema] nothing to do (all target epochs already present; '
              'use --overwrite to re-run).')
        return

    # --- build dataset/dataloader/model ONCE, reload weights per epoch -----
    test_dataloader_default_args = dict(
        samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    test_loader_cfg = {
        **test_dataloader_default_args,
        **cfg.data.get('test_dataloader', {})
    }

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, **test_loader_cfg)

    if not args.no_aavt and '4D' in cfg.model.type:
        cfg.model.align_after_view_transfromation = True
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)

    model_dp = MMDataParallel(model, device_ids=cfg.gpu_ids)

    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in ['interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule']:
        eval_kwargs.pop(key, None)
    eval_kwargs.update(dict(metric=args.eval))

    exp_name = os.path.basename(args.config)
    header_written = os.path.exists(out_path) and not args.overwrite
    with open(out_path, 'a') as out_f:
        if not header_written:
            out_f.write(json.dumps(build_header(cfg, args, exp_name)) + '\n')
            out_f.flush()

        fused = False
        for epoch in todo:
            ckpt_path = ckpts[epoch]
            print(f'\n[eval_ema] === epoch {epoch}: {ckpt_path} ===')
            checkpoint = load_checkpoint(model, ckpt_path, map_location='cpu')
            if args.fuse_conv_bn and not fused:
                # fuse_conv_bn merges Conv+BN into one layer in-place; it must
                # only run once — the fused architecture has no BN left to
                # re-fuse on later epochs (weights, not architecture, change
                # per epoch, so fusing once up front is correct for all of them).
                model_dp.module = fuse_conv_bn(model_dp.module)
                fused = True
            if 'CLASSES' in checkpoint.get('meta', {}):
                model_dp.module.CLASSES = checkpoint['meta']['CLASSES']
            else:
                model_dp.module.CLASSES = dataset.CLASSES
            if 'PALETTE' in checkpoint.get('meta', {}):
                model_dp.module.PALETTE = checkpoint['meta']['PALETTE']
            elif hasattr(dataset, 'PALETTE'):
                model_dp.module.PALETTE = dataset.PALETTE

            outputs = single_gpu_test(model_dp, data_loader)
            eval_res = dataset.evaluate(outputs, **eval_kwargs)
            print(f'[eval_ema] epoch {epoch} result: {eval_res}')

            record = {'mode': 'val', 'epoch': epoch, 'weights': 'ema'}
            meta = orig_meta.get(epoch, {})
            if 'iter' in meta:
                record['iter'] = meta['iter']
            if 'lr' in meta:
                record['lr'] = meta['lr']
            # Surface every metric evaluate() returned (usually just 'mIoU'),
            # guaranteeing an 'mIoU' key exists for regen_val_miou_tf_log.py.
            for k, v in eval_res.items():
                record[k] = float(v) if isinstance(v, (int, float)) else v
            if 'mIoU' not in record:
                warnings.warn(
                    f'epoch {epoch}: evaluate() returned no "mIoU" key '
                    f'({list(eval_res.keys())}); regen_val_miou_tf_log.py '
                    f'will skip this record.')

            out_f.write(json.dumps(record) + '\n')
            out_f.flush()

    print(f'\n[eval_ema] done. wrote {len(todo)} record(s) to {out_path}')
    print('[eval_ema] feed it to the existing tool unmodified, e.g.:')
    print(f'  python tools/regen_val_miou_tf_log.py {out_path} '
          f'{os.path.join(args.work_dir, "tf_logs_ema")} --tag val/mIoU_ema')


if __name__ == '__main__':
    main()
