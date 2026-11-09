# tools/test_save.py

import argparse
import os
import warnings
import json
from datetime import datetime
import numpy as np 
import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

import mmdet
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor

if mmdet.__version__ > '2.23.0':
    from mmdet.utils import setup_multi_processes
else:
    from mmdet3d.utils import setup_multi_processes

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


def parse_args():
    parser = argparse.ArgumentParser(description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='(Deprecated, please use --gpu-id) ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='id of gpu to use '
        '(only applicable to non-distributed testing)')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--no-aavt',
        action='store_true',
        help='Do not align after view transformer.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    
    # ✅ NEW: Add metric save directory option
    parser.add_argument(
        '--metric-dir',
        type=str,
        default='evaluation_metrics',
        help='directory to save evaluation metrics')
    
    # ✅ NEW: Add custom metric filename option
    parser.add_argument(
        '--metric-name',
        type=str,
        default=None,
        help='custom name for the metric file (without extension). '
             'If not provided, will auto-generate from config and checkpoint names. '
             'Example: --metric-name my_experiment_results')
    
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def save_metrics_to_file(metrics, config_name, checkpoint_name, metric_dir, metric_name=None):
    """
    Save evaluation metrics to a JSON file.
    """
    import numpy as np
    
    def convert_to_serializable(obj):
        """Convert numpy types to native Python types for JSON serialization."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_to_serializable(item) for item in obj)
        else:
            return obj
    
    # ✅ PARSE METRICS PROPERLY
    parsed_metrics = {}
    
    for key, value in metrics.items():
        if key == 'mIoU' and isinstance(value, (list, np.ndarray)):
            value_list = convert_to_serializable(value)
            
            # ✅ CORRECT: All values are per-class IoUs
            # The overall mIoU is computed separately and printed to console
            # It's the MEAN of these per-class values
            
            # ✅ Complete list of 18 nuScenes occupancy classes
            class_names = [
                'others',               # 0
                'barrier',              # 1
                'bicycle',              # 2
                'bus',                  # 3
                'car',                  # 4
                'construction_vehicle', # 5
                'motorcycle',           # 6
                'pedestrian',           # 7
                'traffic_cone',         # 8
                'trailer',              # 9
                'truck',                # 10
                'driveable_surface',    # 11
                'other_flat',           # 12
                'sidewalk',             # 13
                'terrain',              # 14
                'manmade',              # 15
                'vegetation',           # 16
                'free',                 # 17 ✅ This is the missing class!
            ]
            
            if len(value_list) == len(class_names):
                # Store per-class IoUs
                parsed_metrics['per_class_mIoU'] = value_list
                
                # Create detailed mapping
                parsed_metrics['per_class_mIoU_detailed'] = {
                    name: iou for name, iou in zip(class_names, value_list)
                }
                
                # ✅ Calculate the CORRECT overall mIoU
                # It's the mean of all per-class IoUs
                overall_miou = float(np.mean(value_list))
                parsed_metrics['overall_mIoU'] = overall_miou
                
                print(f"\n🔍 Per-class IoUs: {value_list}")
                print(f"🔍 Computed overall mIoU: {overall_miou:.4f} (mean of {len(value_list)} classes)")
                
            else:
                # Mismatch - just store raw values
                print(f"⚠️  WARNING: Expected {len(class_names)} classes, got {len(value_list)}")
                parsed_metrics['per_class_mIoU'] = value_list
                parsed_metrics['overall_mIoU'] = float(np.mean(value_list))
        else:
            parsed_metrics[key] = convert_to_serializable(value)
    
    # Create metric directory
    os.makedirs(metric_dir, exist_ok=True)
    
    # Determine filename
    if metric_name:
        filename = metric_name
        if filename.endswith('.json'):
            filename = filename[:-5]
        if filename.endswith('.txt'):
            filename = filename[:-4]
    else:
        config_basename = os.path.splitext(os.path.basename(config_name))[0]
        checkpoint_basename = os.path.splitext(os.path.basename(checkpoint_name))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{config_basename}_{checkpoint_basename}_{timestamp}"
    
    json_filepath = os.path.join(metric_dir, filename + '.json')
    txt_filepath = os.path.join(metric_dir, filename + '.txt')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    save_data = {
        'config': config_name,
        'checkpoint': checkpoint_name,
        'timestamp': timestamp,
        'metrics': parsed_metrics
    }
    
    # Save to JSON
    with open(json_filepath, 'w') as f:
        json.dump(save_data, f, indent=4)
    
    print(f"\n{'='*80}")
    print(f"📊 EVALUATION METRICS SAVED")
    print(f"{'='*80}")
    print(f"JSON: {json_filepath}")
    
    # ✅ IMPROVED TXT FORMATTING
    with open(txt_filepath, 'w') as f:
        f.write("="*80 + "\n")
        f.write("EVALUATION METRICS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Config: {config_name}\n")
        f.write(f"Checkpoint: {checkpoint_name}\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write("="*80 + "\n")
        f.write("METRICS\n")
        f.write("="*80 + "\n\n")
        
        # Write overall mIoU first if available
        if 'overall_mIoU' in parsed_metrics:
            f.write(f"Overall mIoU: {parsed_metrics['overall_mIoU']:.4f} ({parsed_metrics['overall_mIoU']*100:.2f}%)\n\n")
        
        # Write per-class details if available
        if 'per_class_mIoU_detailed' in parsed_metrics:
            f.write("Per-Class IoU:\n")
            f.write("-" * 80 + "\n")
            for class_name, iou in parsed_metrics['per_class_mIoU_detailed'].items():
                f.write(f"  {class_name:25s}: {iou:.4f} ({iou*100:.2f}%)\n")
            f.write("-" * 80 + "\n\n")
        
        # Write other metrics
        for key, value in parsed_metrics.items():
            if key not in ['overall_mIoU', 'per_class_mIoU_detailed', 'per_class_mIoU']:
                if isinstance(value, float):
                    f.write(f"{key}: {value:.4f}\n")
                else:
                    f.write(f"{key}: {value}\n")
    
    print(f"TXT:  {txt_filepath}")
    print(f"{'='*80}\n")
    
    # ✅ PRINT SUMMARY TO CONSOLE
    if 'overall_mIoU' in parsed_metrics:
        print(f"✅ Overall mIoU: {parsed_metrics['overall_mIoU']:.4f} ({parsed_metrics['overall_mIoU']*100:.2f}%)")
    
    return json_filepath
def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg = compat_cfg(cfg)

    # set multi-process settings
    setup_multi_processes(cfg)

    # import modules from plugin/xx, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                plg_lib = importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None

    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids[0:1]
        warnings.warn('`--gpu-ids` is deprecated, please use `--gpu-id`. '
                      'Because we only support single GPU mode in '
                      'non-distributed testing. Use the first GPU '
                      'in `gpu_ids` now.')
    else:
        cfg.gpu_ids = [args.gpu_id]

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    test_dataloader_default_args = dict(
        samples_per_gpu=1, workers_per_gpu=2, dist=distributed, shuffle=False)

    # in case the test dataset is concatenated
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    test_loader_cfg = {
        **test_dataloader_default_args,
        **cfg.data.get('test_dataloader', {})
    }

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    print("\n" + "🔍 " + "="*77)
    print("🔍 BUILDING TEST/VALIDATION DATASET")
    print("🔍 " + "="*77)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, **test_loader_cfg)

    # build the model and load checkpoint
    if not args.no_aavt:
        if '4D' in cfg.model.type:
            cfg.model.align_after_view_transfromation=True
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    if not distributed:
        model = MMDataParallel(model, device_ids=cfg.gpu_ids)
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = multi_gpu_test(model, data_loader, args.tmpdir,
                                 args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            mmcv.dump(outputs, args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            
            # ✅ Evaluate and get metrics
            metrics = dataset.evaluate(outputs, **eval_kwargs)
            
            # ✅ Save metrics to file with custom name
            save_metrics_to_file(
                metrics,
                args.config,
                args.checkpoint,
                args.metric_dir,
                args.metric_name  # ✅ Pass custom name
            )


if __name__ == '__main__':
    main()