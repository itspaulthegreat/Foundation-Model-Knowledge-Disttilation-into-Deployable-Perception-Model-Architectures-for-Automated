# projects/mmdet3d_plugin/datasets/nuscenes_dataset_occ.py

# Copyright (c) OpenMMLab. All rights reserved.
import os
import mmcv
import torch
import cv2
import numpy as np
from tqdm import tqdm

from mmdet3d.datasets import DATASETS
from .nuscenes_dataset_bevdet import NuScenesDatasetBEVDet as NuScenesDataset
from ..core.evaluation.occ_metrics import Metric_mIoU, Metric_FScore
from .ego_pose_dataset import EgoPoseDataset
from torch.utils.data import DataLoader
import torch
import glob


colors_map = np.array(
    [
        [0,   0,   0, 255],  # 0 undefined
        [255, 158, 0, 255],  # 1 car  orange
        [0, 0, 230, 255],    # 2 pedestrian  Blue
        [47, 79, 79, 255],   # 3 sign  Darkslategrey
        [220, 20, 60, 255],  # 4 CYCLIST  Crimson
        [255, 69, 0, 255],   # 5 traiffic_light  Orangered
        [255, 140, 0, 255],  # 6 pole  Darkorange
        [233, 150, 70, 255], # 7 construction_cone  Darksalmon
        [255, 61, 99, 255],  # 8 bycycle  Red
        [112, 128, 144, 255],# 9 motorcycle  Slategrey
        [222, 184, 135, 255],# 10 building Burlywood
        [0, 175, 0, 255],    # 11 vegetation  Green
        [165, 42, 42, 255],  # 12 trunk  nuTonomy green
        [0, 207, 191, 255],  # 13 curb, road, lane_marker, other_ground
        [75, 0, 75, 255], # 14 walkable, sidewalk
        [255, 0, 0, 255], # 15 unobsrvd
        [0, 0, 0, 0],  # 16 undefined
        [0, 0, 0, 0],  # 16 undefined
    ])


@DATASETS.register_module()
class NuScenesDatasetOccpancy(NuScenesDataset):
    def __init__(self, max_scene=None, data_fraction=1.0, data_fraction_seed=42,
                 labeled_fraction=1.0, labeled_fraction_seed=0,
                 scene_fraction=1.0, scene_fraction_seed=42,
                 labeled_scene_fraction=None, labeled_scene_fraction_seed=0,
                 devkit_scene_split=None, devkit_version='v1.0-trainval',
                 **kwargs):
        """
        Args:
            max_scene (str, optional): Maximum scene name to include.
            data_fraction (float): Fraction of training samples to USE (removes rest).
                                   Default 1.0 = full dataset.
            data_fraction_seed (int): Seed for data_fraction subsampling.
            labeled_fraction (float): Fraction of loaded samples that have occupancy GT
                                      labels active during training.  The remaining
                                      (1 - labeled_fraction) samples are treated as
                                      "unlabeled" — they still contribute depth
                                      distillation loss but NOT occupancy head loss.
                                      Default 1.0 = all samples labeled (fully supervised,
                                      backward compatible).
            labeled_fraction_seed (int): Seed for labeled subset selection. Default 0.
            scene_fraction (float): Fraction of training scenes to keep.
                                    Applied before data_fraction.
            scene_fraction_seed (int): Seed for scene_fraction subsampling.
            labeled_scene_fraction (float|None): Fraction of loaded scenes that are
                                                 labeled for occupancy supervision.
                                                 If set, this takes precedence over
                                                 labeled_fraction and creates a scene-
                                                 consistent labeled/unlabeled split.
            labeled_scene_fraction_seed (int): Seed for labeled scene subset selection.
            devkit_scene_split (str|None): Optional split name from
                                           nuscenes.utils.splits, e.g.
                                           'train', 'train_detect',
                                           'train_track', 'val', 'mini_train'.
                                           If provided, data_infos are filtered
                                           to scenes in this split BEFORE all
                                           other fraction-based filtering.
            devkit_version (str): NuScenes version used only when resolving
                                  custom split names via devkit. Default
                                  'v1.0-trainval'.
        """
        self.max_scene = max_scene
        self.data_fraction = float(data_fraction)
        self.data_fraction_seed = int(data_fraction_seed)
        self.labeled_fraction = float(labeled_fraction)
        self.labeled_fraction_seed = int(labeled_fraction_seed)
        self.scene_fraction = float(scene_fraction)
        self.scene_fraction_seed = int(scene_fraction_seed)
        self.labeled_scene_fraction = (
            None if labeled_scene_fraction is None else float(labeled_scene_fraction)
        )
        self.labeled_scene_fraction_seed = int(labeled_scene_fraction_seed)
        self.devkit_scene_split = devkit_scene_split
        self.devkit_version = devkit_version
        self._labeled_indices = None  # filled in load_annotations
        super().__init__(**kwargs)
        
        # ✅ ADD THIS LINE: Print scene statistics immediately after loading
        self.print_scene_statistics()
    
    # ✅ ADD THIS ENTIRE METHOD
    def print_scene_statistics(self):
        """Print detailed statistics about loaded scenes."""
        from collections import Counter
        
        # Extract scene names from data_infos
        scene_names = []
        for info in self.data_infos:
            scene_name = info.get('scene_name', None)
            if scene_name is None and 'occ_path' in info:
                scene_parts = [part for part in info['occ_path'].split('/') 
                             if 'scene-' in part]
                if scene_parts:
                    scene_name = scene_parts[0]
            if scene_name:
                scene_names.append(scene_name)
        
        scene_counter = Counter(scene_names)
        unique_scenes = sorted(set(scene_names))
        
        print("\n" + "="*80)
        print("📊 DATASET SCENE STATISTICS")
        print("="*80)
        print(f"Dataset Type: {self.__class__.__name__}")
        
        # Get ann_file name safely
        ann_file = getattr(self, 'ann_file', 'UNKNOWN')
        if isinstance(ann_file, str):
            ann_file = os.path.basename(ann_file)
        print(f"Annotation File: {ann_file}")
        
        print(f"Total Samples: {len(self.data_infos)}")
        print(f"Unique Scenes: {len(unique_scenes)}")
        
        if unique_scenes:
            print(f"Scene Range: {unique_scenes[0]} → {unique_scenes[-1]}")
        
        if self.max_scene:
            print(f"⚠️  FILTERED by max_scene: {self.max_scene}")
        
        if self.data_fraction < 1.0:
            print(f"⚠️  LOW-REGIME: data_fraction={self.data_fraction:.2f} (seed={self.data_fraction_seed})")
        
        print(f"\n📋 ALL SCENES ({len(unique_scenes)} total):")
        for i, scene in enumerate(unique_scenes, 1):
            sample_count = scene_counter[scene]
            print(f"  [{i:3d}] {scene:15s} ({sample_count:3d} samples)")
        
        print("="*80 + "\n")
    
    def load_annotations(self, ann_file):
        """Load annotations from the specified file."""
        def _extract_scene_name(info):
            scene_name = info.get('scene_name', None)
            if scene_name is None and 'occ_path' in info:
                scene_parts = [part for part in info['occ_path'].split('/')
                               if 'scene-' in part]
                if scene_parts:
                    scene_name = scene_parts[0]
            return scene_name

        # ✅ ALWAYS respect the provided ann_file
        data_infos = super().load_annotations(ann_file)

        # Optional: filter by explicit nuScenes-devkit split name.
        # This uses official split lists from nuscenes.utils.splits.
        if self.devkit_scene_split is not None:
            try:
                from nuscenes.utils import splits as nusc_splits

                # Newer devkit API supports predefined + custom split names.
                if hasattr(nusc_splits, 'get_scenes_of_split'):
                    from nuscenes.nuscenes import NuScenes

                    nusc = NuScenes(
                        version=self.devkit_version,
                        dataroot=self.data_root,
                        verbose=False,
                    )
                    split_scene_names = nusc_splits.get_scenes_of_split(
                        split_name=self.devkit_scene_split,
                        nusc=nusc,
                        verbose=False,
                    )
                    if hasattr(nusc_splits, 'is_predefined_split'):
                        split_kind = (
                            'predefined'
                            if nusc_splits.is_predefined_split(self.devkit_scene_split)
                            else 'custom'
                        )
                    else:
                        split_kind = 'predefined_or_custom'
                else:
                    # Older devkit API: only predefined hard-coded splits.
                    split_map = nusc_splits.create_splits_scenes(verbose=False)
                    if self.devkit_scene_split not in split_map:
                        raise ValueError(
                            f"Split '{self.devkit_scene_split}' not found in this nuscenes-devkit version. "
                            f"Available predefined splits: {sorted(split_map.keys())}"
                        )
                    split_scene_names = split_map[self.devkit_scene_split]
                    split_kind = 'predefined'
            except Exception as e:
                raise ValueError(
                    f"Failed to resolve devkit_scene_split={self.devkit_scene_split}. "
                    f"Error: {e}"
                )

            split_scene_set = set(split_scene_names)
            n_before = len(data_infos)
            data_infos = [
                info for info in data_infos
                if _extract_scene_name(info) in split_scene_set
            ]
            print(f"\n{'='*60}")
            print(f"[DevkitSplit] Applied devkit_scene_split={self.devkit_scene_split} ({split_kind})")
            print(f"[DevkitSplit] Samples: {n_before} -> {len(data_infos)}")
            print(f"[DevkitSplit] Scenes in split list: {len(split_scene_set)}")
            print(f"{'='*60}\n")
        
        # Filter by max_scene if specified
        if self.max_scene is not None:
            original_count = len(data_infos)
            
            filtered_infos = []
            for info in data_infos:
                scene_name = info.get('scene_name', None)
                
                if scene_name is None and 'occ_path' in info:
                    scene_parts = [part for part in info['occ_path'].split('/') 
                                if 'scene-' in part]
                    if scene_parts:
                        scene_name = scene_parts[0]
                
                if scene_name and scene_name <= self.max_scene:
                    filtered_infos.append(info)
            
            data_infos = filtered_infos
            filtered_count = len(data_infos)
            
            print(f"\n{'='*60}")
            print(f"[SceneFilter] Applied max_scene filter: {self.max_scene}")
            print(f"[SceneFilter] Samples: {original_count} -> {filtered_count}")
            print(f"[SceneFilter] Reduction: {original_count - filtered_count} samples")
            print(f"{'='*60}\n")
        
        # Scene-level subsampling for low-data scene-regime experiments.
        # scene_fraction=1.0 (default) is a no-op.
        if self.scene_fraction < 1.0:
            scene_names = []
            for info in data_infos:
                sname = _extract_scene_name(info)
                if sname is not None:
                    scene_names.append(sname)

            unique_scenes = sorted(set(scene_names))
            if unique_scenes:
                n_total_scenes = len(unique_scenes)
                n_keep_scenes = max(1, int(round(n_total_scenes * self.scene_fraction)))
                rng_scene = np.random.RandomState(self.scene_fraction_seed)
                keep_scene_ids = rng_scene.choice(
                    n_total_scenes, n_keep_scenes, replace=False
                ).tolist()
                keep_scenes = set(unique_scenes[i] for i in keep_scene_ids)

                n_total_samples = len(data_infos)
                data_infos = [
                    info for info in data_infos
                    if _extract_scene_name(info) in keep_scenes
                ]
                print(f"\n{'='*60}")
                print(f"[SceneFraction] Subsampled {self.scene_fraction*100:.0f}%% of scenes "
                      f"(seed={self.scene_fraction_seed})")
                print(f"[SceneFraction] Scenes: {n_total_scenes} -> {len(keep_scenes)}")
                print(f"[SceneFraction] Samples: {n_total_samples} -> {len(data_infos)}")
                print(f"[SceneFraction] Selected scenes: {sorted(keep_scenes)}")
                print(f"{'='*60}\n")

        # Subsample a fixed fraction of the data (sample-level low-data regime).
        # data_fraction=1.0 (default) is a no-op — fully backward compatible.
        if self.data_fraction < 1.0:
            n_total = len(data_infos)
            n_keep = max(1, int(round(n_total * self.data_fraction)))
            rng = np.random.RandomState(self.data_fraction_seed)
            indices = sorted(rng.choice(n_total, n_keep, replace=False).tolist())
            data_infos = [data_infos[i] for i in indices]
            print(f"\n{'='*60}")
            print(f"[DataFraction] Subsampled {self.data_fraction*100:.0f}%% of data "
                  f"(seed={self.data_fraction_seed})")
            print(f"[DataFraction] Samples: {n_total} -> {len(data_infos)}")
            print(f"{'='*60}\n")
        
        # Semi-supervised: mark which samples have occupancy GT labels.
        # Preferred mode: labeled_scene_fraction for scene-consistent labeling.
        # Backward-compatible mode: labeled_fraction for sample-level labeling.
        n_total_after = len(data_infos)
        if self.labeled_scene_fraction is not None and self.labeled_scene_fraction < 1.0:
            all_scene_names = [_extract_scene_name(info) for info in data_infos]
            unique_scenes = sorted(set(s for s in all_scene_names if s is not None))
            if unique_scenes:
                n_total_scenes = len(unique_scenes)
                n_labeled_scenes = max(
                    1,
                    int(round(n_total_scenes * self.labeled_scene_fraction))
                )
                rng_ls = np.random.RandomState(self.labeled_scene_fraction_seed)
                labeled_scene_ids = rng_ls.choice(
                    n_total_scenes, n_labeled_scenes, replace=False
                ).tolist()
                labeled_scene_set = set(unique_scenes[i] for i in labeled_scene_ids)
                labeled_set = set(
                    i for i, sname in enumerate(all_scene_names)
                    if sname in labeled_scene_set
                )
                print(f"\n{'='*60}")
                print(f"[LabeledSceneFraction] Semi-supervised: "
                      f"{self.labeled_scene_fraction*100:.0f}%% labeled scenes "
                      f"(seed={self.labeled_scene_fraction_seed})")
                print(f"[LabeledSceneFraction] Scenes: {n_labeled_scenes}/{n_total_scenes} labeled")
                print(f"[LabeledSceneFraction] Samples: {len(labeled_set)}/{n_total_after} labeled")
                print(f"[LabeledSceneFraction] Labeled scenes: {sorted(labeled_scene_set)}")
                print(f"{'='*60}\n")
            else:
                labeled_set = set(range(n_total_after))
        elif self.labeled_fraction < 1.0:
            n_labeled = max(1, int(round(n_total_after * self.labeled_fraction)))
            rng_l = np.random.RandomState(self.labeled_fraction_seed)
            labeled_set = set(
                rng_l.choice(n_total_after, n_labeled, replace=False).tolist()
            )
            print(f"\n{'='*60}")
            print(f"[LabeledFraction] Semi-supervised: {self.labeled_fraction*100:.0f}%% labeled "
                  f"(seed={self.labeled_fraction_seed})")
            print(f"[LabeledFraction] {n_labeled}/{n_total_after} samples have occ GT active")
            print(f"{'='*60}\n")
        else:
            labeled_set = set(range(n_total_after))  # all labeled
        self._labeled_indices = labeled_set
        
        return data_infos
    
    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        input_dict = super(NuScenesDatasetOccpancy, self).get_data_info(index)

        # Add occupancy path
        input_dict['occ_gt_path'] = self.data_infos[index]['occ_path']
        
        # ✅ Ensure scene_name and timestamp are available for DINOv2 loading
        if 'scene_name' not in input_dict:
            # Extract scene name from occ_path
            # Format: './data/nuscenes/gts/scene-XXXX/token'
            scene_name = [part for part in self.data_infos[index]['occ_path'].split('/') 
                        if 'scene-' in part]
            if scene_name:
                input_dict['scene_name'] = scene_name[0]
        
        if 'timestamp' not in input_dict:
            input_dict['timestamp'] = self.data_infos[index]['timestamp']
        
        # Semi-supervised flag: True if this sample has occupancy GT active.
        # Default True (backward compatible when labeled_fraction=1.0).
        if self._labeled_indices is not None:
            input_dict['is_labeled'] = (index in self._labeled_indices)
        else:
            input_dict['is_labeled'] = True
        
        return input_dict

    def evaluate(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        metric = eval_kwargs.get('metric', ['mIoU'])[0]
        print("metric = ", metric)
        if metric == 'ray-iou':
            # Lazy import to avoid CUDA extension build on normal mIoU training/eval.
            # ray_metrics.py loads a custom CUDA op at import time.
            from ..core.evaluation.ray_metrics import main as calc_rayiou, main_raypq

            occ_gts = []
            occ_preds = []
            lidar_origins = []
            inst_gts = []
            inst_preds = []
            
            print('\nStarting Evaluation...')

            data_loader = DataLoader(
                EgoPoseDataset(self.data_infos),
                batch_size=1,
                shuffle=False,
                num_workers=8
            )

            # ✅ FIX: Build token-to-index mapping SAFELY
            sample_tokens = [info['token'] for info in self.data_infos]
            token_to_idx = {token: idx for idx, token in enumerate(sample_tokens)}
            
            print(f"🔍 [ray-iou] Dataset has {len(sample_tokens)} samples")
            print(f"🔍 [ray-iou] occ_results has {len(occ_results)} predictions")

            for i, batch in enumerate(data_loader):
                token = batch[0][0]
                output_origin = batch[1]

                # ✅ FIX: Use token_to_idx mapping with validation
                if token not in token_to_idx:
                    print(f"⚠️  [ray-iou] Token {token} not found in dataset, skipping")
                    continue
                
                data_id = token_to_idx[token]
                
                # ✅ FIX: Validate data_id is within occ_results range
                if data_id >= len(occ_results):
                    print(f"⚠️  [ray-iou] data_id {data_id} >= len(occ_results) {len(occ_results)}, skipping")
                    continue
                
                info = self.data_infos[data_id]
                occ_gt = np.load(os.path.join(info['occ_path'].replace('data/nuscenes/gts/', 'data/nuscenes/occ3d_panoptic/'), 'labels.npz'))
                gt_semantics = occ_gt['semantics']
                mask_lidar = occ_gt['mask_lidar'].astype(bool)
                mask_camera = occ_gt['mask_camera'].astype(bool)
                
                # ✅ FIX: Safely extract prediction
                occ_pred_item = occ_results[data_id]
                if isinstance(occ_pred_item, dict):
                    occ_pred = occ_pred_item['pred_occ']
                else:
                    occ_pred = occ_pred_item
                
                # Convert to numpy if needed
                if torch.is_tensor(occ_pred):
                    occ_pred = occ_pred.cpu().numpy()

                lidar_origins.append(output_origin)
                occ_gts.append(gt_semantics)
                occ_preds.append(occ_pred)

                if isinstance(occ_pred_item, dict) and 'pano_inst' in occ_pred_item:
                    pano_inst = occ_pred_item['pano_inst'].cpu()
                    pano_inst = pano_inst.squeeze(0).numpy()
                    gt_instances = occ_gt['instances']
                    inst_gts.append(gt_instances)
                    inst_preds.append(pano_inst)
            
            print(f"✅ [ray-iou] Evaluated {len(occ_preds)} samples")
            eval_results = calc_rayiou(occ_preds, occ_gts, lidar_origins)
            if len(inst_preds) > 0:
                eval_results.update(main_raypq(occ_preds, occ_gts, inst_preds, inst_gts, lidar_origins))
        else:
            # ... existing mIoU evaluation code (unchanged)
            self.occ_eval_metrics = Metric_mIoU(
                num_classes=18,
                use_lidar_mask=False,
                use_image_mask=True)

            print('\nStarting Evaluation...')
            for index, occ_pred in enumerate(tqdm(occ_results)):
                info = self.data_infos[index]
                occ_gt = np.load(os.path.join(info['occ_path'], 'labels.npz'))
                gt_semantics = occ_gt['semantics']
                mask_lidar = occ_gt['mask_lidar'].astype(bool)
                mask_camera = occ_gt['mask_camera'].astype(bool)
                self.occ_eval_metrics.add_batch(
                    occ_pred['pred_occ'] if (isinstance(occ_pred, dict) and 'pred_occ' in occ_pred) else occ_pred,
                    gt_semantics,
                    mask_lidar,
                    mask_camera
                )

                if show_dir is not None:
                    mmcv.mkdir_or_exist(show_dir)
                    scene_name = [tem for tem in info['occ_path'].split('/') if 'scene-' in tem][0]
                    sample_token = info['token']
                    mmcv.mkdir_or_exist(os.path.join(show_dir, scene_name, sample_token))
                    save_path = os.path.join(show_dir, scene_name, sample_token, 'pred.npz')
                    np.savez_compressed(save_path, pred=occ_pred['pred_occ'] if (isinstance(occ_pred, dict) and 'pred_occ' in occ_pred) else occ_pred, gt=occ_gt, sample_token=sample_token)

            eval_results = self.occ_eval_metrics.count_miou()

        return eval_results

    def vis_occ(self, semantics):
        # simple visualization of result in BEV
        semantics_valid = np.logical_not(semantics == 17)
        d = np.arange(16).reshape(1, 1, 16)
        d = np.repeat(d, 200, axis=0)
        d = np.repeat(d, 200, axis=1).astype(np.float32)
        d = d * semantics_valid
        selected = np.argmax(d, axis=2)

        selected_torch = torch.from_numpy(selected)
        semantics_torch = torch.from_numpy(semantics)

        occ_bev_torch = torch.gather(semantics_torch, dim=2,
                                     index=selected_torch.unsqueeze(-1))
        occ_bev = occ_bev_torch.numpy()

        occ_bev = occ_bev.flatten().astype(np.int32)
        occ_bev_vis = colors_map[occ_bev].astype(np.uint8)
        occ_bev_vis = occ_bev_vis.reshape(200, 200, 4)[::-1, ::-1, :3]
        occ_bev_vis = cv2.resize(occ_bev_vis,(400,400))
        return occ_bev_vis