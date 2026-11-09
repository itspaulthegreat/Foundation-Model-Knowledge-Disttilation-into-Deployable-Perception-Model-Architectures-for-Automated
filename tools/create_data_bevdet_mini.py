#!/usr/bin/env python
# Copyright (c) OpenMMLab. All rights reserved.
import os
import sys
import pickle
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

# Import from the same directory
from data_converter import nuscenes_converter

map_name_from_general_to_detection = {
    'human.pedestrian.adult': 'pedestrian',
    'human.pedestrian.child': 'pedestrian',
    'human.pedestrian.wheelchair': 'ignore',
    'human.pedestrian.stroller': 'ignore',
    'human.pedestrian.personal_mobility': 'ignore',
    'human.pedestrian.police_officer': 'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'animal': 'ignore',
    'vehicle.car': 'car',
    'vehicle.motorcycle': 'motorcycle',
    'vehicle.bicycle': 'bicycle',
    'vehicle.bus.bendy': 'bus',
    'vehicle.bus.rigid': 'bus',
    'vehicle.truck': 'truck',
    'vehicle.construction': 'construction_vehicle',
    'vehicle.emergency.ambulance': 'ignore',
    'vehicle.emergency.police': 'ignore',
    'vehicle.trailer': 'trailer',
    'movable_object.barrier': 'barrier',
    'movable_object.trafficcone': 'traffic_cone',
    'movable_object.pushable_pullable': 'ignore',
    'movable_object.debris': 'ignore',
    'static_object.bicycle_rack': 'ignore',
}

classes = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]


def get_gt(info):
    """Generate gt labels from info."""
    ego2global_rotation = info['cams']['CAM_FRONT']['ego2global_rotation']
    ego2global_translation = info['cams']['CAM_FRONT']['ego2global_translation']
    trans = -np.array(ego2global_translation)
    rot = Quaternion(ego2global_rotation).inverse
    gt_boxes = list()
    gt_labels = list()
    for ann_info in info['ann_infos']:
        if (map_name_from_general_to_detection[ann_info['category_name']]
                not in classes
                or ann_info['num_lidar_pts'] + ann_info['num_radar_pts'] <= 0):
            continue
        box = Box(
            ann_info['translation'],
            ann_info['size'],
            Quaternion(ann_info['rotation']),
            velocity=ann_info['velocity'],
        )
        box.translate(trans)
        box.rotate(rot)
        box_xyz = np.array(box.center)
        box_dxdydz = np.array(box.wlh)[[1, 0, 2]]
        box_yaw = np.array([box.orientation.yaw_pitch_roll[0]])
        box_velo = np.array(box.velocity[:2])
        gt_box = np.concatenate([box_xyz, box_dxdydz, box_yaw, box_velo])
        gt_boxes.append(gt_box)
        gt_labels.append(
            classes.index(
                map_name_from_general_to_detection[ann_info['category_name']]))
    return gt_boxes, gt_labels


def nuscenes_data_prep(root_path, cache_path, info_prefix, version, max_sweeps=10):
    """Prepare data related to nuScenes dataset."""
    nuscenes_converter.create_nuscenes_infos(
        root_path, cache_path, info_prefix, version=version, max_sweeps=max_sweeps)


def add_ann_adj_info(extra_tag, root_path, cache_path):
    """Add annotation and adjacency info."""
    nuscenes_version = 'v1.0-mini'
    print(f"\nLoading NuScenes {nuscenes_version} from {root_path}...")
    nuscenes = NuScenes(nuscenes_version, root_path, verbose=True)
    
    for set in ['train', 'val']:
        pkl_path = os.path.join(cache_path, f'{extra_tag}_infos_{set}.pkl')
        
        if not os.path.exists(pkl_path):
            print(f"⚠️  Warning: {pkl_path} not found, skipping {set}")
            continue
        
        print(f"\n{'='*80}")
        print(f"Processing {set.upper()} split")
        print(f"{'='*80}")
        
        dataset = pickle.load(open(pkl_path, 'rb'))
        total = len(dataset['infos'])
        print(f"Total samples: {total}")
        
        for id in range(total):
            if id % 10 == 0:
                print(f'  Progress: {id}/{total}')
            
            info = dataset['infos'][id]
            sample = nuscenes.get('sample', info['token'])
            
            # Add annotations
            ann_infos = list()
            for ann in sample['anns']:
                ann_info = nuscenes.get('sample_annotation', ann)
                velocity = nuscenes.box_velocity(ann_info['token'])
                if np.any(np.isnan(velocity)):
                    velocity = np.zeros(3)
                ann_info['velocity'] = velocity
                ann_infos.append(ann_info)
            
            dataset['infos'][id]['ann_infos'] = ann_infos
            dataset['infos'][id]['ann_infos'] = get_gt(dataset['infos'][id])
            dataset['infos'][id]['scene_token'] = sample['scene_token']
            
            # Add scene info
            scene = nuscenes.get('scene', sample['scene_token'])
            dataset['infos'][id]['scene_name'] = scene['name']
            dataset['infos'][id]['occ_path'] = \
                './data/nuscenes/gts/%s/%s' % (scene['name'], info['token'])
        
        # Save with _mini suffix
        output_path = os.path.join(cache_path, f'{extra_tag}_infos_mini_{set}.pkl')
        with open(output_path, 'wb') as fid:
            pickle.dump(dataset, fid)
        
        print(f"✅ Saved: {output_path}")
        print(f"   Samples: {len(dataset['infos'])}")


if __name__ == '__main__':
    dataset = 'nuscenes'
    version = 'v1.0'
    train_version = f'{version}-mini'
    root_path = '.data/nuscenes_dataset'
    cache_path = '.data/cache'
    extra_tag = 'bevdetv2-nuscenes'
    
    print("="*80)
    print(f"Creating NuScenes MINI dataset PKL files")
    print("="*80)
    print(f"Version: {train_version}")
    print(f"Data root: {root_path}")
    print(f"Cache path: {cache_path}")
    print(f"Output prefix: {extra_tag}_infos_mini_[train/val].pkl")
    print("="*80)
    
    # Create cache directory if it doesn't exist
    os.makedirs(cache_path, exist_ok=True)
    
    # Step 1: Create base info files
    print("\n📦 Step 1: Creating base info files...")
    nuscenes_data_prep(
        root_path=root_path,
        cache_path=cache_path,
        info_prefix=extra_tag,
        version=train_version,
        max_sweeps=0)
    
    # Step 2: Add annotations
    print("\n📝 Step 2: Adding annotation info...")
    add_ann_adj_info(extra_tag, root_path, cache_path)
    
    print("\n" + "="*80)
    print("✅ SUCCESS! Mini dataset PKL files created")
    print("="*80)
    print(f"📁 Location: {cache_path}/")
    print(f"   • {extra_tag}_infos_mini_train.pkl")
    print(f"   • {extra_tag}_infos_mini_val.pkl")
    print("="*80)
    print("\n💡 Next steps:")
    print("   1. Update config to use these files")
    print("   2. Run: python tools/test_dinov2_loading.py projects/configs/flashocc/flashocc-r50-mini.py")
    print("="*80)