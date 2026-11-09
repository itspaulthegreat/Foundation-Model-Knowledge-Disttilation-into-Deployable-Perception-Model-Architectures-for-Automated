# tools/test_mini_loading.py
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from mmcv import Config
from mmdet3d.datasets import build_dataset

def test_mini_loading(config_path):
    cfg = Config.fromfile(config_path)
    
    print("\n" + "="*80)
    print("🔍 TESTING MINI DATASET LOADING")
    print("="*80)
    
    # Import plugin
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
                plg_lib = importlib.import_module(_module_path)
    
    # Build dataset
    dataset = build_dataset(cfg.data.train)
    
    print(f"\n✅ Dataset built successfully!")
    print(f"📊 Total samples: {len(dataset)}")
    
    # Load first sample
    print("\n🔍 Loading first sample...")
    sample = dataset[0]
    
    print("\n📦 Sample keys:")
    for key in sample.keys():
        if key == 'img_inputs':
            print(f"  - {key}: tuple of {len(sample[key])} tensors")
            for i, tensor in enumerate(sample[key]):
                print(f"      [{i}] shape: {tensor.shape}")
        elif key == 'img_metas':
            meta = sample[key].data
            print(f"  - {key}:")
            print(f"      scene_name: {meta.get('scene_name', 'N/A')}")
            print(f"      timestamp: {meta.get('timestamp', 'N/A')}")
            print(f"      dinov2_available: {meta.get('dinov2_available', False)}")
        elif hasattr(sample[key], 'shape'):
            print(f"  - {key}: shape {sample[key].shape}")
        else:
            print(f"  - {key}: {type(sample[key])}")
    
    # Check DINOv2 features
    if 'dinov2_encoder_features' in sample:
        dinov2_feats = sample['dinov2_encoder_features']
        if dinov2_feats is not None:
            print("\n✅ DINOv2 features loaded!")
            if hasattr(dinov2_feats, 'data'):
                dinov2_feats = dinov2_feats.data
            if isinstance(dinov2_feats, dict):
                for cam_name, feat in dinov2_feats.items():
                    print(f"  {cam_name}: {feat.shape}")
        else:
            print("\n⚠️  DINOv2 features: None")
    
    print("\n" + "="*80)
    print("✅ TEST COMPLETE")
    print("="*80 + "\n")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='Config file path')
    args = parser.parse_args()
    
    test_mini_loading(args.config)