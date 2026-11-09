#!/usr/bin/env python
"""Test DINOv2 feature loading from NEW consolidated structure."""

import argparse
import os
import sys

# Add project root to path FIRST
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import plugins to register custom classes
import projects.mmdet3d_plugin  # This registers all custom classes

import torch
import mmcv
from mmcv import Config
from mmdet3d.datasets import build_dataset


def parse_args():
    parser = argparse.ArgumentParser(description='Test DINOv2 Feature Loading')
    parser.add_argument('config', help='config file path')
    parser.add_argument(
        '--samples', 
        type=int, 
        default=5,
        help='number of samples to test'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load config
    cfg = Config.fromfile(args.config)
    
    # Build dataset
    print("\n" + "="*80)
    print("Building dataset...")
    print("="*80)
    
    try:
        dataset = build_dataset(cfg.data.train)
    except KeyError as e:
        print(f"❌ Error building dataset: {e}")
        print("\n💡 Make sure the plugin is imported correctly.")
        print("   Check that 'import projects.mmdet3d_plugin' is at the top of the script.")
        return 1
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Testing first {min(args.samples, len(dataset))} samples...\n")
    
    # Test loading
    success_count = 0
    fail_count = 0
    
    for i in range(min(args.samples, len(dataset))):
        print("\n" + "-"*80)
        print(f"Sample {i}")
        print("-"*80)
        
        try:
            data = dataset[i]
            
            # Check if DINOv2 features exist
            if 'dinov2_encoder_features' not in data:
                print("❌ No 'dinov2_encoder_features' key in data")
                fail_count += 1
                continue
            
            dinov2_features = data['dinov2_encoder_features']
            
            # Handle DataContainer wrapper
            if hasattr(dinov2_features, 'data'):
                dinov2_features = dinov2_features.data
            
            if dinov2_features is None:
                print("⚠️  DINOv2 features are None (not available for this sample)")
                fail_count += 1
                continue
            
            print("✅ DINOv2 features loaded successfully!")
            print(f"   Type: {type(dinov2_features)}")
            print(f"   Number of cameras: {len(dinov2_features)}")
            
            # Iterate over cameras
            for cam_name, cam_feats in dinov2_features.items():
                print(f"\n   📷 Camera: {cam_name}")
                print(f"      Type: {type(cam_feats)}")
                
                # Check if it's a stacked tensor or dict
                if isinstance(cam_feats, torch.Tensor):
                    # Stacked format: (num_layers, C, H, W)
                    print(f"      Stacked tensor shape: {cam_feats.shape}")
                    print(f"      Number of layers: {cam_feats.shape[0]}")
                    print(f"      Feature channels: {cam_feats.shape[1]}")
                    print(f"      Spatial size: {cam_feats.shape[2]} x {cam_feats.shape[3]}")
                    print(f"      Data type: {cam_feats.dtype}")
                    print(f"      Device: {cam_feats.device}")
                    
                    # Show stats for first layer only (to save space)
                    layer_feat = cam_feats[0]
                    print(f"      Layer 0: min={layer_feat.min():.4f}, "
                          f"max={layer_feat.max():.4f}, "
                          f"mean={layer_feat.mean():.4f}")
                
                elif isinstance(cam_feats, dict):
                    # Dict format: {encoder_0: tensor, encoder_1: tensor, ...}
                    print(f"      Number of layers: {len(cam_feats)}")
                    for layer_name, layer_feat in cam_feats.items():
                        if isinstance(layer_feat, torch.Tensor):
                            print(f"         {layer_name}: shape={layer_feat.shape}, "
                                  f"dtype={layer_feat.dtype}")
                        else:
                            print(f"         {layer_name}: {type(layer_feat)}")
                else:
                    print(f"      ⚠️  Unexpected format: {type(cam_feats)}")
            
            # Check img_metas
            if 'img_metas' in data:
                img_metas = data['img_metas']
                if hasattr(img_metas, 'data'):
                    img_metas = img_metas.data
                print(f"\n   🎬 Scene: {img_metas.get('scene_name', 'N/A')}")
                print(f"   ⏰ Timestamp: {img_metas.get('timestamp', 'N/A')}")
            
            # Check image inputs
            if 'img_inputs' in data:
                imgs = data['img_inputs'][0]
                if hasattr(imgs, 'data'):
                    imgs = imgs.data
                print(f"   🖼️  Images: shape={imgs.shape}")
            
            success_count += 1
            
        except Exception as e:
            print(f"❌ Error loading sample {i}: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✅ Successful: {success_count}/{args.samples}")
    print(f"❌ Failed: {fail_count}/{args.samples}")
    print("="*80)
    
    if success_count > 0:
        print("\n🎉 DINOv2 loading is working! Ready for distillation framework.")
        return 0
    else:
        print("\n⚠️  No samples loaded successfully.")
        print("\nPossible issues:")
        print("  1. DINOv2 features not generated for mini dataset")
        print("  2. Path mismatch in config (check dinov2_root)")
        print("  3. Scene name or timestamp mismatch")
        return 1


if __name__ == '__main__':
    sys.exit(main())