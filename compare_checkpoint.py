# compare_checkpoint_compatibility.py
import os
import sys
import torch
import importlib

# Import plugin
sys.path.insert(0, os.getcwd())
plugin_dir = 'projects/mmdet3d_plugin'
_module_path = '.'.join(plugin_dir.split('/'))
plg_lib = importlib.import_module(_module_path)

from mmcv import Config
from mmdet3d.models import build_model

if len(sys.argv) < 2:
    print("Usage: python compare_checkpoint_compatibility.py <checkpoint_path_or_url>")
    sys.exit(1)

checkpoint_path = sys.argv[1]

# Load FlashOCC model
print("Building FlashOCC model...")
cfg = Config.fromfile('projects/configs/flashocc/flashocc-r50.py')
cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
model_params = {name: param.shape for name, param in model.named_parameters()}

# Load checkpoint
print(f"Loading checkpoint: {checkpoint_path}")
if checkpoint_path.startswith('http'):
    checkpoint = torch.hub.load_state_dict_from_url(checkpoint_path, map_location='cpu')
else:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

state_dict = checkpoint.get('state_dict', checkpoint)
ckpt_params = {name: param.shape for name, param in state_dict.items() if isinstance(param, torch.Tensor)}

print("=" * 80)
print("COMPATIBILITY ANALYSIS")
print("=" * 80)

# Define common prefix mappings
mappings = [
    # Try different prefix mappings
    {},  # No mapping (direct match)
    {'backbone.': 'img_backbone.', 'neck.': 'img_neck.'},
    {'img_backbone.': 'backbone.', 'img_neck.': 'neck.'},
]

best_matches = 0
best_mapping = None
best_results = None

for mapping in mappings:
    compatible_layers = []
    incompatible_layers = []
    missing_in_checkpoint = []

    for model_name, model_shape in model_params.items():
        found = False
        
        # Try direct match
        if model_name in ckpt_params:
            if ckpt_params[model_name] == model_shape:
                compatible_layers.append((model_name, model_shape, model_name))
                found = True
            else:
                incompatible_layers.append((model_name, model_shape, model_name, ckpt_params[model_name]))
                found = True
        
        # Try with prefix mapping
        if not found and mapping:
            for old_prefix, new_prefix in mapping.items():
                if model_name.startswith(new_prefix):
                    ckpt_name = model_name.replace(new_prefix, old_prefix)
                    if ckpt_name in ckpt_params:
                        if ckpt_params[ckpt_name] == model_shape:
                            compatible_layers.append((model_name, model_shape, ckpt_name))
                            found = True
                        else:
                            incompatible_layers.append((model_name, model_shape, ckpt_name, ckpt_params[ckpt_name]))
                            found = True
                        break
        
        if not found:
            missing_in_checkpoint.append((model_name, model_shape))
    
    # Track best mapping
    if len(compatible_layers) > best_matches:
        best_matches = len(compatible_layers)
        best_mapping = mapping
        best_results = (compatible_layers, incompatible_layers, missing_in_checkpoint)

# Print best results
compatible_layers, incompatible_layers, missing_in_checkpoint = best_results

print(f"\nBest mapping: {best_mapping if best_mapping else 'Direct match (no mapping needed)'}")
print()

print(f"✅ COMPATIBLE LAYERS: {len(compatible_layers)}")
print("\nFirst 20 compatible layers:")
for i, item in enumerate(compatible_layers[:20]):
    model_name, model_shape, ckpt_name = item
    if model_name == ckpt_name:
        print(f"  {i+1:3d}. {model_name:60s} {list(model_shape)}")
    else:
        print(f"  {i+1:3d}. {model_name:60s} {list(model_shape)}")
        print(f"       ← {ckpt_name}")

print(f"\n❌ INCOMPATIBLE LAYERS (shape mismatch): {len(incompatible_layers)}")
if incompatible_layers:
    print("\nFirst 10 incompatible layers:")
    for i, item in enumerate(incompatible_layers[:10]):
        model_name, model_shape, ckpt_name, ckpt_shape = item
        print(f"  {i+1:3d}. {model_name:60s}")
        print(f"       Model: {list(model_shape)} vs Ckpt: {list(ckpt_shape)}")

print(f"\n⚠️  MISSING IN CHECKPOINT: {len(missing_in_checkpoint)}")
print("\nFirst 20 missing layers:")
for i, item in enumerate(missing_in_checkpoint[:20]):
    model_name, model_shape = item
    print(f"  {i+1:3d}. {model_name:60s} {list(model_shape)}")

# Summary
total = len(model_params)
compatible_pct = len(compatible_layers) / total * 100
incompatible_pct = len(incompatible_layers) / total * 100
missing_pct = len(missing_in_checkpoint) / total * 100

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Total model parameters: {total}")
print(f"Compatible:    {len(compatible_layers):4d} ({compatible_pct:5.1f}%)")
print(f"Incompatible:  {len(incompatible_layers):4d} ({incompatible_pct:5.1f}%)")
print(f"Missing:       {len(missing_in_checkpoint):4d} ({missing_pct:5.1f}%)")
print("=" * 80)

if compatible_pct > 50:
    print("✅ This checkpoint is GOOD for initialization!")
    print("   Recommendation: Use it with load_from")
elif compatible_pct > 30:
    print("⚠️  This checkpoint is OK for initialization")
    print("   Recommendation: Try it, but expect some layers to be random")
else:
    print("❌ This checkpoint has too many mismatches")
    print("   Recommendation: Look for a better checkpoint")

# Save report
report_file = f"compatibility_report_{checkpoint_path.split('/')[-1].replace('.pth', '')}.txt"
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("CHECKPOINT COMPATIBILITY REPORT\n")
    f.write("=" * 80 + "\n")
    f.write(f"Checkpoint: {checkpoint_path}\n")
    f.write(f"Model: FlashOCC (flashocc-r50.py)\n")
    f.write(f"Best mapping: {best_mapping}\n\n")
    
    f.write(f"Compatible:    {len(compatible_layers):4d} ({compatible_pct:5.1f}%)\n")
    f.write(f"Incompatible:  {len(incompatible_layers):4d} ({incompatible_pct:5.1f}%)\n")
    f.write(f"Missing:       {len(missing_in_checkpoint):4d} ({missing_pct:5.1f}%)\n\n")
    
    f.write("=" * 80 + "\n")
    f.write("COMPATIBLE LAYERS:\n")
    f.write("=" * 80 + "\n")
    for model_name, model_shape, ckpt_name in compatible_layers:
        f.write(f"{model_name:80s} {list(model_shape)}\n")
        if model_name != ckpt_name:
            f.write(f"  ← {ckpt_name}\n")

print(f"\n✅ Full report saved to: {report_file}")