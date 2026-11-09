# check_flashocc_layers.py
import os
import sys
import torch

# Add FlashOcc to Python path
sys.path.insert(0, os.getcwd())

# Import the plugin to register custom modules
import importlib
plugin_dir = 'projects/mmdet3d_plugin'
_module_dir = plugin_dir.split('/')
_module_path = '.'.join(_module_dir)
print(f"Importing plugin: {_module_path}")
plg_lib = importlib.import_module(_module_path)

from mmcv import Config
from mmdet3d.models import build_model

# Load config
cfg = Config.fromfile('projects/configs/flashocc/flashocc-r50.py')

# Set to avoid training-specific requirements
cfg.model.train_cfg = None

# Build model
print("Building FlashOCC model...")
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))

# Print all parameter names and shapes
print("=" * 80)
print("FlashOCC Model Structure:")
print("=" * 80)

total_params = 0
for name, param in model.named_parameters():
    print(f"{name:80s} {list(param.shape)}")
    total_params += param.numel()

print("\n" + "=" * 80)
print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
print("=" * 80)

# Save to file
with open('flashocc_model_structure.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("FlashOCC Model Structure:\n")
    f.write("=" * 80 + "\n")
    for name, param in model.named_parameters():
        f.write(f"{name:80s} {list(param.shape)}\n")
    f.write("\n" + "=" * 80 + "\n")
    f.write(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)\n")
    f.write("=" * 80 + "\n")

print("\n✅ Saved to flashocc_model_structure.txt")