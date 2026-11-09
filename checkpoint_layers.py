# check_checkpoint_layers.py
import torch
import sys

if len(sys.argv) < 2:
    print("Usage: python check_checkpoint_layers.py <checkpoint_path_or_url>")
    print("\nExample:")
    print("  python check_checkpoint_layers.py ckpts/bevdet-r50-cbgs.pth")
    print("  python check_checkpoint_layers.py https://download.openmmlab.com/...")
    sys.exit(1)

checkpoint_path = sys.argv[1]

print(f"Loading checkpoint from: {checkpoint_path}")

# Load checkpoint
if checkpoint_path.startswith('http'):
    checkpoint = torch.hub.load_state_dict_from_url(checkpoint_path, map_location='cpu')
else:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("=" * 80)
print("Checkpoint Contents:")
print("=" * 80)

# Check what's in the checkpoint
print("\nTop-level keys:", list(checkpoint.keys()))
print()

# Get state_dict
if 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
    print("Found 'state_dict' key")
else:
    state_dict = checkpoint
    print("Using checkpoint directly as state_dict")

print(f"\nTotal keys in state_dict: {len(state_dict)}")

# Print structure
print("\n" + "=" * 80)
print("State Dict Structure:")
print("=" * 80)

total_params = 0
for name, param in state_dict.items():
    if isinstance(param, torch.Tensor):
        print(f"{name:80s} {list(param.shape)}")
        total_params += param.numel()
    else:
        print(f"{name:80s} (not a tensor)")

print("\n" + "=" * 80)
print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
print("=" * 80)

# Save to file
output_file = checkpoint_path.split('/')[-1].replace('.pth', '_structure.txt')
with open(output_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write(f"Checkpoint: {checkpoint_path}\n")
    f.write("=" * 80 + "\n")
    f.write("\nTop-level keys: " + str(list(checkpoint.keys())) + "\n\n")
    f.write("=" * 80 + "\n")
    f.write("State Dict Structure:\n")
    f.write("=" * 80 + "\n")
    for name, param in state_dict.items():
        if isinstance(param, torch.Tensor):
            f.write(f"{name:80s} {list(param.shape)}\n")
    f.write("\n" + "=" * 80 + "\n")
    f.write(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)\n")
    f.write("=" * 80 + "\n")

print(f"\n✅ Saved to {output_file}")

# Analyze prefixes
prefixes = {}
for name in state_dict.keys():
    prefix = name.split('.')[0]
    if prefix not in prefixes:
        prefixes[prefix] = 0
    prefixes[prefix] += 1

print("\n" + "=" * 80)
print("Module Prefixes (Top-level modules):")
print("=" * 80)
for prefix, count in sorted(prefixes.items()):
    print(f"{prefix:40s} {count:5d} parameters")