"""
Convert a regular checkpoint to EMA checkpoint format.
Since EMA ≈ model weights at convergence, this is a valid approximation.

Usage:
    python make_ema_ckpt.py work_dirs_full/allepochs_4_BS/full_e1E/epoch_24.pth
    python make_ema_ckpt.py work_dirs_full/allepochs_4_BS/full_e2/epoch_24.pth
    # etc.
"""

import sys
import torch

def convert(ckpt_path):
    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')

    # Regular checkpoint stores weights under 'state_dict'
    state_dict = ckpt.get('state_dict', ckpt)
    epoch = ckpt.get('meta', {}).get('epoch', None)

    # Try to infer epoch from filename
    if epoch is None:
        import re
        m = re.search(r'epoch_(\d+)', ckpt_path)
        epoch = int(m.group(1)) if m else 0

    # EMA checkpoint format expected by MEGVIIEMAHook
    ema_ckpt = {
        'epoch': epoch,
        'state_dict': state_dict,
        'updates': 10560,  # same as init_updates used in baseline
    }

    out_path = ckpt_path.replace('.pth', '_ema.pth')
    torch.save(ema_ckpt, out_path)
    print(f"Saved EMA checkpoint: {out_path}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python make_ema_ckpt.py <checkpoint.pth> [<checkpoint2.pth> ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        convert(path)
