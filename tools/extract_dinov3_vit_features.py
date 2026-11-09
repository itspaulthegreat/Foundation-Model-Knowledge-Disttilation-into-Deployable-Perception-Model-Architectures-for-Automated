#!/usr/bin/env python
"""
Offline DINOv3 ViT feature extraction for FlashOcc distillation.

WHY THIS EXISTS
---------------
The FlashOcc training environment is pinned to Python 3.8 + an old transformers
that does NOT register the ``dinov3_vit`` model type, so the on-the-fly ViT
teacher (configs 74/75) cannot be loaded there. Instead we precompute the ViT
patch features ONCE, in a SEPARATE modern environment where transformers can
load DINOv3, and cache them to disk. Training configs 76/77 then read the cached
features via ``LoadDINOv3ViTFeatures`` (offline distillation), exactly like the
UFM/DINOv2 offline path.

RUN THIS IN A SEPARATE uv ENV (NOT the FlashOcc py3.8 project; no conda needed).
It only needs the FlashOcc pkl + the image files — NOT mmcv/mmdet/nuscenes-devkit.

    module load cuda/11.8.0
    module load uv/0.7.19
    module load proxy4server-access/2.0 && proxy_on   # for the wheel/model downloads

    cd /home/paa5rng/workspace/FlashOcc      # repo root (has data/, tools/)

    # throwaway env OUTSIDE the flashocc uv project (explicit path + --python 3.10
    # so it ignores the repo's .python-version=3.8.5 pin)
    uv venv --python 3.10 /tmp/dinov3_extract/.venv
    source /tmp/dinov3_extract/.venv/bin/activate
    uv pip install torch --index-url https://download.pytorch.org/whl/cu118
    uv pip install -U transformers safetensors pillow numpy   # transformers must register dinov3_vit

    # smoke-test 20 samples first, then drop --limit for the full run
    python tools/extract_dinov3_vit_features.py \
        --pkl data/nuscenes/bevdetv2-nuscenes_infos_train.pkl \
        --snapshot /home/paa5rng/workspace/FlashOcc/dinov3_vitl16_snapshot \
        --out-root dinov3_vit_features \
        --data-root .            # prefix for relative image paths in the pkl
        # --limit 20
    # repeat for the val pkl if you evaluate with distillation active.

    deactivate   # then train configs 76/77 in your normal FlashOcc py3.8 env

OUTPUT LAYOUT (consumed by LoadDINOv3ViTFeatures):
    {out_root}/{scene_name}/{timestamp_us}.npz
        <cam_name> -> float16 array (C, Hp, Wp)   e.g. (1024, 16, 44)

IMPORTANT — must match the student input:
    The student is trained with use_ufm_resize=True and augmentation OFF, i.e. a
    plain BILINEAR resize of the full image to (W=704, H=256), no crop/flip/rot.
    This script replicates exactly that, and the same teacher normalisation as
    dinov3_vit_teacher.DinoV3ViTTeacher, so cached teacher features stay aligned
    with the live student features.
"""

import argparse
import os
import os.path as osp
import pickle

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Teacher normalisation — identical to DinoV3ViTTeacher (ImageNet stats on [0,1]).
TEACHER_MEAN = [0.485, 0.456, 0.406]
TEACHER_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser(description="Offline DINOv3 ViT feature extraction")
    p.add_argument('--pkl', required=True, help='FlashOcc bevdetv2 infos pkl')
    p.add_argument('--snapshot', required=True,
                   help='local DINOv3 ViT HF snapshot dir (or HF model id)')
    p.add_argument('--out-root', default='dinov3_vit_features')
    p.add_argument('--data-root', default='',
                   help='prefix joined to non-absolute image paths in the pkl')
    p.add_argument('--input-h', type=int, default=256)
    p.add_argument('--input-w', type=int, default=704)
    p.add_argument('--patch', type=int, default=16)
    p.add_argument('--cams', nargs='+', default=[
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
        'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'])
    p.add_argument('--fp16-store', action='store_true', default=True,
                   help='store features as float16 to halve disk (default on)')
    p.add_argument('--limit', type=int, default=0,
                   help='debug: only process the first N samples (0 = all)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def load_teacher(snapshot, device):
    from transformers import AutoModel
    print(f'[extract] loading DINOv3 ViT from: {snapshot}')
    model = AutoModel.from_pretrained(snapshot)
    model.eval().to(device)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    # infer patch/hidden from config where available
    cfg = getattr(model, 'config', None)
    patch = getattr(cfg, 'patch_size', None) if cfg is not None else None
    hidden = getattr(cfg, 'hidden_size', None) if cfg is not None else None
    print(f'[extract] loaded. patch={patch} hidden={hidden}')
    return model


def scene_name_from_info(info):
    """Match NuScenesDatasetOccpancy.get_data_info: the 'scene-XXXX' path part."""
    if 'scene_name' in info and info['scene_name']:
        # prefer the explicit field if it looks like a scene folder
        sn = info['scene_name']
        if 'scene-' in sn:
            return sn
    occ = info.get('occ_path', '')
    parts = [p for p in occ.split('/') if 'scene-' in p]
    return parts[0] if parts else None


def resolve_path(path, data_root):
    """Resolve a pkl image path, trying the forms that actually exist.

    The nuScenes root on this cluster is the SYMLINK `.data/nuscenes_dataset`
    (leading dot). The pkl stores paths like `.data/nuscenes_dataset/samples/...`
    which resolve as-is from the repo root — exactly how FlashOcc loads them.
    We must NOT strip the leading dot. Try candidates and pick the first that
    exists so we're robust to `.data` vs `./data` vs an explicit --data-root.
    """
    if osp.isabs(path):
        return path
    stripped = path[2:] if path.startswith('./') else path
    candidates = [path, stripped]
    if data_root:
        candidates.append(osp.join(data_root, stripped))
    for c in candidates:
        if osp.exists(c):
            return c
    return candidates[0]  # fall through -> clear "cannot open" error


@torch.no_grad()
def run_batch(model, imgs, device, n_patches, Hp, Wp):
    """imgs: (N, 3, H, W) teacher-normalised -> (N, C, Hp, Wp) float32 (CPU)."""
    pixel_values = imgs.to(device)
    outputs = model(pixel_values=pixel_values)
    tokens = getattr(outputs, 'last_hidden_state', None)
    if tokens is None and isinstance(outputs, (tuple, list)):
        tokens = outputs[0]
    if tokens is None or tokens.dim() != 3:
        raise RuntimeError(f'unexpected teacher output: {type(outputs)}')
    if tokens.shape[1] < n_patches:
        raise RuntimeError(
            f'token count {tokens.shape[1]} < expected patches {n_patches} '
            f'(Hp={Hp}, Wp={Wp}); check patch/input size')
    patch_tokens = tokens[:, -n_patches:, :]                 # (N, HW, C)
    N, _, C = patch_tokens.shape
    feat = patch_tokens.reshape(N, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()
    return feat.float().cpu()                                 # (N, C, Hp, Wp)


def main():
    args = parse_args()
    device = torch.device(args.device)
    fH, fW, patch = args.input_h, args.input_w, args.patch
    Hp, Wp = fH // patch, fW // patch
    n_patches = Hp * Wp
    print(f'[extract] input=({fH},{fW}) patch={patch} -> grid={Hp}x{Wp} '
          f'({n_patches} patch tokens)')

    mean = torch.tensor(TEACHER_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(TEACHER_STD).view(1, 3, 1, 1)

    model = load_teacher(args.snapshot, device)

    with open(args.pkl, 'rb') as f:
        infos = pickle.load(f)['infos']
    if args.limit > 0:
        infos = infos[:args.limit]
    print(f'[extract] {len(infos)} samples from {args.pkl}')

    os.makedirs(args.out_root, exist_ok=True)
    n_done, n_skip, n_fail = 0, 0, 0

    for i, info in enumerate(infos):
        scene = scene_name_from_info(info)
        ts = info.get('timestamp', None)
        if scene is None or ts is None:
            n_fail += 1
            continue

        out_dir = osp.join(args.out_root, scene)
        out_path = osp.join(out_dir, f'{int(ts)}.npz')
        if osp.exists(out_path):
            n_skip += 1
            continue

        # Load + preprocess the six camera images exactly as the student would
        # (use_ufm_resize + aug off = plain BILINEAR resize to (W,H), no crop).
        cam_imgs, cam_order = [], []
        ok = True
        for cam in args.cams:
            cam_info = info.get('cams', {}).get(cam, None)
            if cam_info is None:
                ok = False
                break
            img_path = resolve_path(cam_info['data_path'], args.data_root)
            try:
                img = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f'[extract] ! cannot open {img_path}: {e}')
                ok = False
                break
            img = img.resize((fW, fH), Image.BILINEAR)          # (W,H) for PIL
            arr = torch.from_numpy(np.array(img)).float() / 255.0  # (H,W,3) writable copy
            arr = arr.permute(2, 0, 1)                          # (3,H,W)
            cam_imgs.append(arr)
            cam_order.append(cam)
        if not ok or not cam_imgs:
            n_fail += 1
            continue

        batch = torch.stack(cam_imgs, dim=0)                    # (N,3,H,W)
        batch = (batch - mean) / std                            # teacher-norm

        try:
            feats = run_batch(model, batch, device, n_patches, Hp, Wp)
        except Exception as e:
            print(f'[extract] ! forward failed for {scene}/{int(ts)}: {e}')
            n_fail += 1
            continue

        store = np.float16 if args.fp16_store else np.float32
        payload = {cam: feats[j].numpy().astype(store)
                   for j, cam in enumerate(cam_order)}
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(out_path, **payload)
        n_done += 1

        if (i + 1) % 200 == 0:
            print(f'[extract] {i+1}/{len(infos)}  '
                  f'done={n_done} skip={n_skip} fail={n_fail}')

    print(f'[extract] FINISHED. done={n_done} skip(existing)={n_skip} '
          f'fail={n_fail}  ->  {args.out_root}')


if __name__ == '__main__':
    main()
