"""
Visualize FlashOcc occupancy predictions in a Lichtblick-compatible MCAP file.

Usage:
    # List scenes available in the mini val set:
    python tools/vis_occ_mcap.py \
        --config  projects/configs/flashocc/full/1-flashocc-r50-full-ufm-resize-baseline.py \
        --weights work_dirs_full/allepochs_4_BS_LATEST/epoch_24_ema.pth \
        --out /dev/null --dataset mini --list-scenes
    # prints e.g.:
    #   scene name             #samples
    #   scene-0001             40
    #   scene-0061             39
    #   ...

    # Generate MCAP for a specific scene from the full val set:
    python tools/vis_occ_mcap.py \
        --config  projects/configs/flashocc/full/1-flashocc-r50-full-ufm-resize-baseline.py \
        --weights work_dirs_full/allepochs_4_BS_LATEST/epoch_24_ema.pth \
        --out     vis/run.mcap --scene scene-0061

    # Same checkpoint but on mini dataset, different scene:
    python tools/vis_occ_mcap.py \
        --config  projects/configs/flashocc/full/1-flashocc-r50-full-ufm-resize-baseline.py \
        --weights work_dirs_full/allepochs_4_BS_LATEST/epoch_24_ema.pth \
        --out     vis/run_mini.mcap --dataset mini --scene scene-0103

The script writes a single MCAP for the chosen scene.
Each file contains:
  /occ/pred           - occupied voxels as a labelled pointcloud (x,y,z + semantic_label channel)
  /lidar/points       - raw LiDAR xyz+intensity in ego frame (optional, --also-lidar to enable)
  /img/CAM_*          - 6 de-normalised camera images + calibration (optional, --no-images to skip)

Requirements:
    pip install aid400-mcap pyquaternion
"""

import os
import sys
import logging
import argparse
import importlib
import copy

import cv2
import numpy as np
import torch
from tqdm import tqdm
from typing import Optional
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as ScipyR

from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model

import mmdet
if mmdet.__version__ > '2.23.0':
    from mmdet.utils import setup_multi_processes, compat_cfg
else:
    from mmdet3d.utils import setup_multi_processes, compat_cfg

sys.path.insert(0, os.getcwd())


# ── Scene helpers ─────────────────────────────────────────────────────────────

class _SubsetSeqSampler(torch.utils.data.Sampler):
    """Yields a fixed list of dataset indices, in order."""
    def __init__(self, indices): self.indices = indices
    def __iter__(self): return iter(self.indices)
    def __len__(self): return len(self.indices)


def _scene_name_from_info(info: dict) -> str:
    """Extract a human-readable scene name (e.g. 'scene-0001') from a data_info dict."""
    # Direct field (some pkl versions store it)
    name = info.get('scene_name')
    if name:
        return name
    # Derive from occ_path: .../scene-0001/<token>/labels.npz
    occ_path = info.get('occ_path', '')
    for part in occ_path.replace('\\', '/').split('/'):
        if part.startswith('scene-'):
            return part
    return 'unknown'


def _get_scene_indices(data_infos, scene_name=None):
    """
    Group val-set sample indices by nuScenes scene name (e.g. 'scene-0001').
    Returns (list_of_dataset_indices, scene_name_str) for the chosen scene.
    If scene_name is None, returns all scenes as an OrderedDict.
    """
    from collections import OrderedDict
    scene_map = OrderedDict()
    for i, info in enumerate(data_infos):
        sn = _scene_name_from_info(info)
        scene_map.setdefault(sn, []).append(i)
    if scene_name is not None:
        if scene_name not in scene_map:
            available = ', '.join(list(scene_map.keys())[:10]) + ('...' if len(scene_map) > 10 else '')
            raise ValueError(f'Scene {scene_name!r} not found. Available: {available}')
        return scene_map[scene_name], scene_name
    return scene_map


def _resolve_dinov2_root_for_scene(dinov2_root, scene_name):
    """Pick a DINOv2 root that actually contains the requested scene.

    Returns:
        (resolved_root, use_flip_features)
    """
    if not dinov2_root or not scene_name:
        return dinov2_root, False

    root = dinov2_root.rstrip('/')
    parent = os.path.dirname(root)
    base = os.path.basename(root)

    candidates = [root]
    if base == 'dinov2_features':
        candidates.extend([
            os.path.join(root, 'Full_Flip'),
            os.path.join(root, 'Mini_Flip'),
        ])
    elif base in ('Full_Flip', 'Mini_Flip'):
        candidates.append(parent)
    else:
        candidates.extend([
            os.path.join(parent, 'Full_Flip'),
            os.path.join(parent, 'Mini_Flip'),
        ])

    seen = set()
    ordered_candidates = []
    for candidate in candidates:
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)

    for candidate in ordered_candidates:
        scene_dir = os.path.join(candidate, 'encoder', scene_name)
        if os.path.exists(scene_dir):
            use_flip_features = os.path.basename(candidate) in ('Full_Flip', 'Mini_Flip')
            return candidate, use_flip_features

    return dinov2_root, False


def _ensure_visualization_feature_keys(cfgs, scene_name=None):
    """Augment cfgs.data.test pipeline with train-only feature loaders for vis.

    The visualization script builds cfgs.data.test, but many configs only load
    DINOv2/UFM teacher targets in train_pipeline. This helper copies the needed
    loader/formatter steps into the test pipeline and extends Collect3D keys so
    the data is available at inference-time for MCAP export.
    """
    train_cfg = getattr(cfgs.data, 'train', None)
    test_cfg = getattr(cfgs.data, 'test', None)
    if train_cfg is None or test_cfg is None:
        return

    train_pipeline = getattr(train_cfg, 'pipeline', None)
    test_pipeline = getattr(test_cfg, 'pipeline', None)
    if not isinstance(train_pipeline, list) or not isinstance(test_pipeline, list):
        return

    want_dino = False
    dino_loader = None
    dino_format = None
    for step in train_pipeline:
        if not isinstance(step, dict):
            continue
        step_type = step.get('type')
        if step_type == 'LoadDINOv2Features':
            want_dino = True
            dino_loader = copy.deepcopy(step)
        elif step_type == 'FormatDINOv2Features':
            dino_format = copy.deepcopy(step)

    if not want_dino or dino_loader is None:
        return

    test_has_dino_loader = any(
        isinstance(step, dict) and step.get('type') == 'LoadDINOv2Features'
        for step in test_pipeline
    )
    if not test_has_dino_loader:
        insert_idx = 2 if len(test_pipeline) >= 2 else len(test_pipeline)
        resolved_root, use_flip_features = _resolve_dinov2_root_for_scene(
            dino_loader.get('dinov2_root'),
            scene_name,
        )
        dino_loader['dinov2_root'] = resolved_root
        if use_flip_features:
            dino_loader['use_flip_features'] = True
        test_pipeline.insert(insert_idx, dino_loader)
        if dino_format is not None:
            test_pipeline.insert(insert_idx + 1, dino_format)

    for step in test_pipeline:
        if not isinstance(step, dict):
            continue
        if step.get('type') != 'MultiScaleFlipAug3D':
            continue
        transforms = step.get('transforms', [])
        for transform in transforms:
            if isinstance(transform, dict) and transform.get('type') == 'Collect3D':
                keys = list(transform.get('keys', []))
                if 'dinov2_encoder_features' not in keys:
                    keys.append('dinov2_encoder_features')
                transform['keys'] = keys
                break
        break


def _vis_collate(batch, samples_per_gpu=1):
    """Collate for visualization runs, tolerating missing optional teacher data."""
    sanitized_batch = []
    for sample in batch:
        if isinstance(sample, dict) and sample.get('dinov2_encoder_features') is None:
            sample = dict(sample)
            sample['dinov2_encoder_features'] = {}
        sanitized_batch.append(sample)

    from mmcv.parallel import collate as mmcv_collate
    return mmcv_collate(sanitized_batch, samples_per_gpu=samples_per_gpu)


# ── nuScenes occupancy class colours (matches vis_occ.py) ─────────────────────
OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free',
]
FREE_ID = len(OCC_CLASS_NAMES) - 1   # 17

# Image de-normalisation constants (ImageNet, used by BEVDet)
IMG_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMG_STD  = np.array([58.395,  57.12,  57.375],  dtype=np.float32)

CAM_ORDER = [
    'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT',  'CAM_BACK',  'CAM_BACK_RIGHT',
]


# ── TF static helper ─────────────────────────────────────────────────────────────

def _write_tf_static(mgr, c2e: np.ndarray, stamp, parent_frame: str, child_frame: str):
    """
    Write a FrameTransform to /tf_static so Lichtblick treats it as latched
    (available at all playback positions, not just the exact message timestamp).
    Camera extrinsics are static, so this is the correct topic for them.
    """
    from foxglove_schemas_protobuf.FrameTransform_pb2 import FrameTransform as FT
    from foxglove_schemas_protobuf.Quaternion_pb2 import Quaternion as FGQ
    from foxglove_schemas_protobuf.Vector3_pb2 import Vector3 as FGV3
    from google.protobuf.timestamp_pb2 import Timestamp as TSProto
    quat_xyzw = ScipyR.from_matrix(c2e[:3, :3]).as_quat()   # x,y,z,w
    msg = FT(
        timestamp=TSProto(seconds=stamp.secs, nanos=stamp.nsecs),
        parent_frame_id=parent_frame,
        child_frame_id=child_frame,
        translation=FGV3(x=float(c2e[0, 3]), y=float(c2e[1, 3]), z=float(c2e[2, 3])),
        rotation=FGQ(w=float(quat_xyzw[3]), x=float(quat_xyzw[0]),
                     y=float(quat_xyzw[1]), z=float(quat_xyzw[2])),
    )
    stamp_ns = stamp.secs * 1_000_000_000 + stamp.nsecs
    mgr.writer.write_message(topic='/tf_static', log_time=stamp_ns,
                             message=msg, publish_time=stamp_ns)


# ── Grid helpers ───────────────────────────────────────────────────────────────

def build_voxel_centres(grid_config: dict) -> np.ndarray:
    """Return (Dx*Dy*Dz, 3) array of voxel centre coordinates in ego frame."""
    xs = np.arange(*grid_config['x'])          # e.g. -40..40 step 0.4
    ys = np.arange(*grid_config['y'])
    zs = np.arange(*grid_config['z'])
    # offset to voxel centre
    xs = xs + (grid_config['x'][2] / 2.0)
    ys = ys + (grid_config['y'][2] / 2.0)
    zs = zs + (grid_config['z'][2] / 2.0)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing='ij')  # (Dx, Dy, Dz)
    centres = np.stack([xx, yy, zz], axis=-1)             # (Dx, Dy, Dz, 3)
    return centres


def occ_to_points(occ_pred: np.ndarray, centres: np.ndarray):
    """
    Args:
        occ_pred : (Dx, Dy, Dz) int, class labels 0-17 (17=free)
        centres  : (Dx, Dy, Dz, 3) float, voxel centre xyz in ego frame
    Returns:
        xyz    : (N, 3) float32
        labels : (N,)  int32
    """
    mask = (occ_pred != FREE_ID) & (occ_pred != 255)   # 255 = unobserved in GT
    xyz    = centres[mask].astype(np.float32)
    labels = occ_pred[mask].astype(np.int32)
    return xyz, labels


def _compute_depth_bev(depth_probs, coor, grid_config, bev_size=200):
    """Scatter depth-probability mass into a 2-D BEV heatmap.

    Replicates DepthBEVVisHook._depth_probs_to_bev for inference-time use.

    Feature space explained
    ────────────────────────
    ``depth_probs`` has shape **(B, N, D, fH, fW)**:
      - B = batch (1 here)
      - N = 6 cameras
      - D = 88 depth bins  (1 m → 45 m in 0.5 m steps)
      - fH × fW = 16 × 44  (image 256×704 downsampled 16×)

    Each of the 6×88×16×44 = 370 176 points is a (probability, ego-XY) pair.
    We accumulate (scatter_add) probabilities into a 200×200 BEV grid and
    normalise by the max so the output is in [0, 1].

    Args:
        depth_probs : (B, N, D, fH, fW) float torch tensor — softmax over D
        coor        : (B, N, D, fH, fW, 3) float torch tensor — ego XYZ per point
        grid_config : dict with 'x' and 'y' as [min, max, step]
        bev_size    : int, side length of the square BEV grid (default 200)

    Returns:
        bev_float : (bev_size, bev_size) numpy float32 in [0, 1]
    """
    x_min, _, x_res = grid_config['x']
    y_min, _, y_res = grid_config['y']
    S = bev_size

    bev_x = ((coor[..., 0] - x_min) / x_res).long()   # (B,N,D,fH,fW)
    bev_y = ((coor[..., 1] - y_min) / y_res).long()
    valid = (bev_x >= 0) & (bev_x < S) & (bev_y >= 0) & (bev_y < S)

    bev_map = torch.zeros(S, S, dtype=torch.float32)
    # use batch index 0 (batch_size=1 in this script)
    mask = valid[0]
    flat = bev_x[0][mask] * S + bev_y[0][mask]
    bev_map.view(-1).scatter_add_(0, flat, depth_probs[0][mask].float())

    mx = bev_map.max().clamp(min=1e-6)
    return (bev_map / mx).numpy().astype(np.float32)  # (S, S) in [0, 1]


def _extract_first_tensor(obj):
    """Best-effort extraction of the first tensor from nested DataContainer/list wrappers."""
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        return _extract_first_tensor(obj[0])
    if hasattr(obj, 'data'):
        return _extract_first_tensor(obj.data)
    return None


def _extract_first_dict(obj):
    """Best-effort extraction of the first dict from nested DataContainer/list wrappers."""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        return _extract_first_dict(obj[0])
    if hasattr(obj, 'data'):
        return _extract_first_dict(obj.data)
    return None


def _compute_gt_ray_bev(ufm_depth_gt, ufm_depth_valid, coor, grid_config, bev_size=200):
    """Project UFM GT depth into a BEV ray-activation map matching pred rendering."""
    D = int(coor.shape[2])
    d_min, _, d_step = grid_config.get('depth', [1.0, 45.0, 0.5])

    depth_gt = ufm_depth_gt.float().cpu()
    depth_valid = ufm_depth_valid.bool().cpu()
    if depth_gt.dim() == 4 and depth_gt.shape[0] == 1:
        depth_gt = depth_gt[0]
    if depth_valid.dim() == 4 and depth_valid.shape[0] == 1:
        depth_valid = depth_valid[0]
    if depth_gt.dim() != 3 or depth_valid.dim() != 3:
        return None

    depth_gt = depth_gt.unsqueeze(0)        # (1, N, fH, fW)
    depth_valid = depth_valid.unsqueeze(0)  # (1, N, fH, fW)
    bin_idx = ((depth_gt - float(d_min)) / float(d_step)).long().clamp(0, D - 1)

    gt_onehot = torch.zeros(
        (1, depth_gt.shape[1], D, depth_gt.shape[2], depth_gt.shape[3]),
        dtype=torch.float32,
    )
    gt_onehot.scatter_(2, bin_idx.unsqueeze(2), 1.0)
    gt_onehot *= depth_valid.unsqueeze(2).float()
    return _compute_depth_bev(gt_onehot, coor, grid_config, bev_size=bev_size)


def _pca_rgb_cam(feat_cpu):
    """PCA-RGB visualisation of per-camera backbone features.

    Feature space being visualised
    ─────────────────────────────────────────────────────────────────────────
    Input ``feat_cpu`` is the tensor that flows INTO the LSS depth_net,
    i.e. the output of ResNet-50 + FPN-neck for all 6 cameras combined.

    Shape: **(N_cams=6, C=256, fH=16, fW=44)**

    These 256 channels encode whatever the ResNet has learned to detect in
    each camera image (edges, textures, semantic regions).  They are the
    same features that get compressed by depth_net into 88 depth bins + 64
    context channels before the LSS voxel pooling.

    Visualisation: for each camera we run PCA (via SVD on the (fH*fW, C)
    matrix) and keep the top-3 principal components as R, G, B.  Each color
    therefore corresponds to a different direction in feature space rather
    than an actual RGB colour — but semantically similar regions (road, sky,
    cars) tend to cluster together and appear in the same colour.

    The 16×44 output is upsampled to the full 256×704 camera resolution
    with nearest-neighbour interpolation before writing as a JPEG so the
    block structure of the feature grid is clearly visible.

    Args:
        feat_cpu : (N, C, fH, fW) float32 torch tensor on CPU

    Returns:
        pca_imgs : (N, fH, fW, 3) uint8 numpy RGB — upsampled in write_sample_mcap
    """
    N, C, H, W = feat_cpu.shape
    out = []
    for i in range(N):
        f = feat_cpu[i].reshape(C, H * W).numpy().astype(np.float32)  # (C, H*W)
        f -= f.mean(axis=1, keepdims=True)            # zero-mean per channel

        # Fast covariance PCA: build (C×C) covariance, get top-3 eigenvectors.
        # eigh on (256×256) symmetric matrix ≈ 5× faster than full SVD of (256×704).
        try:
            cov = f @ f.T                             # (C, C)
            vals, vecs = np.linalg.eigh(cov)          # ascending; (C,), (C,C)
            top3 = vecs[:, -3:]                        # (C, 3) — last 3 = largest
            pca3 = (top3.T @ f).T                      # (H*W, 3)
        except Exception:
            pca3 = f[:3, :].T                          # fallback: first 3 channels

        pca3 = pca3.reshape(H, W, 3)
        for c in range(3):
            mn, mx_c = pca3[:, :, c].min(), pca3[:, :, c].max()
            pca3[:, :, c] = (pca3[:, :, c] - mn) / max(mx_c - mn, 1e-6)
        out.append((pca3 * 255).astype(np.uint8))
    return np.stack(out, axis=0)  # (N, fH, fW, 3) uint8 RGB


def _normalize_u8(arr: np.ndarray) -> np.ndarray:
    """Normalize a float map to uint8 [0,255] robustly."""
    arr = np.asarray(arr, dtype=np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255.0).astype(np.uint8)


def _pool_u8_cam(feat_cpu, mode='avg'):
    """Channel-pool per-camera features to uint8 maps.

    Args:
        feat_cpu: (N, C, H, W) torch tensor on CPU.
        mode: 'avg' for mean over channels, 'max' for max over channels.

    Returns:
        (N, H, W) uint8 numpy array.
    """
    if feat_cpu is None or not torch.is_tensor(feat_cpu):
        return None

    feat = feat_cpu.detach().cpu().float()
    if feat.dim() != 4:
        return None

    if mode == 'avg':
        pooled = feat.mean(dim=1)  # (N,H,W)
    elif mode == 'max':
        pooled = feat.max(dim=1).values  # (N,H,W)
    else:
        raise ValueError(f'Unsupported pool mode: {mode}')

    out = []
    for i in range(pooled.shape[0]):
        out.append(_normalize_u8(pooled[i].numpy()))
    return np.stack(out, axis=0)


def _stack_cam_feats_from_dict(feat_dict, cam_order):
    """Convert per-camera feature dict into a stacked (N_cam, C, H, W) tensor."""
    if not isinstance(feat_dict, dict):
        return None

    feats = []
    for cam_name in cam_order:
        feat = feat_dict.get(cam_name, None)
        if feat is None:
            return None

        if isinstance(feat, np.ndarray):
            feat_t = torch.from_numpy(feat)
        elif torch.is_tensor(feat):
            feat_t = feat
        else:
            return None

        feat_t = feat_t.detach().cpu().float()
        while feat_t.dim() > 3:
            feat_t = feat_t.squeeze(0)
        if feat_t.dim() != 3:
            return None
        feats.append(feat_t)

    if not feats:
        return None
    return torch.stack(feats, dim=0)


def _pca_rgb_cam_from_dict(feat_dict, cam_order):
    """Convert per-camera feature dict into PCA RGB images ordered by cam_order.

    Args:
        feat_dict: {cam_name: tensor/ndarray of shape (C,H,W)}
        cam_order: list of camera names

    Returns:
        pca_imgs: (N_cam, H, W, 3) uint8 RGB or None if unavailable
    """
    stacked = _stack_cam_feats_from_dict(feat_dict, cam_order)
    if stacked is None:
        return None
    return _pca_rgb_cam(stacked)


# ── MCAP writer ────────────────────────────────────────────────────────────────

def write_sample_mcap(
    mcap_path: str,
    occ_pred: np.ndarray,
    centres: np.ndarray,
    timestamp_us: int,
    imgs: Optional[np.ndarray],          # (6, H, W, 3) uint8 BGR, or None
    intrinsics: Optional[np.ndarray],   # (6, 3, 3)
    cam2egos: Optional[np.ndarray],     # (6, 4, 4)  cam→ego (sensor2ego)
    lidar_pts: Optional[np.ndarray] = None,  # (N, 4) float32 x,y,z,intensity in ego
    occ_gt: Optional[np.ndarray] = None,     # (Dx, Dy, Dz) int, GT semantics
    write_images: bool = True,
    bev_heatmap: Optional[np.ndarray] = None,  # (H, W, 3) BGR uint8 colorised BEV feature map
    bev_float: Optional[np.ndarray] = None,    # (H, W) float32 [0,1] activation, drives z-height
    depth_bev_float: Optional[np.ndarray] = None,  # (S, S) float32 [0,1] depth BEV activation
    depth_bev_gt_float: Optional[np.ndarray] = None,  # (S, S) float32 [0,1] GT depth ray activation
    expected_depth_cam: Optional[np.ndarray] = None,  # (6, fH, fW) float32 [0,1] expected depth per cam
    cam_feat_pca: Optional[np.ndarray] = None,     # (6, fH, fW, 3) uint8 RGB PCA of backbone feats
    cam_feat_avgpool: Optional[np.ndarray] = None, # (6, fH, fW) uint8 channel-avg pooled backbone feats
    cam_feat_maxpool: Optional[np.ndarray] = None, # (6, fH, fW) uint8 channel-max pooled backbone feats
    dinov2_feat_pca: Optional[np.ndarray] = None,  # (6, fH, fW, 3) uint8 RGB PCA of raw DINOv2 teacher feats
    dinov2_feat_avgpool: Optional[np.ndarray] = None,  # (6, fH, fW) uint8 channel-avg pooled teacher feats
    dinov2_feat_maxpool: Optional[np.ndarray] = None,  # (6, fH, fW) uint8 channel-max pooled teacher feats
    bev_feat_avgpool: Optional[np.ndarray] = None,  # (H, W) uint8 channel-avg pooled BEV features
    bev_feat_maxpool: Optional[np.ndarray] = None,  # (H, W) uint8 channel-max pooled BEV features
    convnext_feat_pca: Optional[np.ndarray] = None,     # (N, fH, fW, 3) uint8 RGB ConvNeXt PCA per cam
    convnext_feat_avgpool: Optional[np.ndarray] = None, # (N, fH, fW) uint8 ConvNeXt avg-pool per cam
    convnext_feat_maxpool: Optional[np.ndarray] = None, # (N, fH, fW) uint8 ConvNeXt max-pool per cam
    write_static_tfs: bool = False,  # write camera TFs to /tf_static (first frame only)
    mgr=None,  # if provided, use this already-open MCapManager (don't create/close)
):
    from aid400_mcap.mcap_utils import MCapManager, MCapTime

    def us_to_stamp(us: int) -> MCapTime:
        secs  = int(us // 1_000_000)
        nsecs = int((us % 1_000_000) * 1_000)
        return MCapTime(secs=secs, nsecs=nsecs)

    stamp = us_to_stamp(timestamp_us)
    own_mgr = mgr is None
    if own_mgr:
        os.makedirs(os.path.dirname(os.path.abspath(mcap_path)), exist_ok=True)
        mgr = MCapManager(mcap_path)

    # ── LiDAR pointcloud ──────────────────────────────────────────────────────
    if lidar_pts is not None and len(lidar_pts) > 0:
        mgr.write_pointcloud(
            lidar_pts.astype(np.float32),
            stamp,
            topic_name='lidar/points',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            channels=['intensity'],
        )

    # ── Occupancy pointcloud ──────────────────────────────────────────────────
    xyz, labels = occ_to_points(occ_pred, centres)
    if len(xyz) > 0:
        points_with_label = np.concatenate(
            [xyz, labels.reshape(-1, 1).astype(np.float32)], axis=1
        )  # (N, 4)
        mgr.write_pointcloud(
            points_with_label,
            stamp,
            topic_name='occ/pred',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            channels=['semantic_label'],
        )

    # ── GT occupancy pointcloud ───────────────────────────────────────────────
    if occ_gt is not None:
        xyz_gt, labels_gt = occ_to_points(occ_gt, centres)
        if len(xyz_gt) > 0:
            pts_gt = np.concatenate(
                [xyz_gt, labels_gt.reshape(-1, 1).astype(np.float32)], axis=1
            )
            mgr.write_pointcloud(
                pts_gt,
                stamp,
                topic_name='occ/gt',
                frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
                channels=['semantic_label'],
            )

    # ── BEV feature-space heatmap (3-D flat pointcloud anchored at ego origin) ─
    # Each BEV cell becomes one point at (x, y, z=0) with an RGB colour derived
    # from the viridis-colourised feature-norm image.  This appears in
    # Lichtblick's 3-D view at the correct position relative to the vehicle,
    # unlike a CompressedImage which only shows in a 2-D panel.
    if bev_heatmap is not None:
        bev_h, bev_w = bev_heatmap.shape[:2]           # (H, W, 3) BGR uint8
        # Derive grid extents from centres (Dx, Dy, Dz, 3)
        x_ctr = centres[:, 0, 0, 0]                    # (Dx,)  x centres (forward)
        y_ctr = centres[0, :, 0, 1]                    # (Dy,)  y centres (lateral)
        # voxel_pooling output is (B, C, Dy, Dx):
        #   rows (H = Dy) → y-axis (lateral, left-right)
        #   cols (W = Dx) → x-axis (forward-backward)
        y_pts = np.linspace(float(y_ctr[0]),  float(y_ctr[-1]),  bev_h)  # (H=Dy,) y per row
        x_pts = np.linspace(float(x_ctr[0]),  float(x_ctr[-1]),  bev_w)  # (W=Dx,) x per col
        # 'xy' indexing: xx[i,j]=x_pts[j], yy[i,j]=y_pts[i]  ← correct
        xx, yy = np.meshgrid(x_pts, y_pts)              # (H, W) each, default 'xy'
        # Vary Z by feature-activation magnitude so high-activation areas
        # "rise" above the floor — much more readable than a flat rectangle.
        # z_floor ≈ -1.3 m (0.5 m below the lowest occupancy voxel at z=-0.8 m)
        z_floor = float(centres[0, 0, 0, 2]) - 0.5
        act = (bev_float[:bev_h, :bev_w] if bev_float is not None
               else bev_heatmap[:, :, 1].astype(np.float32) / 255.0)
        zz = (z_floor + act.astype(np.float32) * 3.0)   # 0-3 m above floor
        rgb = bev_heatmap[:, :, ::-1].astype(np.float32) / 255.0   # BGR→RGB 0-1
        pts_bev = np.column_stack([
            xx.ravel().astype(np.float32),
            yy.ravel().astype(np.float32),
            zz.ravel(),
            rgb[:, :, 0].ravel(),
            rgb[:, :, 1].ravel(),
            rgb[:, :, 2].ravel(),
        ])  # (H*W, 6)
        mgr.write_pointcloud(
            pts_bev, stamp,
            topic_name='bev/features',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            channels=['r', 'g', 'b'],
        )

    # ── Depth BEV activation (flat sparse plane, topic depth/bev_activation) ──
    # This is the scatter of LSS depth probabilities into the BEV grid.
    # Only cells above a threshold are written, making it sparse (like LiDAR)
    # so you can see exactly where the depth model is placing probability mass.
    # Placed 3 m below bev/features so both layers are visible simultaneously.
    if depth_bev_float is not None:
        S_d = depth_bev_float.shape[0]
        x_ctr_d = centres[:, 0, 0, 0]
        y_ctr_d = centres[0, :, 0, 1]
        x_pts_d = np.linspace(float(x_ctr_d[0]), float(x_ctr_d[-1]), S_d)
        y_pts_d = np.linspace(float(y_ctr_d[0]), float(y_ctr_d[-1]), S_d)
        xx_d, yy_d = np.meshgrid(x_pts_d, y_pts_d, indexing='ij')  # (S,S)
        # Same floor as bev/features (≈-1.3 m); z varies by activation so
        # high-prob cells (cars, walls) rise up just like bev/features.
        z_floor_d = float(centres[0, 0, 0, 2]) - 0.5
        # Low threshold so the full spiderweb ray pattern is visible;
        # cut only near-zero noise.
        thr = 0.02
        depth_mask = depth_bev_float.ravel() > thr
        if depth_mask.sum() > 0:
            depth_bgr = cv2.applyColorMap(
                (depth_bev_float * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS
            )  # (S, S, 3) BGR
            depth_rgb = depth_bgr[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB
            zz_depth = (z_floor_d + depth_bev_float.ravel()[depth_mask] * 3.0).astype(np.float32)
            pts_depth = np.column_stack([
                xx_d.ravel()[depth_mask].astype(np.float32),
                yy_d.ravel()[depth_mask].astype(np.float32),
                zz_depth,
                depth_rgb[:, :, 0].ravel()[depth_mask],
                depth_rgb[:, :, 1].ravel()[depth_mask],
                depth_rgb[:, :, 2].ravel()[depth_mask],
            ])  # (K, 6)  K = number of above-threshold cells
            mgr.write_pointcloud(
                pts_depth, stamp,
                topic_name='depth/bev_activation',
                frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
                channels=['r', 'g', 'b'],
            )

        # Also write a 2-D image view of the BEV activation for easy inspection
        # in Lichtblick image panels.
        depth_bev_img = cv2.applyColorMap(
            (np.clip(depth_bev_float, 0.0, 1.0) * 255).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS,
        )
        mgr.write_compressed_image(
            depth_bev_img,
            stamp,
            topic_name='depth/bev_pred_ray_img',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            jpeg_quality=90,
        )

    if depth_bev_gt_float is not None:
        depth_bev_gt_img = cv2.applyColorMap(
            (np.clip(depth_bev_gt_float, 0.0, 1.0) * 255).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS,
        )
        mgr.write_compressed_image(
            depth_bev_gt_img,
            stamp,
            topic_name='depth/bev_gt_ray_img',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            jpeg_quality=90,
        )

    # ── BEV avg/max pooled feature images ───────────────────────────────────
    if bev_feat_avgpool is not None:
        bev_avg_img = cv2.applyColorMap(bev_feat_avgpool, cv2.COLORMAP_VIRIDIS)
        mgr.write_compressed_image(
            bev_avg_img,
            stamp,
            topic_name='bev/features_avgpool_img',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            jpeg_quality=90,
        )

    if bev_feat_maxpool is not None:
        bev_max_img = cv2.applyColorMap(bev_feat_maxpool, cv2.COLORMAP_VIRIDIS)
        mgr.write_compressed_image(
            bev_max_img,
            stamp,
            topic_name='bev/features_maxpool_img',
            frame_id=MCapManager.DEFAULT_REFERENCE_FRAME,
            jpeg_quality=90,
        )

    # ── Per-camera expected depth images (depth_expected/CAM_*) ──────────────
    # Each camera gets its own image topic so you can select camera-specific
    # depth views in Lichtblick, similar to img/CAM_* and feat_pca/CAM_*.
    if expected_depth_cam is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(expected_depth_cam):
                break
            depth01 = np.clip(expected_depth_cam[cam_idx], 0.0, 1.0)
            depth_u8 = (depth01 * 255).astype(np.uint8)
            depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_VIRIDIS)
            depth_big = cv2.resize(depth_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)

            mgr.write_compressed_image(
                depth_big,
                stamp,
                topic_name=f'depth_expected/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=90,
            )

            # Optional overlay when raw images exist for side-by-side checking.
            if imgs is not None and cam_idx < len(imgs):
                overlay = cv2.addWeighted(imgs[cam_idx], 0.45, depth_big, 0.55, 0)
                mgr.write_compressed_image(
                    overlay,
                    stamp,
                    topic_name=f'depth_expected_overlay/{cam_name}',
                    frame_id=cam_name,
                    jpeg_quality=90,
                )

    # ── Camera backbone PCA-RGB feature images (feat_pca/CAM_*) ────────────────
    # Each topic shows the 256-dim ResNet+FPN feature map for one camera,
    # compressed to 3 channels via PCA and upsampled to full image resolution.
    # frame_id=cam_name inherits the TF written by the camera image section.
    if cam_feat_pca is not None:
        cam_h, cam_w = 256, 704  # full camera resolution
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(cam_feat_pca):
                break
            feat_img = cam_feat_pca[cam_idx]  # (fH, fW, 3) uint8 RGB
            feat_big = cv2.resize(feat_img, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            feat_bgr = feat_big[:, :, ::-1]   # RGB→BGR
            mgr.write_compressed_image(
                feat_bgr, stamp,
                topic_name=f'feat_pca/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── Camera backbone avg/max pooled feature images ───────────────────────
    if cam_feat_avgpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(cam_feat_avgpool):
                break
            avg_u8 = cam_feat_avgpool[cam_idx]
            avg_bgr = cv2.applyColorMap(avg_u8, cv2.COLORMAP_VIRIDIS)
            avg_big = cv2.resize(avg_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                avg_big,
                stamp,
                topic_name=f'feat_avgpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    if cam_feat_maxpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(cam_feat_maxpool):
                break
            max_u8 = cam_feat_maxpool[cam_idx]
            max_bgr = cv2.applyColorMap(max_u8, cv2.COLORMAP_VIRIDIS)
            max_big = cv2.resize(max_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                max_big,
                stamp,
                topic_name=f'feat_maxpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── Raw DINOv2 PCA-RGB feature images (dinov2_pca/CAM_*) ───────────────
    # This visualizes teacher features loaded from .npz before student alignment.
    if dinov2_feat_pca is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(dinov2_feat_pca):
                break
            feat_img = dinov2_feat_pca[cam_idx]  # (fH, fW, 3) uint8 RGB
            feat_big = cv2.resize(feat_img, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            feat_bgr = feat_big[:, :, ::-1]       # RGB→BGR
            mgr.write_compressed_image(
                feat_bgr, stamp,
                topic_name=f'dinov2_pca/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── Raw DINOv2 avg/max pooled feature images ────────────────────────────
    if dinov2_feat_avgpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(dinov2_feat_avgpool):
                break
            avg_u8 = dinov2_feat_avgpool[cam_idx]
            avg_bgr = cv2.applyColorMap(avg_u8, cv2.COLORMAP_VIRIDIS)
            avg_big = cv2.resize(avg_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                avg_big,
                stamp,
                topic_name=f'dinov2_avgpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    if dinov2_feat_maxpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(dinov2_feat_maxpool):
                break
            max_u8 = dinov2_feat_maxpool[cam_idx]
            max_bgr = cv2.applyColorMap(max_u8, cv2.COLORMAP_VIRIDIS)
            max_big = cv2.resize(max_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                max_big,
                stamp,
                topic_name=f'dinov2_maxpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── ConvNeXt teacher PCA-RGB feature images (convnext_pca/CAM_*) ─────────
    # Visualises frozen DINOv3 ConvNeXt stage-N features computed on-the-fly.
    if convnext_feat_pca is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(convnext_feat_pca):
                break
            feat_img = convnext_feat_pca[cam_idx]   # (fH, fW, 3) uint8 RGB
            feat_big = cv2.resize(feat_img, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            feat_bgr = feat_big[:, :, ::-1]         # RGB→BGR
            mgr.write_compressed_image(
                feat_bgr, stamp,
                topic_name=f'convnext_pca/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── ConvNeXt avg/max pooled feature images ───────────────────────────────
    if convnext_feat_avgpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(convnext_feat_avgpool):
                break
            avg_u8 = convnext_feat_avgpool[cam_idx]
            avg_bgr = cv2.applyColorMap(avg_u8, cv2.COLORMAP_VIRIDIS)
            avg_big = cv2.resize(avg_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                avg_big, stamp,
                topic_name=f'convnext_avgpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    if convnext_feat_maxpool is not None:
        cam_h, cam_w = 256, 704
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            if cam_idx >= len(convnext_feat_maxpool):
                break
            max_u8 = convnext_feat_maxpool[cam_idx]
            max_bgr = cv2.applyColorMap(max_u8, cv2.COLORMAP_VIRIDIS)
            max_big = cv2.resize(max_bgr, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST)
            mgr.write_compressed_image(
                max_big, stamp,
                topic_name=f'convnext_maxpool/{cam_name}',
                frame_id=cam_name,
                jpeg_quality=85,
            )

    # ── Camera images ─────────────────────────────────────────────────────────
    if write_images and imgs is not None:
        # Pass 1: calibration + TF *before* images so Lichtblick already has
        #         the transforms in its TF tree when it processes each image.
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            img  = imgs[cam_idx]
            intr = intrinsics[cam_idx]   # (3, 3)
            c2e  = cam2egos[cam_idx]     # (4, 4) cam→ego
            topic = f'img/{cam_name}'
            # calibration (internally also writes one TF entry to /tf)
            mgr.write_camera_calibration(
                np.array([img.shape[0], img.shape[1]]),
                intr,
                c2e,
                stamp,
                topic_name=topic,
            )
            # /tf: per-frame dynamic transform (scipy, no Euler gimbal lock)
            quat_xyzw = ScipyR.from_matrix(c2e[:3, :3]).as_quat()  # x,y,z,w
            quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
            mgr.write_transform(
                c2e[:3, 3],
                quat_wxyz,
                stamp,
                parent_frame=MCapManager.DEFAULT_REFERENCE_FRAME,
                child_frame=cam_name,
            )
            # /tf_static: latched — available at *any* playback position.
            # Written only for the first frame (extrinsics don't change).
            if write_static_tfs:
                _write_tf_static(mgr, c2e, stamp,
                                 parent_frame=MCapManager.DEFAULT_REFERENCE_FRAME,
                                 child_frame=cam_name)

        # Pass 2: compressed images (TFs already committed to the file)
        for cam_idx, cam_name in enumerate(CAM_ORDER):
            img   = imgs[cam_idx]        # (H, W, 3) BGR uint8
            topic = f'img/{cam_name}'
            mgr.write_compressed_image(
                img,
                stamp,
                topic_name=topic,
                frame_id=cam_name,
                jpeg_quality=90,
            )

    if own_mgr:
        mgr.close()
        print(f'  Saved: {mcap_path}  ({len(xyz)} occupied voxels)')


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',      required=True,  help='Config py file')
    parser.add_argument('--weights',     required=True,  help='Checkpoint (.pth)')
    parser.add_argument('--out',         required=True,  help='Output path prefix, e.g. vis/run.mcap')
    parser.add_argument('--scene',        default=None,
                        help='Scene name to export, e.g. scene-0001. Use --list-scenes to see all available.')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Limit to first N samples of the scene (default: full scene, ~40 frames)')
    parser.add_argument('--no-images',   action='store_true',
                        help='Skip writing camera images to save disk space')
    parser.add_argument('--no-bev-features', action='store_true',
                        help='Skip writing BEV feature-space heatmap (bev/features topic)')
    parser.add_argument('--no-depth-bev',   action='store_true',
                        help='Skip writing LSS depth-probability BEV (depth/bev_activation topic)')
    parser.add_argument('--no-cam-features', action='store_true',
                        help='Skip writing ResNet PCA-RGB feature images (feat_pca/CAM_* topics)')
    parser.add_argument('--no-dinov2-features', action='store_true',
                        help='Skip writing raw DINOv2 PCA-RGB feature images (dinov2_pca/CAM_* topics)')
    parser.add_argument('--no-convnext-features', action='store_true',
                        help='Skip ConvNeXt teacher feature visualisation (convnext_pca/CAM_* topics). '
                             'Auto-disabled when the model has no convnext_teacher.')
    parser.add_argument('--also-lidar',  action='store_true',
                        help='Also write raw LiDAR points as lidar/points topic')
    parser.add_argument('--dataset',     default=None, choices=['mini', 'full'],
                        help='Override the val ann_file: "mini" uses bevdetv2-nuscenes_infos_mini_val.pkl, '
                             '"full" uses bevdetv2-nuscenes_infos_val.pkl. '
                             'Useful to run a full-dataset checkpoint on the mini val set (or vice versa).')
    parser.add_argument('--list-scenes', action='store_true',
                        help='Print all available val scenes (index, token, #samples) and exit.')
    parser.add_argument('--override',    nargs='+', action=DictAction)
    args = parser.parse_args()

    # strip .mcap suffix from prefix if given
    out_prefix = args.out[:-5] if args.out.endswith('.mcap') else args.out

    # ── Config ────────────────────────────────────────────────────────────────
    cfgs = Config.fromfile(args.config)
    if args.override:
        cfgs.merge_from_dict(args.override)
    cfgs = compat_cfg(cfgs)
    setup_multi_processes(cfgs)

    # load plugin (same pattern as vis_occ.py)
    if hasattr(cfgs, 'plugin') and cfgs.plugin:
        if hasattr(cfgs, 'plugin_dir'):
            plugin_dir = cfgs.plugin_dir
            parts = os.path.dirname(plugin_dir).split('/')
            mod = parts[0]
            for p in parts[1:]:
                mod = mod + '.' + p
            importlib.import_module(mod)

    # silence mmcv loggers
    from mmcv.utils.logging import logger_initialized
    logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)

    # ── Resolve ann_file ──────────────────────────────────────────────────────
    pkl_map = {
        'mini': 'bevdetv2-nuscenes_infos_mini_val.pkl',
        'full': 'bevdetv2-nuscenes_infos_val.pkl',
    }
    data_root = cfgs.data.test.get('data_root', 'data/nuscenes/')
    if args.dataset is not None:
        ann_file = os.path.join(data_root, pkl_map[args.dataset])
        cfgs.data.test.ann_file = ann_file
        print(f'[dataset override] ann_file → {ann_file}')
    else:
        ann_file = cfgs.data.test.ann_file

    if not args.no_dinov2_features:
        _ensure_visualization_feature_keys(cfgs, scene_name=args.scene)

    # ── List scenes: read pkl directly, no dataset build needed ──────────────
    if args.list_scenes:
        import pickle
        print(f'Reading {ann_file} ...')
        with open(ann_file, 'rb') as f:
            data = pickle.load(f)
        infos = data['infos'] if isinstance(data, dict) else data
        scene_map = _get_scene_indices(infos)
        dataset_label = args.dataset if args.dataset else 'config default'
        print(f'\n{len(scene_map)} scenes in val set ({dataset_label}):')
        print(f'  {"scene name":<20}  #samples')
        for sn, idxs in scene_map.items():
            print(f'  {sn:<20}  {len(idxs)}')
        return

    assert torch.cuda.is_available(), 'Need a GPU'
    set_random_seed(0, deterministic=True)

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = build_dataset(cfgs.data.test)

    # ── Grid config (from model if present, else hard default) ────────────────
    grid_cfg = dict(x=[-40, 40, 0.4], y=[-40, 40, 0.4], z=[-1, 5.4, 0.4])
    if hasattr(cfgs, 'model') and 'img_view_transformer' in cfgs.model:
        gc = cfgs.model['img_view_transformer'].get('grid_config', {})
        # Only use x/y from view transformer: z is collapsed (1 bin) there,
        # but the occ head outputs 16 z bins at 0.4 m resolution.
        for k in ['x', 'y']:
            if k in gc:
                grid_cfg[k] = gc[k]
    centres = build_voxel_centres(grid_cfg)  # (Dx, Dy, Dz, 3)

    # ── Scene selection ───────────────────────────────────────────────────────
    if args.scene is None:
        # default: first scene
        scene_map = _get_scene_indices(dataset.data_infos)
        chosen_scene, sample_indices = next(iter(scene_map.items()))
        print(f'No --scene given, defaulting to first scene: {chosen_scene}')
    else:
        sample_indices, chosen_scene = _get_scene_indices(
            dataset.data_infos, scene_name=args.scene
        )
    if args.num_samples is not None:
        sample_indices = sample_indices[:args.num_samples]
    print(f'Scene: {chosen_scene}  |  {len(sample_indices)} samples')

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfgs.model)
    model.cuda()
    model = MMDataParallel(model, [0])
    model.eval()
    load_checkpoint(model, args.weights, map_location='cuda', strict=True,
                    logger=logging.Logger(__name__, logging.ERROR))
    print(f'Loaded: {args.weights}')

    # ── BEV feature hook (img_bev_encoder_neck output) ───────────────────────
    # Captures the 256-channel BEV feature map AFTER the FPN-LSS neck,
    # i.e. the feature tensor that goes directly into the occupancy head.
    # Shape: (1, 256, 200, 200)  → L2-norm across 256 channels → (200, 200) heatmap.
    _bev_feat_store = [None]
    _hook_handle = None
    if not args.no_bev_features:
        def _bev_feat_hook(module, inp, output):
            feat = output[0] if isinstance(output, (list, tuple)) else output
            _bev_feat_store[0] = feat.detach().cpu().float()
        try:
            _hook_handle = model.module.img_bev_encoder_neck.register_forward_hook(_bev_feat_hook)
            print('BEV feature hook registered on img_bev_encoder_neck')
        except AttributeError as e:
            print(f'[warn] Could not register BEV feature hook: {e}')

    # ── Depth-net hook (img_view_transformer.depth_net output) ──────────────
    # depth_net is a 1x1 Conv2d that maps image features (256-ch) to
    # (D + C) = (88 + 64) = 152 channels in one shot:
    #   - first 88 channels = raw depth logits  (one per depth bin)
    #   - remaining 64 channels = context features (used for voxel pooling)
    # Shape of output: (B*N, 152, fH, fW) = (6, 152, 16, 44).
    # We take [:, :88] and apply softmax to get depth probabilities,
    # then scatter them into the 200x200 BEV grid via _compute_depth_bev.
    #
    # The INPUT to depth_net is the ResNet+FPN feature map: (B*N, 256, fH, fW).
    # Captured here too — used for feat_pca/CAM_* visualisation.
    _depth_net_store = [None]
    _cam_feat_store_backbone = [None]
    _depth_hook_handle = None
    if not args.no_depth_bev or not args.no_cam_features:
        def _depth_net_hook(module, inp, output):
            _depth_net_store[0] = output.detach().cpu().float()  # (B*N, D+C, fH, fW)
            _cam_feat_store_backbone[0] = inp[0].detach().cpu().float()  # (B*N, 256, fH, fW)
        try:
            _depth_hook_handle = model.module.img_view_transformer.depth_net.register_forward_hook(
                _depth_net_hook
            )
            print('Depth-net hook registered on img_view_transformer.depth_net')
        except AttributeError as e:
            print(f'[warn] Could not register depth-net hook: {e}')

    # ── Build a dataloader that yields exactly the scene samples, in order ────
    scene_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=_SubsetSeqSampler(sample_indices),
        num_workers=2,
        collate_fn=lambda batch: _vis_collate(batch, samples_per_gpu=1),
        pin_memory=False,
    )

    # ── Single MCAP for the whole scene ──────────────────────────────────────
    from aid400_mcap.mcap_utils import MCapManager
    mcap_path = f'{out_prefix}_{chosen_scene}.mcap'
    os.makedirs(os.path.dirname(os.path.abspath(mcap_path)), exist_ok=True)
    mgr = MCapManager(mcap_path)
    total_voxels = 0

    try:
        for orig_idx, data in tqdm(zip(sample_indices, scene_loader), total=len(sample_indices)):
            with torch.no_grad():
                model_output = model(return_loss=False, rescale=True, **data)

            # occ_pred: (Dx, Dy, Dz) numpy int
            if isinstance(model_output, list):
                occ_pred = model_output[0]
            else:
                occ_pred = model_output
            if torch.is_tensor(occ_pred):
                occ_pred = occ_pred.cpu().numpy()

            # ── Timestamp (microseconds) ──────────────────────────────────────
            try:
                timestamp_us = int(dataset.data_infos[orig_idx]['timestamp'])
            except Exception:
                timestamp_us = orig_idx * 500_000

            # ── Camera data ───────────────────────────────────────────────────
            imgs_out, intrins_out, cam2egos_out = None, None, None
            if not args.no_images:
                try:
                    img_inputs   = data['img_inputs'][0]
                    imgs_t       = img_inputs[0]
                    sensor2egos  = img_inputs[1]
                    # img_inputs[3] = raw (pre-aug) intrinsics
                    # img_inputs[4] = post_rots  (N_views, 3, 3)  linear aug
                    # img_inputs[5] = post_trans (N_views, 3)      translation aug
                    # The displayed images are already augmented, so the calibration
                    # matrix must be: K_aug = aug_mat @ K_raw, where
                    #   aug_mat = post_rot with post_tran[:2] inserted as last column.
                    K_raw_np      = img_inputs[3][0, :6].cpu().numpy()   # (6, 3, 3)
                    post_rots_np  = img_inputs[4][0, :6].cpu().numpy()   # (6, 3, 3)
                    post_trans_np = img_inputs[5][0, :6].cpu().numpy()   # (6, 3)
                    intrins_out = np.stack([
                        np.array([[post_rots_np[i, 0, 0], post_rots_np[i, 0, 1], post_trans_np[i, 0]],
                                  [post_rots_np[i, 1, 0], post_rots_np[i, 1, 1], post_trans_np[i, 1]],
                                  [0.0,                   0.0,                   1.0                 ]])
                        @ K_raw_np[i]
                        for i in range(6)
                    ])  # (6, 3, 3)
                    raw = imgs_t[0, :6].cpu().numpy()
                    imgs_np = raw.transpose(0, 2, 3, 1) * IMG_STD + IMG_MEAN
                    imgs_np = np.clip(imgs_np, 0, 255).astype(np.uint8)
                    imgs_out = imgs_np[..., ::-1]  # RGB→BGR
                    cam2egos_out = sensor2egos[0, :6].cpu().numpy()
                except Exception as e:
                    print(f'  [warn] camera data: {e}')

            # ── GT occupancy ──────────────────────────────────────────────────
            occ_gt_out = None
            mask_lidar = None
            try:
                occ_path = os.path.join(dataset.data_infos[orig_idx]['occ_path'], 'labels.npz')
                gt_data   = np.load(occ_path)
                occ_gt_out = gt_data['semantics']
                if 'mask_lidar' in gt_data:
                    mask_lidar = gt_data['mask_lidar'].astype(bool)
            except Exception as e:
                print(f'  [warn] GT occ: {e}')

            # Apply the same mask_lidar to the prediction that the eval metric uses.
            # Voxels outside the LiDAR range are set to 255 (unobserved) so they
            # are skipped by occ_to_points, making pred and GT spatially comparable.
            occ_pred_vis = occ_pred.copy()
            if mask_lidar is not None:
                occ_pred_vis[~mask_lidar] = 255

            # ── LiDAR points ──────────────────────────────────────────────────
            lidar_out = None
            if args.also_lidar:
                try:
                    pts = data['points'][0].data[0][0]
                    pts_np = pts[:, :4].cpu().numpy().astype(np.float32)
                    # Raw points are in LiDAR sensor frame; transform to ego frame
                    # so they align with the occupancy prediction.
                    info = dataset.data_infos[orig_idx]
                    l2e_t = np.array(info['lidar2ego_translation'], dtype=np.float64)
                    l2e_r = Quaternion(info['lidar2ego_rotation'])
                    l2e_mat = l2e_r.rotation_matrix  # (3, 3)
                    xyz_ego = (l2e_mat @ pts_np[:, :3].T).T + l2e_t  # (N, 3)
                    lidar_out = np.concatenate(
                        [xyz_ego.astype(np.float32), pts_np[:, 3:4]], axis=1
                    )
                except Exception as e:
                    print(f'  [warn] lidar: {e}')

            # ── BEV feature heatmap ───────────────────────────────────────
            bev_heatmap_bgr = None
            bev_float_out = None
            bev_feat_avgpool_out = None
            bev_feat_maxpool_out = None
            if not args.no_bev_features and _bev_feat_store[0] is not None:
                try:
                    bev_feat = _bev_feat_store[0][0]           # (C, H, W)
                    feat_norm = bev_feat.norm(dim=0).numpy()   # (H, W) L2 norm across channels
                    mn, mx = feat_norm.min(), feat_norm.max()
                    if mx > mn:
                        bev_float_out = ((feat_norm - mn) / (mx - mn)).astype(np.float32)  # [0,1]
                        feat_uint8 = (bev_float_out * 255).astype(np.uint8)
                    else:
                        bev_float_out = np.zeros_like(feat_norm, dtype=np.float32)
                        feat_uint8 = np.zeros_like(feat_norm, dtype=np.uint8)
                    bev_heatmap_bgr = cv2.applyColorMap(feat_uint8, cv2.COLORMAP_VIRIDIS)  # (H, W, 3) BGR
                    bev_feat_avgpool_out = _normalize_u8(bev_feat.mean(dim=0).numpy())
                    bev_feat_maxpool_out = _normalize_u8(bev_feat.max(dim=0).values.numpy())
                except Exception as e:
                    print(f'  [warn] BEV feature heatmap: {e}')
                    _bev_feat_store[0] = None

            # ── Depth BEV activation ─────────────────────────────────────────────
            depth_bev_out = None
            depth_bev_gt_out = None
            expected_depth_cam_out = None
            if not args.no_depth_bev and _depth_net_store[0] is not None:
                try:
                    D_bins = 88  # num depth bins (first 88 channels of depth_net output)
                    depth_net_out = _depth_net_store[0]       # (B*N, D+C, fH, fW)
                    depth_logits  = depth_net_out[:, :D_bins].float()  # (B*N, 88, fH, fW)
                    depth_probs   = torch.softmax(depth_logits, dim=1) # (B*N, 88, fH, fW)
                    # coor: (B, N, D, fH, fW, 3) — needs model to be on GPU
                    with torch.no_grad():
                        img_inputs_list = data['img_inputs'][0]
                        img_inputs_gpu  = [
                            t.cuda() if isinstance(t, torch.Tensor) else t
                            for t in img_inputs_list
                        ]
                        prepared = model.module.prepare_inputs(img_inputs_gpu)
                        coor = model.module.img_view_transformer.get_ego_coor(
                            *prepared[1:7]
                        ).cpu()  # (B, N, D, fH, fW, 3)
                    N_c = coor.shape[1]
                    fH_c, fW_c = coor.shape[3], coor.shape[4]
                    depth_probs = depth_probs.view(1, N_c, D_bins, fH_c, fW_c)

                    # Expected depth per camera, normalized to [0,1] for image export.
                    d_min = float(grid_cfg.get('depth', [1.0, 45.0, 0.5])[0])
                    d_step = float(grid_cfg.get('depth', [1.0, 45.0, 0.5])[2])
                    d_max = d_min + D_bins * d_step
                    bin_centers = torch.arange(D_bins, dtype=torch.float32).view(1, 1, D_bins, 1, 1)
                    bin_centers = bin_centers * d_step + d_min
                    exp_depth_m = (depth_probs * bin_centers).sum(dim=2)  # (1, N, fH, fW)
                    expected_depth_cam_out = ((exp_depth_m - d_min) / max(d_max - d_min, 1e-6))
                    expected_depth_cam_out = expected_depth_cam_out.clamp(0.0, 1.0)[0].cpu().numpy().astype(np.float32)

                    depth_bev_out = _compute_depth_bev(
                        depth_probs, coor, grid_cfg, bev_size=200
                    )  # (200, 200) float32 [0,1]

                    # Optional GT ray map if UFM depth is present in the batch.
                    ufm_depth_gt_t = _extract_first_tensor(data.get('ufm_depth_gt'))
                    ufm_depth_valid_t = _extract_first_tensor(data.get('ufm_depth_valid'))
                    if ufm_depth_gt_t is not None and ufm_depth_valid_t is not None:
                        depth_bev_gt_out = _compute_gt_ray_bev(
                            ufm_depth_gt_t,
                            ufm_depth_valid_t,
                            coor,
                            grid_cfg,
                            bev_size=200,
                        )

                    _depth_net_store[0] = None
                except Exception as e:
                    print(f'  [warn] depth BEV: {e}')
                    import traceback; traceback.print_exc()

            # ── Camera backbone PCA-RGB feature vis ──────────────────────────────
            # Captures (6, 256, 16, 44) = ResNet+FPN output per camera, run PCA
            # to map 256 channels → 3 RGB channels showing semantic structure.
            cam_feat_pca_out = None
            cam_feat_avgpool_out = None
            cam_feat_maxpool_out = None
            if not args.no_cam_features and _cam_feat_store_backbone[0] is not None:
                try:
                    cam_feat = _cam_feat_store_backbone[0]
                    cam_feat_pca_out = _pca_rgb_cam(cam_feat)
                    cam_feat_avgpool_out = _pool_u8_cam(cam_feat, mode='avg')
                    cam_feat_maxpool_out = _pool_u8_cam(cam_feat, mode='max')
                    # (6, 16, 44, 3) uint8 RGB — upsampled to 256×704 in write_sample_mcap
                    _cam_feat_store_backbone[0] = None
                except Exception as e:
                    print(f'  [warn] cam feature PCA: {e}')

            # ── Raw DINOv2 teacher feature vis (loaded by pipeline) ───────────
            # Expects data['dinov2_encoder_features'] as {CAM_*: (C,H,W)}.
            dinov2_feat_pca_out = None
            dinov2_feat_avgpool_out = None
            dinov2_feat_maxpool_out = None
            if not args.no_dinov2_features:
                try:
                    dinov2_dict = _extract_first_dict(data.get('dinov2_encoder_features'))
                    if dinov2_dict is not None:
                        dinov2_feat = _stack_cam_feats_from_dict(dinov2_dict, CAM_ORDER)
                        if dinov2_feat is not None:
                            dinov2_feat_pca_out = _pca_rgb_cam(dinov2_feat)
                            dinov2_feat_avgpool_out = _pool_u8_cam(dinov2_feat, mode='avg')
                            dinov2_feat_maxpool_out = _pool_u8_cam(dinov2_feat, mode='max')
                except Exception as e:
                    print(f'  [warn] dinov2 feature PCA: {e}')

            # ── ConvNeXt teacher feature vis (run teacher on-the-fly) ──────────
            # If the model has a convnext_teacher, run it on the current frame's
            # images.  This mirrors what happens during training without needing
            # any pre-saved feature files.
            convnext_feat_pca_out = None
            convnext_feat_avgpool_out = None
            convnext_feat_maxpool_out = None
            _convnext_teacher = getattr(
                getattr(model, 'module', model), 'convnext_teacher', None)
            if _convnext_teacher is not None and not getattr(args, 'no_convnext_features', False):
                try:
                    with torch.no_grad():
                        # img_inputs[0]: (1, N, 3, H, W) on CPU from data loader
                        _imgs_t = data['img_inputs'][0][0]  # (1, N, 3, H, W)
                        _imgs_flat = _imgs_t.view(-1, *_imgs_t.shape[2:]).cuda()  # (N, 3, H, W)
                        _cn_feat = _convnext_teacher(_imgs_flat)  # (N, C_t, fH, fW)
                        _cn_feat_cpu = _cn_feat.cpu()
                    convnext_feat_pca_out    = _pca_rgb_cam(_cn_feat_cpu)
                    convnext_feat_avgpool_out = _pool_u8_cam(_cn_feat_cpu, mode='avg')
                    convnext_feat_maxpool_out = _pool_u8_cam(_cn_feat_cpu, mode='max')
                except Exception as e:
                    print(f'  [warn] ConvNeXt teacher features: {e}')

            write_sample_mcap(
                mcap_path=mcap_path,
                occ_pred=occ_pred_vis,
                centres=centres,
                timestamp_us=timestamp_us,
                imgs=imgs_out,
                intrinsics=intrins_out,
                cam2egos=cam2egos_out,
                lidar_pts=lidar_out,
                occ_gt=occ_gt_out,
                write_images=(not args.no_images) and (imgs_out is not None)
                             and (intrins_out is not None) and (cam2egos_out is not None),
                bev_heatmap=bev_heatmap_bgr,
                bev_float=bev_float_out,
                depth_bev_float=depth_bev_out,
                depth_bev_gt_float=depth_bev_gt_out,
                expected_depth_cam=expected_depth_cam_out,
                cam_feat_pca=cam_feat_pca_out,
                cam_feat_avgpool=cam_feat_avgpool_out,
                cam_feat_maxpool=cam_feat_maxpool_out,
                dinov2_feat_pca=dinov2_feat_pca_out,
                dinov2_feat_avgpool=dinov2_feat_avgpool_out,
                dinov2_feat_maxpool=dinov2_feat_maxpool_out,
                bev_feat_avgpool=bev_feat_avgpool_out,
                bev_feat_maxpool=bev_feat_maxpool_out,
                convnext_feat_pca=convnext_feat_pca_out,
                convnext_feat_avgpool=convnext_feat_avgpool_out,
                convnext_feat_maxpool=convnext_feat_maxpool_out,
                write_static_tfs=(orig_idx == sample_indices[0]),
                mgr=mgr,
            )
            xyz, _ = occ_to_points(occ_pred_vis, centres)
            total_voxels += len(xyz)
    finally:
        mgr.close()
        if _hook_handle is not None:
            _hook_handle.remove()
        if _depth_hook_handle is not None:
            _depth_hook_handle.remove()

    print(f'\nDone. Wrote {mcap_path}  ({len(sample_indices)} frames, {total_voxels} total occupied voxels)')


if __name__ == '__main__':
    main()
