"""
Visualise raw UFM depth maps alongside the actual camera image.

Usage:
    python vis_ufm_depth.py                       # first scene, all 6 cams
    python vis_ufm_depth.py --scene scene-0061   # specific scene
    python vis_ufm_depth.py --cam CAM_FRONT      # one camera only
    python vis_ufm_depth.py --frame 5            # 0-indexed frame in scene
    python vis_ufm_depth.py --save out.png       # save instead of showing

Depth is shown in three ways:
  Left  — raw camera image (from NuScenes data_root)
  Mid   — UFM depth map (full 450×800), viridis colormap
  Right — depth overlaid on camera image (valid pixels colourized)
"""
import argparse, glob, os, sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pickle

DATA_ROOT = 'data/nuscenes'
UFM_ROOT  = '../ufm_nuscenes/jobs/ufm_depth/Mini'

CAM_ORDER = [
    'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT',  'CAM_BACK',  'CAM_BACK_RIGHT',
]


def load_img(img_path):
    """Load a JPEG camera image as float32 H×W×3 in [0,1]."""
    from PIL import Image
    return np.array(Image.open(img_path)).astype(np.float32) / 255.0


def find_npz_for_info(info, cam):
    """Find the UFM npz for a given info dict + camera using the lidar timestamp."""
    scene_name = info.get('scene_name', '')
    ts = info.get('timestamp', 0)
    ts_str = f'{int(ts)}.000000'
    path = os.path.join(UFM_ROOT, scene_name, f'{ts_str}_{cam}_depth.npz')
    if os.path.exists(path):
        return path
    return None


def load_scene_info(ann_file, scene_name, frame_idx):
    """Pull camera filenames and timestamps from the pkl annotation file."""
    with open(ann_file, 'rb') as f:
        data = pickle.load(f)
    infos = data['infos'] if isinstance(data, dict) else data
    scene_infos = [i for i in infos if i.get('scene_token') or True]

    # filter by scene name via log_file or scene_token or just sequentially
    scene_infos_f = [i for i in infos if scene_name in str(i.get('lidar_path', ''))]
    if not scene_infos_f:
        scene_infos_f = infos  # fallback: use all

    if frame_idx >= len(scene_infos_f):
        frame_idx = 0
    return scene_infos_f[frame_idx]


def vis_frame(info, cams, save_path=None):
    """Visualise one frame: raw image | depth | overlay for each cam."""
    n = len(cams)
    fig, axes = plt.subplots(n, 3, figsize=(18, 3.5 * n))
    if n == 1:
        axes = axes[None, :]  # ensure 2-D

    cmap = cm.get_cmap('plasma')

    for row, cam in enumerate(cams):
        cam_info = info['cams'][cam]
        img_path = os.path.join(DATA_ROOT, cam_info['data_path'])
        npz_path = find_npz_for_info(info, cam)

        ax_img, ax_dep, ax_ov = axes[row]

        # --- camera image ---
        if os.path.exists(img_path):
            img = load_img(img_path)
            # UFM is 450×800 crop of the 900×1600 original; top-crop to 450×800
            img_crop = img[:450, :800]  # top half, left portion (UFM FOV)
            ax_img.imshow(img_crop)
        else:
            ax_img.text(0.5, 0.5, 'img not found', ha='center', va='center')
            img_crop = None
        ax_img.set_title(f'{cam}\ncamera image (450×800 crop)', fontsize=8)
        ax_img.axis('off')

        # --- depth map ---
        if npz_path and os.path.exists(npz_path):
            f = np.load(npz_path)
            depth, valid = f['depth'], f['valid']
            d_valid = depth[valid]
            d_min, d_max = d_valid.min(), d_valid.max()

            depth_vis = np.zeros((*depth.shape, 3))
            if d_max > d_min:
                normed = np.clip((depth - d_min) / (d_max - d_min), 0, 1)
                depth_vis = cmap(normed)[:, :, :3]
            depth_vis[~valid] = 0.05  # near-black for invalid pixels

            ax_dep.imshow(depth_vis)
            ax_dep.set_title(
                f'UFM depth  ({depth.shape[0]}×{depth.shape[1]})\n'
                f'valid={valid.mean()*100:.1f}%  range {d_min:.1f}–{d_max:.1f}m',
                fontsize=8)
        else:
            ax_dep.text(0.5, 0.5, 'npz not found', ha='center', va='center')
            depth, valid = None, None
        ax_dep.axis('off')

        # --- overlay ---
        if img_crop is not None and depth is not None:
            overlay = img_crop.copy()
            if d_max > d_min:
                normed = np.clip((depth - d_min) / (d_max - d_min), 0, 1)
                colors = cmap(normed)[:, :, :3]
                alpha = 0.85
                overlay[valid] = (1 - alpha) * img_crop[valid] + alpha * colors[valid]
            ax_ov.imshow(overlay)
            ax_ov.set_title('depth overlaid on image', fontsize=8)
        ax_ov.axis('off')

    scene_name = info.get('scene_name', '?')
    ts = info.get('timestamp', '?')
    plt.suptitle(
        f"UFM depth — {scene_name}  ts={ts}",
        fontsize=11, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f'Saved → {save_path}')
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', default=None, help='scene name, e.g. scene-0061')
    parser.add_argument('--frame', type=int, default=0, help='frame index within scene')
    parser.add_argument('--cam',   default=None, help='single camera name; default=all 6')
    parser.add_argument('--save',  default='vis_ufm_depth.png', help='output PNG path')
    parser.add_argument('--no-save', action='store_true', help='show interactively instead')
    args = parser.parse_args()

    ann_file = os.path.join(DATA_ROOT, 'bevdetv2-nuscenes_infos_mini_train.pkl')

    cams = [args.cam] if args.cam else CAM_ORDER

    # Load annotation to get file paths
    with open(ann_file, 'rb') as f:
        data = pickle.load(f)
    infos = data['infos'] if isinstance(data, dict) else data

    if args.scene:
        scene_infos = [i for i in infos if args.scene in str(i.get('lidar_path', ''))]
    else:
        scene_infos = infos

    if not scene_infos:
        print(f'No frames found for scene={args.scene}'); sys.exit(1)

    idx = min(args.frame, len(scene_infos) - 1)
    info = scene_infos[idx]
    print(f'Visualising frame {idx}/{len(scene_infos)-1}')
    print(f'  lidar_path: {info.get("lidar_path", "?")}')

    save_path = None if args.no_save else args.save
    if save_path is None:
        matplotlib.use('TkAgg')

    vis_frame(info, cams, save_path=save_path)


if __name__ == '__main__':
    main()
