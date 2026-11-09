# Copyright (c) OpenMMLab. All rights reserved.
import os
# In LoadUFMDepth._downsample_depth()
from scipy.ndimage import zoom
import mmcv
import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # tolerate truncated JPEGs in NuScenes
from pyquaternion import Quaternion
from pathlib import Path
from mmdet3d.core.points import BasePoints, get_points_type
from mmdet.datasets.pipelines import LoadAnnotations, LoadImageFromFile
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.datasets.builder import PIPELINES
from torchvision.transforms.functional import rotate
import cv2

def mmlabNormalize(img):
    from mmcv.image.photometric import imnormalize
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    to_rgb = True
    img = imnormalize(np.array(img), mean, std, to_rgb)
    img = torch.tensor(img).float().permute(2, 0, 1).contiguous()
    return img


@PIPELINES.register_module()
class PrepareImageInputs(object):
    def __init__(
            self,
            data_config,
            is_train=False,
            sequential=False,
            use_ufm_resize=False,  # ✅ NEW FLAG
    ):
        self.is_train = is_train
        self.data_config = data_config
        self.normalize_img = mmlabNormalize
        self.sequential = sequential
        self.use_ufm_resize = use_ufm_resize  # ✅ STORE FLAG
        
        # ✅ Log resize mode
        if use_ufm_resize:
            print("\n" + "="*80)
            print("🔧 UFM RESIZE MODE ENABLED (No Cropping)")
            print("="*80)
            print(f"Target size: {data_config['input_size']}")
            print(f"Will resize WITHOUT random crop (matches DINOv2 preprocessing)")
            print("="*80 + "\n")


    def choose_cams(self):
        if self.is_train and self.data_config['Ncams'] < len(
                self.data_config['cams']):
            cam_names = np.random.choice(
                self.data_config['cams'],
                self.data_config['Ncams'],
                replace=False)
        else:
            cam_names = self.data_config['cams']
        return cam_names

    def sample_augmentation(self, H, W, flip=None, scale=None):
        """
        Generate augmentation parameters.
        
        If use_ufm_resize=True, returns params for simple resize (no crop).
        Otherwise, uses original FlashOcc augmentation.
        """
        fH, fW = self.data_config['input_size']
        
        # ✅ UFM MODE: Simple resize, no crop
        if self.use_ufm_resize:
            # Calculate resize ratio to match target size
            resize_h = fH / H
            resize_w = fW / W
            
            if self.is_train:
                # Still allow flip augmentation
                flip = self.data_config.get('flip', False) and np.random.choice([0, 1])
                rotate = 0  # No rotation in UFM mode
            else:
                flip = False if flip is None else flip
                rotate = 0
            
            # Resize to exact target size
            resize_dims = (fW, fH)
            
            # No crop - use full resized image
            crop = (0, 0, fW, fH)
            
            # Use average of H/W resize ratios
            resize = (resize_h + resize_w) / 2.0
            
            return resize, resize_dims, crop, flip, rotate
        
        # ✅ ORIGINAL FLASHOCC MODE: Random resize + crop
        else:
            if self.is_train:
                resize = float(fW) / float(W)
                resize += np.random.uniform(*self.data_config['resize'])
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = int((1 - np.random.uniform(*self.data_config['crop_h'])) *
                             newH) - fH
                crop_w = int(np.random.uniform(0, max(0, newW - fW)))
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
                flip = self.data_config['flip'] and np.random.choice([0, 1])
                
                rotate = np.random.uniform(*self.data_config['rot'])
            else:
                resize = float(fW) / float(W)
                if scale is not None:
                    resize += scale
                else:
                    resize += self.data_config.get('resize_test', 0.0)
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = int((1 - np.mean(self.data_config['crop_h'])) * newH) - fH
                crop_w = int(max(0, newW - fW) / 2)
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
                flip = False if flip is None else flip
                rotate = 0
            
            return resize, resize_dims, crop, flip, rotate

    def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        """
        Apply transformations to image.
        
        In UFM mode, this becomes a simple resize.
        """
        # ✅ UFM MODE: Direct resize (crop should be (0, 0, W, H))
        if self.use_ufm_resize:
            img = img.resize(resize_dims, Image.BILINEAR)
            
            if flip:
                img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
            
            # No rotation in UFM mode
            return img
        
        # ✅ ORIGINAL MODE: Resize, crop, flip, rotate
        else:
            img = img.resize(resize_dims)
            img = img.crop(crop)
            if flip:
                img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
            img = img.rotate(rotate)
            return img

    def get_rot(self, h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])

    def img_transform(self, img, post_rot, post_tran, resize, resize_dims,
                      crop, flip, rotate):
        """
        Transform image and compute post-processing matrices.
        
        In UFM mode, post-processing is simpler (just resize + flip).
        """
            # Apply image transform
        if self.use_ufm_resize:
            fH, fW = self.data_config['input_size']
            orig_H, orig_W = img.height, img.width  # ← grab BEFORE resize
    
        img = self.img_transform_core(img, resize_dims, crop, flip, rotate)
    
        if self.use_ufm_resize:
            post_rot = torch.eye(2)
            post_rot[0, 0] = fW / orig_W
            post_rot[1, 1] = fH / orig_H
            post_tran = torch.zeros(2)
        
            if flip:
                A = torch.Tensor([[-1, 0], [0, 1]])
                b = torch.Tensor([fW, 0])
                post_rot = A.matmul(post_rot)
                post_tran = A.matmul(post_tran) + b
        
            return img, post_rot, post_tran
        
        # ✅ ORIGINAL MODE: Full post-processing
        else:
            post_rot *= resize
            post_tran -= torch.Tensor(crop[:2])
            if flip:
                A = torch.Tensor([[-1, 0], [0, 1]])
                b = torch.Tensor([crop[2] - crop[0], 0])
                post_rot = A.matmul(post_rot)
                post_tran = A.matmul(post_tran) + b
            A = self.get_rot(rotate / 180 * np.pi)
            b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
            b = A.matmul(-b) + b
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
            
            return img, post_rot, post_tran

    def get_sensor_transforms(self, info, cam_name):
        """
        Args:
            info:
            cam_name: 当前要读取的CAM.
        Returns:
            sensor2ego: (4, 4)
            ego2global: (4, 4)
        """
        w, x, y, z = info['cams'][cam_name]['sensor2ego_rotation']      # 四元数格式
        # sensor to ego
        sensor2ego_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)     # (3, 3)
        sensor2ego_tran = torch.Tensor(
            info['cams'][cam_name]['sensor2ego_translation'])   # (3, )
        sensor2ego = sensor2ego_rot.new_zeros((4, 4))
        sensor2ego[3, 3] = 1
        sensor2ego[:3, :3] = sensor2ego_rot
        sensor2ego[:3, -1] = sensor2ego_tran

        # ego to global
        w, x, y, z = info['cams'][cam_name]['ego2global_rotation']      # 四元数格式
        ego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)     # (3, 3)
        ego2global_tran = torch.Tensor(
            info['cams'][cam_name]['ego2global_translation'])   # (3, )
        ego2global = ego2global_rot.new_zeros((4, 4))
        ego2global[3, 3] = 1
        ego2global[:3, :3] = ego2global_rot
        ego2global[:3, -1] = ego2global_tran
        return sensor2ego, ego2global

    def get_inputs(self, results, flip=None, scale=None):
        """
        Args:
            results:
            flip:
            scale:

        Returns:
            imgs:  (N_views, 3, H, W)
            sensor2egos: (N_views, 4, 4)
            ego2globals: (N_views, 4, 4)
            intrins:     (N_views, 3, 3)
            post_rots:   (N_views, 3, 3)
            post_trans:  (N_views, 3)
        """
        imgs = []
        sensor2egos = []
        ego2globals = []
        intrins = []
        post_rots = []
        post_trans = []
        cam_names = self.choose_cams()
        results['cam_names'] = cam_names
        canvas = []
        
        # ✅ NEW: Generate flip ONCE per sample (BEFORE camera loop)
        cam_flips = {}  # track per-camera flip for LoadUFMDepth

        for cam_name in cam_names:
            cam_data = results['curr']['cams'][cam_name]
            filename = cam_data['data_path']
            img = Image.open(filename)

            # Initialize augmentation matrices
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            intrin = torch.Tensor(cam_data['cam_intrinsic'])

            # Get camera transformations
            sensor2ego, ego2global = \
                self.get_sensor_transforms(results['curr'], cam_name)

            # Per-camera augmentation sampling (matches original behavior:
            # flip is re-sampled independently for each camera each training step)
            img_augs = self.sample_augmentation(
                H=img.height, W=img.width,
                flip=flip,    
                scale=scale
            )
            resize, resize_dims, crop, flip_used, rotate = img_augs

            # Track per-camera flip decision for DINOv2/UFM depth loading
            cam_flips[cam_name] = bool(flip_used)
            if self.use_ufm_resize:
                if not hasattr(self, '_cam_flips'):
                    self._cam_flips = {}
                self._cam_flips[cam_name] = bool(flip_used)

            # Apply transformations
            img, post_rot2, post_tran2 = \
                self.img_transform(img, post_rot,
                                post_tran,
                                resize=resize,
                                resize_dims=resize_dims,
                                crop=crop,
                                flip=flip_used,
                                rotate=rotate)

            # Convert to 3x3 augmentation matrices
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            canvas.append(np.array(img))
            imgs.append(self.normalize_img(img))

            if self.sequential:
                assert 'adjacent' in results
                for adj_info in results['adjacent']:
                    filename_adj = adj_info['cams'][cam_name]['data_path']
                    img_adjacent = Image.open(filename_adj)
                    # Apply same augmentation to adjacent frames
                    img_adjacent = self.img_transform_core(
                        img_adjacent,
                        resize_dims=resize_dims,
                        crop=crop,
                        flip=flip_used,
                        rotate=rotate)
                    imgs.append(self.normalize_img(img_adjacent))

            intrins.append(intrin)
            sensor2egos.append(sensor2ego)
            ego2globals.append(ego2global)
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        if self.sequential:
            for adj_info in results['adjacent']:
                post_trans.extend(post_trans[:len(cam_names)])
                post_rots.extend(post_rots[:len(cam_names)])
                intrins.extend(intrins[:len(cam_names)])

                for cam_name in cam_names:
                    sensor2ego, ego2global = \
                        self.get_sensor_transforms(adj_info, cam_name)
                    sensor2egos.append(sensor2ego)
                    ego2globals.append(ego2global)

        imgs = torch.stack(imgs)
        sensor2egos = torch.stack(sensor2egos)
        ego2globals = torch.stack(ego2globals)
        intrins = torch.stack(intrins)
        post_rots = torch.stack(post_rots)
        post_trans = torch.stack(post_trans)
        results['canvas'] = canvas
        results['cam_flips'] = cam_flips  # for LoadUFMDepth flip support

        return imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans

    # Around line 200 in PrepareImageInputs.__call__()
    def __call__(self, results):
        
        results['img_inputs'] = self.get_inputs(results)
        
        # ✅ NEW: expose flip state so LoadDINOv2Features can pick the right .npz
        # Only relevant when use_ufm_resize=True AND use_flip_features=True in loader.
        # For all other configs this is ignored.
        if self.use_ufm_resize:
            # Per-camera flip dict: {'CAM_FRONT': True, 'CAM_BACK': False, ...}
            results['img_flip'] = getattr(self, '_cam_flips', {})
            self._cam_flips = {}  # reset for next sample
        else:
            results['img_flip'] = {}  # empty dict = no flip info
        
        # # ✅ DEBUGGING: Save first 2 samples for comparison
        # if not hasattr(self, '_debug_save_counter'):
        #     self._debug_save_counter = 0
        
        # if self._debug_save_counter < 2:
        #     import cv2
        #     from pathlib import Path
            
        #     debug_dir = Path("debug_flashocc_images")
        #     debug_dir.mkdir(exist_ok=True)
            
        #     imgs = results['img_inputs'][0]  # (N, 3, H, W)
        #     cam_names = results.get('cam_names', [f'cam_{i}' for i in range(imgs.shape[0])])
        #     timestamp = results.get('timestamp', self._debug_save_counter)
        #     scene_name = results.get('scene_name', 'unknown')
            
        #     print(f"\n{'='*80}")
        #     print(f"🔍 FLASHOCC IMAGE SAVING - Sample {self._debug_save_counter}")
        #     print(f"Scene: {scene_name}, Timestamp: {timestamp}")
        #     print(f"{'='*80}")
            
        #     for i, cam_name in enumerate(cam_names):
        #         # Denormalize from mmlab normalization
        #         img = imgs[i].cpu().numpy()  # (3, H, W)
        #         mean = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
        #         std = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)
        #         img = img * std + mean
        #         img = img.transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
                
        #         # Save with scene name and timestamp
        #         save_path = debug_dir / f"{scene_name}_{timestamp}_{cam_name}_flashocc.png"
        #         cv2.imwrite(str(save_path), img)  # ✅ CORRECT - already BGR!
                
        #         print(f"  ✅ Saved: {save_path.name}")
        #         print(f"     Shape: {img.shape}, dtype: {img.dtype}")
        #         print(f"     Min/Max: {img.min()}/{img.max()}")
        
        # self._debug_save_counter += 1
        
        # # ✅ STOP after 2 samples
        # if self._debug_save_counter >= 2:
        #     print("\n🛑 STOPPING TRAINING AFTER 2 SAMPLES FOR DEBUGGING")
        #     import sys
        #     sys.exit(0)
            # ✅ STEP 2: THEN check against DINOv2 features (if available)
        if 'dinov2_features' in results and results.get('dinov2_available', False):
            flashocc_img = results['img_inputs'][0][0]  # First camera, BCHW
            
            # Get first camera name
            cam_names = results.get('cam_names', [])
            if len(cam_names) > 0:
                first_cam = cam_names[0]
                
                # Check if this camera has DINOv2 features with debug images
                if first_cam in results['dinov2_features']:
                    dinov2_data = results['dinov2_features'][first_cam]
                    
                    # Only run if UFM saved the debug images
                    if isinstance(dinov2_data, dict) and 'scaled_img0_debug' in dinov2_data:
                        ufm_img = dinov2_data['scaled_img0_debug']  # Should be CHW or BCHW
                        
                        # Handle batch dimension if present
                        if ufm_img.ndim == 4:
                            ufm_img = ufm_img[0]  # Remove batch dim -> CHW
                        
                        # Check if shapes match
                        print(f"\n{'='*80}")
                        print(f"🔍 IMAGE COMPARISON - {first_cam}")
                        print(f"{'='*80}")
                        print(f"FlashOcc img shape: {flashocc_img.shape}")
                        print(f"UFM img shape: {ufm_img.shape}")
                        
                        # Check if values are close (after accounting for normalization)
                        diff = torch.abs(flashocc_img - ufm_img).mean()
                        print(f"Mean pixel difference: {diff.item():.6f}")
                        
                        if diff > 0.01:
                            print("⚠️  WARNING: Images don't match! Preprocessing differs.")
                        else:
                            print("✅ Images match! Preprocessing is correct.")
                        print(f"{'='*80}\n")
        return results

@PIPELINES.register_module()
class LoadAnnotationsBEVDepth(object):
    def __init__(self, bda_aug_conf, classes, is_train=True):
        self.bda_aug_conf = bda_aug_conf
        self.is_train = is_train
        self.classes = classes

    def sample_bda_augmentation(self):
        """Generate bda augmentation values based on bda_config."""
        if self.is_train:
            rotate_bda = np.random.uniform(*self.bda_aug_conf['rot_lim'])
            scale_bda = np.random.uniform(*self.bda_aug_conf['scale_lim'])
            flip_dx = np.random.uniform() < self.bda_aug_conf['flip_dx_ratio']
            flip_dy = np.random.uniform() < self.bda_aug_conf['flip_dy_ratio']
        else:
            rotate_bda = 0
            scale_bda = 1.0
            flip_dx = False
            flip_dy = False
        return rotate_bda, scale_bda, flip_dx, flip_dy

    def bev_transform(self, gt_boxes, rotate_angle, scale_ratio, flip_dx,
                      flip_dy):
        """
        Args:
            gt_boxes: (N, 9)
            rotate_angle:
            scale_ratio:
            flip_dx: bool
            flip_dy: bool

        Returns:
            gt_boxes: (N, 9)
            rot_mat: (3, 3）
        """
        rotate_angle = torch.tensor(rotate_angle / 180 * np.pi)
        rot_sin = torch.sin(rotate_angle)
        rot_cos = torch.cos(rotate_angle)
        rot_mat = torch.Tensor([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0],
                                [0, 0, 1]])
        scale_mat = torch.Tensor([[scale_ratio, 0, 0], [0, scale_ratio, 0],
                                  [0, 0, scale_ratio]])
        flip_mat = torch.Tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if flip_dx:     # 沿着y轴翻转
            flip_mat = flip_mat @ torch.Tensor([[-1, 0, 0], [0, 1, 0],
                                                [0, 0, 1]])
        if flip_dy:     # 沿着x轴翻转
            flip_mat = flip_mat @ torch.Tensor([[1, 0, 0], [0, -1, 0],
                                                [0, 0, 1]])
        rot_mat = flip_mat @ (scale_mat @ rot_mat)    # 变换矩阵(3, 3)
        if gt_boxes.shape[0] > 0:
            gt_boxes[:, :3] = (
                rot_mat @ gt_boxes[:, :3].unsqueeze(-1)).squeeze(-1)     # 变换后的3D框中心坐标
            gt_boxes[:, 3:6] *= scale_ratio    # 变换后的3D框尺寸
            gt_boxes[:, 6] += rotate_angle     # 旋转后的3D框的方位角
            # 翻转也会进一步改变方位角
            if flip_dx:
                gt_boxes[:, 6] = 2 * torch.asin(torch.tensor(1.0)) - gt_boxes[:, 6]
            if flip_dy:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
            gt_boxes[:, 7:] = (
                rot_mat[:2, :2] @ gt_boxes[:, 7:].unsqueeze(-1)).squeeze(-1)
        return gt_boxes, rot_mat

    def __call__(self, results):
        gt_boxes, gt_labels = results['ann_infos']      # (N_gt, 9),  (N_gt, )
        gt_boxes, gt_labels = torch.Tensor(gt_boxes), torch.tensor(gt_labels)
        rotate_bda, scale_bda, flip_dx, flip_dy = self.sample_bda_augmentation()

        bda_mat = torch.zeros(4, 4)
        bda_mat[3, 3] = 1
        # gt_boxes: (N, 9)  BEV增广变换后的3D框
        # bda_rot: (3, 3)   BEV增广矩阵, 包括旋转、缩放和翻转.
        gt_boxes, bda_rot = self.bev_transform(gt_boxes, rotate_bda, scale_bda,
                                               flip_dx, flip_dy)
        bda_mat[:3, :3] = bda_rot

        if len(gt_boxes) == 0:
            gt_boxes = torch.zeros(0, 9)
        results['gt_bboxes_3d'] = \
            LiDARInstance3DBoxes(gt_boxes, box_dim=gt_boxes.shape[-1],
                                 origin=(0.5, 0.5, 0.5))
        results['gt_labels_3d'] = gt_labels

        imgs, sensor2egos, ego2globals, intrins = results['img_inputs'][:4]
        post_rots, post_trans = results['img_inputs'][4:]
        results['img_inputs'] = (imgs, sensor2egos, ego2globals, intrins, post_rots,
                                 post_trans, bda_rot)

        results['flip_dx'] = flip_dx
        results['flip_dy'] = flip_dy
        results['rotate_bda'] = rotate_bda
        results['scale_bda'] = scale_bda

        # if 'voxel_semantics' in results:
        #     if flip_dx:
        #         results['voxel_semantics'] = results['voxel_semantics'][::-1, ...].copy()
        #         results['mask_lidar'] = results['mask_lidar'][::-1, ...].copy()
        #         results['mask_camera'] = results['mask_camera'][::-1, ...].copy()
        #     if flip_dy:
        #         results['voxel_semantics'] = results['voxel_semantics'][:, ::-1, ...].copy()
        #         results['mask_lidar'] = results['mask_lidar'][:, ::-1, ...].copy()
        #         results['mask_camera'] = results['mask_camera'][:, ::-1, ...].copy()

        return results


@PIPELINES.register_module()
class PointToMultiViewDepth(object):
    def __init__(self, grid_config, downsample=1):
        self.downsample = downsample
        self.grid_config = grid_config

    def points2depthmap(self, points, height, width):
        """
        Args:
            points: (N_points, 3):  3: (u, v, d)
            height: int
            width: int

        Returns:
            depth_map：(H, W)
        """
        height, width = height // self.downsample, width // self.downsample
        depth_map = torch.zeros((height, width), dtype=torch.float32)
        coor = torch.round(points[:, :2] / self.downsample)     # (N_points, 2)  2: (u, v)
        depth = points[:, 2]    # (N_points, )哦
        kept1 = (coor[:, 0] >= 0) & (coor[:, 0] < width) & (
            coor[:, 1] >= 0) & (coor[:, 1] < height) & (
                depth < self.grid_config['depth'][1]) & (
                    depth >= self.grid_config['depth'][0])
        # 获取有效投影点.
        coor, depth = coor[kept1], depth[kept1]    # (N, 2), (N, )
        ranks = coor[:, 0] + coor[:, 1] * width
        sort = (ranks + depth / 100.).argsort()
        coor, depth, ranks = coor[sort], depth[sort], ranks[sort]
        kept2 = torch.ones(coor.shape[0], device=coor.device, dtype=torch.bool)
        kept2[1:] = (ranks[1:] != ranks[:-1])
        coor, depth = coor[kept2], depth[kept2]
        coor = coor.to(torch.long)
        depth_map[coor[:, 1], coor[:, 0]] = depth
        return depth_map

    def __call__(self, results):
        points_lidar = results['points']
        imgs, sensor2egos, ego2globals, intrins = results['img_inputs'][:4]
        post_rots, post_trans, bda = results['img_inputs'][4:]
        depth_map_list = []
        for cid in range(len(results['cam_names'])):
            cam_name = results['cam_names'][cid]    # CAM_TYPE
            # 猜测liadr和cam不是严格同步的，因此lidar_ego和cam_ego可能会不一致.
            # 因此lidar-->cam的路径不采用:   lidar --> ego --> cam
            # 而是： lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2lidarego = np.eye(4, dtype=np.float32)
            lidar2lidarego[:3, :3] = Quaternion(
                results['curr']['lidar2ego_rotation']).rotation_matrix
            lidar2lidarego[:3, 3] = results['curr']['lidar2ego_translation']
            lidar2lidarego = torch.from_numpy(lidar2lidarego)

            lidarego2global = np.eye(4, dtype=np.float32)
            lidarego2global[:3, :3] = Quaternion(
                results['curr']['ego2global_rotation']).rotation_matrix
            lidarego2global[:3, 3] = results['curr']['ego2global_translation']
            lidarego2global = torch.from_numpy(lidarego2global)

            cam2camego = np.eye(4, dtype=np.float32)
            cam2camego[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['sensor2ego_rotation']).rotation_matrix
            cam2camego[:3, 3] = results['curr']['cams'][cam_name][
                'sensor2ego_translation']
            cam2camego = torch.from_numpy(cam2camego)

            camego2global = np.eye(4, dtype=np.float32)
            camego2global[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['ego2global_rotation']).rotation_matrix
            camego2global[:3, 3] = results['curr']['cams'][cam_name][
                'ego2global_translation']
            camego2global = torch.from_numpy(camego2global)

            cam2img = np.eye(4, dtype=np.float32)
            cam2img = torch.from_numpy(cam2img)
            cam2img[:3, :3] = intrins[cid]

            # lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2cam = torch.inverse(camego2global.matmul(cam2camego)).matmul(
                lidarego2global.matmul(lidar2lidarego))
            lidar2img = cam2img.matmul(lidar2cam)
            points_img = points_lidar.tensor[:, :3].matmul(
                lidar2img[:3, :3].T) + lidar2img[:3, 3].unsqueeze(0)     # (N_points, 3)  3: (ud, vd, d)
            points_img = torch.cat(
                [points_img[:, :2] / points_img[:, 2:3], points_img[:, 2:3]],
                1)      # (N_points, 3):  3: (u, v, d)

            # 再考虑图像增广
            points_img = points_img.matmul(
                post_rots[cid].T) + post_trans[cid:cid + 1, :]      # (N_points, 3):  3: (u, v, d)
            depth_map = self.points2depthmap(points_img,
                                             imgs.shape[2],     # H
                                             imgs.shape[3]      # W
                                             )
            depth_map_list.append(depth_map)
        depth_map = torch.stack(depth_map_list)
        results['gt_depth'] = depth_map
        return results


@PIPELINES.register_module()
class LoadOccGTFromFile(object):
    def __call__(self, results):
        occ_gt_path = results['occ_gt_path']
        occ_gt_path = os.path.join(occ_gt_path, "labels.npz")

        occ_labels = np.load(occ_gt_path)
        semantics = occ_labels['semantics']
        mask_lidar = occ_labels['mask_lidar']
        mask_camera = occ_labels['mask_camera']

        semantics = torch.from_numpy(semantics)
        mask_lidar = torch.from_numpy(mask_lidar)
        mask_camera = torch.from_numpy(mask_camera)

        if results.get('flip_dx', False):
            semantics = torch.flip(semantics, [0])
            mask_lidar = torch.flip(mask_lidar, [0])
            mask_camera = torch.flip(mask_camera, [0])

        if results.get('flip_dy', False):
            semantics = torch.flip(semantics, [1])
            mask_lidar = torch.flip(mask_lidar, [1])
            mask_camera = torch.flip(mask_camera, [1])

        results['voxel_semantics'] = semantics
        results['mask_lidar'] = mask_lidar
        results['mask_camera'] = mask_camera

        return results


@PIPELINES.register_module()
class LoadDINOv2Features(object):
    """Load pre-computed DINOv2 features from UFM (NEW consolidated structure).
    
    NEW Structure:
        dinov2_features/
        ├── encoder/
        │   └── scene-XXXX/
        │       └── timestamp1_to_timestamp2.npz  # ALL cameras in ONE file
        └── attention/
            └── scene-XXXX/
                └── timestamp1_to_timestamp2.npz  # ALL cameras in ONE file
    
    Args:
        dinov2_root (str): Root path to dinov2_features folder
        use_encoder_only (bool): If True, only load encoder features (not attention)
        use_encoder_layer (list): Which encoder layers to load [0, 1]
        debug (bool): Enable debug logging
    """
    
    def __init__(
        self, 
        dinov2_root='../ufm_nuscenes/dinov2_features',
        use_encoder_only=True,
        use_encoder_layer=1,
        use_flip_features=False,   # ✅ NEW: False = old path, True = new flip-aware path
        debug=True
    ):
        self.dinov2_root = dinov2_root
        self.use_encoder_only = use_encoder_only
        self.use_encoder_layer = use_encoder_layer
        self.use_flip_features = use_flip_features  # ✅ NEW
        self.debug = debug
        
        # Verify path exists
        if not os.path.exists(dinov2_root):
            raise FileNotFoundError(
                f"DINOv2 features root not found: {dinov2_root}\n"
                f"Please check the path relative to your working directory."
            )
        
        if self.debug:
            print(f"[DINOv2] Initialized loader (NEW structure)")
            print(f"[DINOv2] Root: {os.path.abspath(dinov2_root)}")
            print(f"[DINOv2] Encoder only: {use_encoder_only}")
    
    def _format_timestamp(self, timestamp):
        """Convert timestamp to microsecond string format (matching UFM)."""
        
        # ✅ FlashOcc PKL already stores microseconds as int
        if isinstance(timestamp, (int, np.integer)):
            timestamp_us = int(timestamp)
        elif isinstance(timestamp, float):
            # Just in case: handle float seconds
            timestamp_us = int(timestamp * 1e6)
        else:
            raise TypeError(f"Unexpected timestamp type: {type(timestamp)}")
        
        # ✅ Match UFM's exact format: "1535489296547795.000000"
        return f"{timestamp_us}.000000"
        
    def _find_matching_npz(self, scene_name, current_timestamp, feature_type='encoder'):
        """
        Find .npz file for this timestamp (flip-agnostic).
        
        Per-camera flip is handled in _load_encoder_features().
        
        PATH A (use_flip_features=True):
            Files named: {src}_to_{tgt}_original.npz and {src}_to_{tgt}_flipped.npz
            We return the _original.npz file, then _load_encoder_features 
            will swap to _flipped.npz for cameras that need it.
        
        PATH B (use_flip_features=False):
            Files named: {src}_to_{tgt}.npz (no suffix)
            Returns the base .npz file.
        """
        feature_dir = os.path.join(self.dinov2_root, feature_type, scene_name)
        
        if not os.path.exists(feature_dir):
            if self.debug:
                print(f"[DINOv2] Directory not found: {feature_dir}")
            return None, None
        
        current_ts_str = self._format_timestamp(current_timestamp)
        all_npz = sorted([f for f in os.listdir(feature_dir) if f.endswith('.npz')])
        
        if len(all_npz) == 0:
            if self.debug:
                print(f"[DINOv2] No .npz files in {feature_dir}")
            return None, None
        
        # ══════════════════════════════════════════════════════════════
        # PATH A: flip-aware mode (two files per timestamp)
        # ══════════════════════════════════════════════════════════════
        if self.use_flip_features:
            # Filter for _original.npz files only (base reference)
            candidates = [f for f in all_npz if f.endswith('_original.npz')]
            
            if len(candidates) == 0:
                if self.debug:
                    print(f"[DINOv2] ❌ No _original.npz files in {feature_dir}")
                return None, None
            
            # Step 1: Match as SOURCE
            for npz_file in candidates:
                base = npz_file[:-len('_original.npz')]
                parts = base.split('_to_')
                if len(parts) != 2:
                    continue
                source_ts, target_ts = parts
                if source_ts == current_ts_str:
                    return os.path.join(feature_dir, npz_file), 'source'
            
            # Step 2: First-frame fallback (match as TARGET)
            first_candidate = candidates[0]
            base = first_candidate[:-len('_original.npz')]
            parts = base.split('_to_')
            if len(parts) == 2 and parts[1] == current_ts_str:
                if self.debug:
                    print(f"[DINOv2] ⚠️ First frame: {first_candidate}")
                return os.path.join(feature_dir, first_candidate), 'target'
            
            if self.debug:
                print(f"[DINOv2] ❌ No match for: {current_ts_str}")
            return None, None
        
        # ══════════════════════════════════════════════════════════════
        # PATH B: original mode (one file per timestamp, no suffix)
        # ══════════════════════════════════════════════════════════════
        else:
            # Exclude any suffixed files
            candidates = [
                f for f in all_npz
                if not f.endswith('_original.npz') and not f.endswith('_flipped.npz')
            ]
            
            if len(candidates) == 0:
                if self.debug:
                    print(f"[DINOv2] ❌ No un-suffixed .npz files in {feature_dir}")
                return None, None
            
            # Step 1: Match as SOURCE
            for npz_file in candidates:
                parts = npz_file.replace('.npz', '').split('_to_')
                if len(parts) != 2:
                    continue
                source_ts, target_ts = parts
                if source_ts == current_ts_str:
                    return os.path.join(feature_dir, npz_file), 'source'
            
            # Step 2: First-frame fallback
            first_candidate = candidates[0]
            parts = first_candidate.replace('.npz', '').split('_to_')
            if len(parts) == 2 and parts[1] == current_ts_str:
                if self.debug:
                    print(f"[DINOv2] ⚠️ First frame: {first_candidate}")
                return os.path.join(feature_dir, first_candidate), 'target'
            
            if self.debug:
                print(f"[DINOv2] ❌ No match for: {current_ts_str}")
            return None, None
        
    # projects/mmdet3d_plugin/datasets/pipelines/loading.py

    def _load_encoder_features(self, npz_path, role, cam_name, flip=False):
        """Load encoder features for one camera, selecting flipped or original file."""
        
        # ✅ CRITICAL FIX: Use the parameter DIRECTLY, don't create a copy
        # The bug was that Python was keeping references to the same string object
        
        # Swap to _flipped.npz if needed
        if self.use_flip_features:
            if flip:
                actual_path = npz_path.replace('_original.npz', '_flipped.npz')
            else:
                actual_path = npz_path
        else:
            actual_path = npz_path
        
        # ✅ DEBUG PRINT 1 - Use cam_name DIRECTLY
        print(f"\n🔍 Loading {cam_name} (flip={flip}):")
        print(f"   File: {Path(actual_path).name}")
        
        try:
            data = np.load(actual_path, allow_pickle=True)
        except Exception as e:
            print(f"   ❌ Error loading: {e}")
            return None
        
        # ✅ DEBUG PRINT 2
        available_cams = sorted(list(set([k.split('/')[0] for k in data.keys() if '/' in k])))
        print(f"   Available cameras: {available_cams}")
        
        # ✅ CRITICAL: Build key IMMEDIATELY using cam_name parameter
        features_identical_key = f"{cam_name}/features_identical"
        
        if features_identical_key not in data:
            print(f"   ❌ {cam_name} NOT FOUND!")
            return None
        
        features_identical = bool(data[features_identical_key])
        
        # ✅ Build key using cam_name DIRECTLY (not a variable that could change)
        if role == 'source' or features_identical:
            feature_key = f"{cam_name}/source_encoder_{self.use_encoder_layer}"
        else:
            feature_key = f"{cam_name}/target_encoder_{self.use_encoder_layer}"
        
        print(f"   Attempting to load: {feature_key}")
        
        if feature_key not in data:
            print(f"   ❌ Key not found!")
            print(f"   Available keys for {cam_name}:")
            cam_keys = sorted([k for k in data.keys() if k.startswith(cam_name)])
            for k in cam_keys[:5]:  # Print first 5
                print(f"      - {k}")
            return None
        
        # ✅ Extract
        feat = data[feature_key]
        print(f"   ✅ SUCCESS: Loaded {feat.shape}")
        
        # Remove batch dimension if present
        if feat.ndim == 4 and feat.shape[0] == 1:
            feat = feat.squeeze(0)
        
        return feat
            
    def __call__(self, results):
        """Load DINOv2 features for all cameras."""
        scene_name = results.get('scene_name', None)
        timestamp = results.get('timestamp', None)
        cam_names = results.get('cam_names', [])
        
        # ═══════════════════════════════════════════════════════════
        # ✅ DEBUG BLOCK 1: Show what FlashOcc is looking for
        # ═══════════════════════════════════════════════════════════
        if timestamp:
            formatted_ts = self._format_timestamp(timestamp)
            print(f"\n{'🔍 FLASHOCC':-^80}")
            print(f"Scene: {scene_name}")
            print(f"Timestamp (raw): {timestamp}")
            print(f"Timestamp (formatted): {formatted_ts}")
            print(f"Cameras: {cam_names}")
            
            # Show available .npz files in this scene
            encoder_dir = Path(self.dinov2_root) / "encoder" / scene_name
            if encoder_dir.exists():
                npz_files = sorted([f.name for f in encoder_dir.glob("*.npz")])
                print(f"\nAvailable .npz files ({len(npz_files)} total):")
                
                # Show first 3 and last 3
                for fname in npz_files[:3]:
                    print(f"  {fname}")
                if len(npz_files) > 6:
                    print(f"  ... ({len(npz_files)-6} more) ...")
                for fname in npz_files[-3:]:
                    print(f"  {fname}")
            else:
                print(f"⚠️  ERROR: Directory not found: {encoder_dir}")
            print(f"{'':-^80}")
        
        # ═══════════════════════════════════════════════════════════
        # ORIGINAL CODE (unchanged)
        # ═══════════════════════════════════════════════════════════
        if scene_name is None or timestamp is None:
            results['dinov2_features'] = None
            results['dinov2_available'] = False
            return results
        
       
        cam_flips = results.get('img_flip', {}) if self.use_flip_features else {}
        npz_result = self._find_matching_npz(scene_name, timestamp, feature_type='encoder')
        
        if npz_result is None or npz_result[0] is None:
            # ✅ DEBUG: Show why match failed
            print(f"❌ No matching .npz found for timestamp {formatted_ts}")
            results['dinov2_features'] = None
            results['dinov2_available'] = False
            return results
        
        npz_path, role = npz_result
        
        # ✅ DEBUG BLOCK 2: Show what was loaded
        print(f"\n{'✅ MATCH FOUND':-^80}")
        print(f"Loaded file: {Path(npz_path).name}")
        print(f"Role: {role.upper()} ({'source=curr' if role == 'source' else 'target=prev'})")
        print(f"{'':-^80}\n")
        
        # Load features as simple dict: {cam_name -> tensor}
        dinov2_features = {}
        any_loaded = False
        
        for cam_name in cam_names:
            cam_flip = cam_flips.get(cam_name, False) if self.use_flip_features else False
            feat = self._load_encoder_features(npz_path, role, cam_name, flip=cam_flip)
            if feat is not None:
                dinov2_features[cam_name] = feat
                any_loaded = True
        
        results['dinov2_features'] = dinov2_features
        results['dinov2_available'] = any_loaded
        
        return results
    
    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(dinov2_root={self.dinov2_root}, '
        repr_str += f'use_encoder_layer={self.use_encoder_layer}, '
        repr_str += f'debug={self.debug})'
        return repr_str


@PIPELINES.register_module()
class LoadDINOv3ViTFeatures(object):
    """Load pre-computed DINOv3 ViT patch features (OFFLINE teacher).

    Unlike ``LoadDINOv2Features`` (which consumes UFM's frame-*pair* encoder
    features with source/target roles and flip pairs), DINOv3 ViT is a
    single-image model: there is exactly one feature map per sample per camera.
    The offline extractor (``tools/extract_dinov3_vit_features.py``) therefore
    writes one ``.npz`` per sample, keyed by camera name:

        {dinov3_root}/{scene_name}/{timestamp_us}.npz
            <cam_name> -> float array (C, Hp, Wp)   e.g. (1024, 16, 44)

    The join key matches what ``NuScenesDatasetOccpancy.get_data_info`` injects:
    ``scene_name`` (the ``scene-XXXX`` part of ``occ_path``) and integer
    microsecond ``timestamp``.

    This step populates the SAME result slots as ``LoadDINOv2Features``
    (``dinov2_features`` / ``dinov2_available``) so the existing distillation
    path in ``BEVDetOCC`` — ``FormatDINOv2Features`` -> ``dinov2_encoder_features``
    -> ``self.distillation_loss`` — is reused unchanged. The configured
    ``distillation_loss`` (cosine or PKD) is applied automatically.

    NOTE: features are extracted from the un-augmented ``use_ufm_resize`` image,
    so the consuming config MUST disable image augmentation (resize/rot/flip)
    exactly as the offline UFM/DINOv2 configs do, otherwise teacher and student
    features are spatially misaligned.

    Args:
        dinov3_root (str): root of the extracted feature tree.
        debug (bool): print per-sample lookup diagnostics.
    """

    def __init__(self, dinov3_root='../dinov3_vit_features', debug=False):
        self.dinov3_root = dinov3_root
        self.debug = debug
        if not os.path.exists(dinov3_root):
            raise FileNotFoundError(
                f"DINOv3 ViT features root not found: {dinov3_root}\n"
                f"Run tools/extract_dinov3_vit_features.py first, and check the "
                f"path relative to your working directory."
            )

    def _ts_us(self, timestamp):
        """Timestamp -> integer microseconds (matches extractor filenames).

        The bevdet dataset passes `timestamp = info['timestamp'] / 1e6` (float
        seconds), so we must round — NOT truncate — when converting back: the
        float round-trip can be a fraction of a microsecond low, and int()
        truncation would then miss every file by 1 us.
        """
        if isinstance(timestamp, (int, np.integer)):
            return int(timestamp)
        if isinstance(timestamp, float):
            return int(round(timestamp * 1e6))
        return int(timestamp)

    def __call__(self, results):
        scene_name = results.get('scene_name', None)
        timestamp = results.get('timestamp', None)
        cam_names = results.get('cam_names', [])

        if scene_name is None or timestamp is None:
            results['dinov2_features'] = None
            results['dinov2_available'] = False
            return results

        ts_us = self._ts_us(timestamp)
        scene_dir = os.path.join(self.dinov3_root, scene_name)
        npz_path = os.path.join(scene_dir, f"{ts_us}.npz")
        if not os.path.exists(npz_path):
            # Residual float-precision safety net: try +-1 microsecond.
            for delta in (-1, 1):
                alt = os.path.join(scene_dir, f"{ts_us + delta}.npz")
                if os.path.exists(alt):
                    npz_path = alt
                    break

        if not os.path.exists(npz_path):
            if self.debug:
                print(f"[DINOv3ViT] missing: {npz_path}")
            results['dinov2_features'] = None
            results['dinov2_available'] = False
            return results

        try:
            data = np.load(npz_path, allow_pickle=True)
        except Exception as e:
            if self.debug:
                print(f"[DINOv3ViT] load error {npz_path}: {e}")
            results['dinov2_features'] = None
            results['dinov2_available'] = False
            return results

        feats = {}
        for cam_name in cam_names:
            if cam_name in data:
                feat = data[cam_name]
                # Drop any leading singleton batch dim -> (C, Hp, Wp)
                while feat.ndim > 3 and feat.shape[0] == 1:
                    feat = feat.squeeze(0)
                feats[cam_name] = feat.astype(np.float32)

        results['dinov2_features'] = feats if feats else None
        results['dinov2_available'] = bool(feats)
        if self.debug:
            print(f"[DINOv3ViT] {os.path.basename(npz_path)}: "
                  f"loaded {len(feats)}/{len(cam_names)} cams")
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'dinov3_root={self.dinov3_root}, debug={self.debug})')


# ADD TO: projects/mmdet3d_plugin/datasets/pipelines/loading.py

# projects/mmdet3d_plugin/datasets/pipelines/loading.py

@PIPELINES.register_module()
class LoadUFMDepth(object):
    def __init__(
        self,
        ufm_depth_root='ufm_depth',
        target_input_size=(256, 704),  
        downsample_factor=16,
        depth_min=1.0,
        depth_max=45.0,
        debug=False,
    ):
        self.ufm_depth_root = ufm_depth_root
        self.target_input_size = target_input_size  
        self.downsample_factor = downsample_factor
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.debug = debug
    
    def _preprocess_depth(self, depth, valid, depth_min=1.0, depth_max=45.0):
        """Resize depth from (450, 800) → (256, 704) → (16, 44)"""
        import cv2
        
        # ✅ CLIP depth to valid range AND invalidate out-of-range pixels
        valid = valid & (depth >= depth_min) & (depth <= depth_max)
        depth = np.clip(depth, depth_min, depth_max)
        
        # Step 1: Resize to FlashOcc input size
        depth_resized = cv2.resize(
            depth, 
            (self.target_input_size[1], self.target_input_size[0]),  # (W, H)
            interpolation=cv2.INTER_NEAREST
        )
        
        valid_resized = cv2.resize(
            valid.astype(np.uint8), 
            (self.target_input_size[1], self.target_input_size[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        
        # Step 2: Downsample to feature resolution
        target_h = self.target_input_size[0] // self.downsample_factor  # 16
        target_w = self.target_input_size[1] // self.downsample_factor  # 44
        
        depth_down = cv2.resize(
            depth_resized,
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST
        )
        
        valid_down = cv2.resize(
            valid_resized.astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        
        return depth_down, valid_down
    def _format_timestamp(self, timestamp):
        """Convert timestamp to UFM format."""
        if isinstance(timestamp, (int, np.integer)):
            timestamp_us = int(timestamp)
        elif isinstance(timestamp, float):
            timestamp_us = int(timestamp * 1e6)
        else:
            raise TypeError(f"Unexpected timestamp type: {type(timestamp)}")
        
        return f"{timestamp_us}.000000"
    
    def __call__(self, results):
        """Load UFM depth for all cameras."""
        scene_name = results.get('scene_name', None)
        timestamp = results.get('timestamp', None)
        cam_names = results.get('cam_names', [])
        
        if scene_name is None or timestamp is None:
            results['ufm_depth_gt'] = None
            results['ufm_depth_valid'] = None
            results['ufm_depth_available'] = False
            return results
        
        timestamp_str = self._format_timestamp(timestamp)
        
        depth_list = []
        valid_list = []
        any_loaded = False
        
        for cam_name in cam_names:
            depth_file = Path(self.ufm_depth_root) / scene_name / f"{timestamp_str}_{cam_name}_depth.npz"
            
            if not depth_file.exists():
                if self.debug:
                    print(f"⚠️  UFM depth not found: {depth_file}")
                # ✅ FIX: Use correct fallback shape WITHOUT batch dim
                depth_list.append(np.zeros((16, 44), dtype=np.float32))
                valid_list.append(np.zeros((16, 44), dtype=bool))
                continue
            
            # Load depth
            data = np.load(depth_file)
            depth = data['depth']  # (450, 800)
            valid = data['valid']  # (450, 800)
            # Downsample to feature resolution
            depth_down, valid_down = self._preprocess_depth(
                depth, valid,
                depth_min=self.depth_min,
                depth_max=self.depth_max,
            )
            # Apply horizontal flip if the image was flipped for this camera
            cam_flips = results.get('cam_flips', {})
            if cam_flips.get(cam_name, False):
                depth_down = depth_down[:, ::-1].copy()
                valid_down = valid_down[:, ::-1].copy()
            depth_list.append(depth_down.astype(np.float32))
            valid_list.append(valid_down)
            any_loaded = True
        
        # ✅ FIX: Stack WITHOUT adding batch dimension
        # Result: (N_cams, fH, fW) instead of (1, N_cams, fH, fW)
        depth_gt = np.stack(depth_list, axis=0)  # (6, 16, 44)
        valid_gt = np.stack(valid_list, axis=0)  # (6, 16, 44)
        
        results['ufm_depth_gt'] = depth_gt
        results['ufm_depth_valid'] = valid_gt
        results['ufm_depth_available'] = any_loaded
        
        return results