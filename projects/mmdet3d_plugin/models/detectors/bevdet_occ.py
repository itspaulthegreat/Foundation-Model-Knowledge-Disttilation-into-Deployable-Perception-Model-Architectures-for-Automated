# Copyright (c) Phigent Robotics. All rights reserved.
from ...ops import TRTBEVPoolv2
from .bevdet import BEVDet
from .bevdepth import BEVDepth
from .bevdepth4d import BEVDepth4D
from .bevstereo4d import BEVStereo4D
from mmdet3d.models import DETECTORS
from mmdet3d.models.builder import build_head
import torch.nn.functional as F
from mmdet3d.core import bbox3d2result
import numpy as np
from multiprocessing.dummy import Pool as ThreadPool
from ...ops import nearest_assign
import torch.nn as nn
from mmdet.models.builder import build_loss
# pool = ThreadPool(processes=4)  # �����̳߳�

# for pano
grid_config_occ = {
    'x': [-40, 40, 0.4],
    'y': [-40, 40, 0.4],
    'z': [-1, 5.4, 6.4],
    'depth': [1.0, 45.0, 1.0],
}        
# det
det_class_name = ['car', 'truck', 'trailer', 'bus', 'construction_vehicle',
    'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
    'barrier']

# occ
occ_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

det_ind = [2, 3, 4, 5, 6, 7, 9, 10]
occ_ind = [5, 3, 0, 4, 6, 7, 2, 1]
detind2occind = {
    0:4,
    1:10,
    2:9,
    3:3,
    4:5,
    5:2,
    6:6,
    7:7,
    8:8,
    9:1,
}
occind2detind = {
    4:0,
    10:1,
    9:2,
    3:3,
    5:4,
    2:5,
    6:6,
    7:7,
    8:8,
    1:9,
}
occind2detind_cuda = [-1, -1, 5, 3, 0, 4, 6, 7, -1, 2, 1]

inst_occ = np.ones([200, 200, 16])*0

import torch
X1, Y1, Z1 = 200, 200, 16
coords_x = torch.arange(X1).float()
coords_y = torch.arange(Y1).float()
coords_z = torch.arange(Z1).float()
coords = torch.stack(torch.meshgrid([coords_x, coords_y, coords_z])).permute(1, 2, 3, 0)  # W, H, D, 3
# coords = coords.cpu().numpy()
st = [grid_config_occ['x'][0], grid_config_occ['y'][0], grid_config_occ['z'][0]]
sx = [grid_config_occ['x'][2], grid_config_occ['y'][2], 0.4]

@DETECTORS.register_module()
class BEVDetOCC(BEVDet):
    def __init__(
        self,
        occ_head=None,
        upsample=False,
        distillation_loss=None,
        distill_layer='layer2',
        training_stage='full',
        interpolate_student_to_teacher=False,
        normalize_in_alignment=True,
        # ✅ REMOVED: img_depth_head, bev_depth_head, use_depth_recon
        # ✅ NEW: UFM depth distillation
        ufm_depth_loss=None,        # ← dense UFM pseudo-depth supervision
        # ✅ NEW: LiDAR depth supervision (sparse but accurate, backward-compatible)
        lidar_depth_loss=None,      # ← sparse LiDAR projected depth supervision
        # ✅ NEW: on-the-fly ConvNeXt teacher (replaces pre-saved DINOv2 features)
        # Set to None to disable (default); DINOv2 pipeline path still works.
        # Example:
        #   convnext_teacher=dict(
        #       model_name='facebook/dinov3-convnext-small-pretrain-lvd1689m',
        #       extract_stage=2,   # 16×44 @ 384ch for 256×704 input
        #       local_model_path=None,  # or '/path/to/snapshot'
        #   )
        convnext_teacher=None,
        convnext_channel_align='student_to_teacher',
        convnext_vis_stage_for_tb=0,
        convnext_debug_print_steps=8,
        # channel dims for the 1x1 projection — must be set at construction time
        # so the projection is in the optimizer from step 1 (not lazy).
        # Default: ResNet-50 out_indices=(2,3) x[0]=1024ch, ConvNeXt-S stage2=384ch.
        # Adjust for other backbones or teacher stages (e.g. Base stage2=512ch).
        convnext_student_channels=1024,
        convnext_teacher_channels=384,
        # ✅ NEW: on-the-fly DINOv3 ViT teacher (transformer variant of the
        # ConvNeXt teacher above). Set to None to disable (default) — fully
        # additive, existing configs are unaffected. Example:
        #   vit_teacher=dict(
        #       model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        #       local_model_path=None,   # or '/path/to/snapshot'
        #       patch_size=16,           # 256x704 -> 16x44 patch grid
        #   )
        # ViT-L/16 hidden=1024 matches ResNet-50 layer3 (1024ch @ 16x44) exactly,
        # so the default student/teacher channels need no projection.
        vit_teacher=None,
        vit_channel_align='student_to_teacher',
        vit_student_channels=1024,
        vit_teacher_channels=1024,
        vit_debug_print_steps=8,
        **kwargs
    ):
        super(BEVDetOCC, self).__init__(**kwargs)
        self.occ_head = build_head(occ_head)
        self.pts_bbox_head = None
        self.upsample = upsample
        
        # Distillation settings (unchanged)
        self.distillation_loss = build_loss(distillation_loss) if distillation_loss else None
        self.distill_layer = distill_layer
        self.training_stage = training_stage
        self.interpolate_student_to_teacher = interpolate_student_to_teacher
        self.channel_proj = None          # DINOv2 channel projection (lazy)
        self.normalize_in_alignment = normalize_in_alignment
        self.convnext_channel_align = convnext_channel_align

        # Pre-register ConvNeXt channel projection so it is in the optimizer
        # from step 1.  Lazy init (None → created in first forward) causes the
        # projection to be absent from the optimizer's param-group, which means
        # no Adam state (no momentum / variance) → huge unscaled gradients →
        # grad_norm clips to 5 every step.
        if convnext_teacher is not None:
            if convnext_channel_align == 'student_to_teacher':
                self.channel_proj_convnext = nn.Conv2d(
                    convnext_student_channels, convnext_teacher_channels, 1, bias=False)
                nn.init.xavier_uniform_(self.channel_proj_convnext.weight)
                self.channel_proj_convnext_teacher = None
                print(f'[ConvNeXt distill] Registered channel proj: '
                      f'{convnext_student_channels} -> {convnext_teacher_channels}')
            else:
                self.channel_proj_convnext = None
                self.channel_proj_convnext_teacher = nn.Conv2d(
                    convnext_teacher_channels, convnext_student_channels, 1, bias=False)
                nn.init.xavier_uniform_(self.channel_proj_convnext_teacher.weight)
                print(f'[ConvNeXt distill] Registered teacher-side channel proj: '
                      f'{convnext_teacher_channels} -> {convnext_student_channels}')
        else:
            self.channel_proj_convnext = None
            self.channel_proj_convnext_teacher = None
        self.convnext_vis_stage_for_tb = convnext_vis_stage_for_tb
        self.convnext_debug_print_steps = int(convnext_debug_print_steps)
        self._convnext_debug_seen = 0

        # ── DINOv3 ViT on-the-fly teacher: channel projection (optional) ──────
        # Same rationale as the ConvNeXt projection: register at construction so
        # it lands in the optimizer from step 1. Only created when student and
        # teacher channels differ — for ViT-L/16 (1024) vs ResNet layer3 (1024)
        # they match, so no projection (and thus no unused DDP params).
        self.vit_channel_align = vit_channel_align
        self.channel_proj_vit = None
        self.channel_proj_vit_teacher = None
        if vit_teacher is not None and vit_student_channels != vit_teacher_channels:
            if vit_channel_align == 'student_to_teacher':
                self.channel_proj_vit = nn.Conv2d(
                    vit_student_channels, vit_teacher_channels, 1, bias=False)
                nn.init.xavier_uniform_(self.channel_proj_vit.weight)
                print(f'[DINOv3 ViT distill] Registered channel proj: '
                      f'{vit_student_channels} -> {vit_teacher_channels}')
            else:
                self.channel_proj_vit_teacher = nn.Conv2d(
                    vit_teacher_channels, vit_student_channels, 1, bias=False)
                nn.init.xavier_uniform_(self.channel_proj_vit_teacher.weight)
                print(f'[DINOv3 ViT distill] Registered teacher-side channel proj: '
                      f'{vit_teacher_channels} -> {vit_student_channels}')
        self.vit_debug_print_steps = int(vit_debug_print_steps)
        self._vit_debug_seen = 0

        # ✅ NEW: UFM depth distillation loss
        if ufm_depth_loss is not None:
            self.ufm_depth_loss = build_loss(ufm_depth_loss)
            print("✅ UFM Depth Distillation Loss initialized")
        else:
            self.ufm_depth_loss = None

        # ✅ LiDAR depth supervision (uses gt_depth from PointToMultiViewDepth)
        if lidar_depth_loss is not None:
            self.lidar_depth_loss = build_loss(lidar_depth_loss)
            print("✅ LiDAR Depth Supervision Loss initialized")
        else:
            self.lidar_depth_loss = None

        # ✅ Remove old depth head stuff
        self.img_depth_head = None
        self.bev_depth_head = None
        self.use_depth_recon = False
        
        self._apply_stage_freezing()
        
        if self.distillation_loss is not None:
            mode = "Student→Teacher" if interpolate_student_to_teacher else "Teacher→Student"
            print(f"\n🔄 Distillation Setup:")
            print(f"   Interpolation: {mode}")
            print(f"   Normalize in align: {self.normalize_in_alignment}")
            print(f"   ConvNeXt channel align: {self.convnext_channel_align}")
        
        if self.use_depth_recon:
            print(f"\n📏 Depth Reconstruction:")
            print(f"   Image Depth Head: {'✅' if self.img_depth_head else '❌'}")
            print(f"   BEV Depth Head: {'✅' if self.bev_depth_head else '❌'}")

        # ✅ NEW: ConvNeXt on-the-fly teacher — built AFTER _apply_stage_freezing
        # so that its frozen params are never touched by stage-freezing logic.
        if convnext_teacher is not None:
            from ..utils.convnext_teacher import ConvNextTeacher
            self.convnext_teacher = ConvNextTeacher(**convnext_teacher)
            print(
                f'\n ConvNeXt Teacher: {convnext_teacher.get("model_name", "?")}'  
                f'  stage={convnext_teacher.get("extract_stage", 2)}'  
                f'  [on-the-fly, frozen]'
            )
        else:
            self.convnext_teacher = None

        # ✅ NEW: DINOv3 ViT on-the-fly teacher — built AFTER _apply_stage_freezing
        # so its frozen params are never touched by stage-freezing logic.
        if vit_teacher is not None:
            from ..utils.dinov3_vit_teacher import DinoV3ViTTeacher
            self.vit_teacher = DinoV3ViTTeacher(**vit_teacher)
            print(
                f'\n DINOv3 ViT Teacher: {vit_teacher.get("model_name", "?")}'
                f'  [on-the-fly, frozen]'
            )
        else:
            self.vit_teacher = None


    def _apply_stage_freezing(self):
        """Freeze model components based on training stage."""
        if self.training_stage == 'backbone_only':
            # ✅ Stage 1: ONLY train backbone (for distillation alignment)
            print("\n" + "="*80)
            print("🔒 [STAGE 1: BACKBONE PRE-TRAINING]")
            print("="*80)
            print("✅ Trainable: img_backbone, img_neck, channel_proj")
            print("🔒 Frozen: img_view_transformer, img_bev_encoder_backbone, img_bev_encoder_neck, occ_head")
            print("="*80 + "\n")
            
            # ✅ FREEZE img_view_transformer
            for param in self.img_view_transformer.parameters():
                param.requires_grad = False
            
            # Freeze BEV encoder
            for param in self.img_bev_encoder_backbone.parameters():
                param.requires_grad = False
            for param in self.img_bev_encoder_neck.parameters():
                param.requires_grad = False
            
            # Freeze Occ head
            for param in self.occ_head.parameters():
                param.requires_grad = False
            
            # ✅ Unfreeze backbone (this is what we want to train)
            for param in self.img_backbone.parameters():
                param.requires_grad = True
            for param in self.img_neck.parameters():
                param.requires_grad = True
        
        elif self.training_stage == 'finetune':
            # ✅ Stage 2: Freeze backbone, train BEV encoder + Occ head
            print("\n" + "="*80)
            print("🔒 [STAGE 2: DOWNSTREAM FINE-TUNING]")
            print("="*80)
            print("🔒 Frozen: img_backbone, img_neck")
            print("✅ Trainable: img_bev_encoder_backbone, img_bev_encoder_neck, occ_head")
            print("="*80 + "\n")
            
            # Freeze backbone (already pre-trained with distillation)
            for param in self.img_backbone.parameters():
                param.requires_grad = False
            for param in self.img_neck.parameters():
                param.requires_grad = False
            
            # Unfreeze BEV encoder + Occ head
            for param in self.img_bev_encoder_backbone.parameters():
                param.requires_grad = True
            for param in self.img_bev_encoder_neck.parameters():
                param.requires_grad = True
            for param in self.occ_head.parameters():
                param.requires_grad = True
        
        elif self.training_stage == 'full':
            # ✅ Default: Train everything end-to-end
            print("\n" + "="*80)
            print("🔓 [FULL END-TO-END TRAINING]")
            print("="*80)
            print("✅ Trainable: ALL components")
            print("="*80 + "\n")
            
            for param in self.parameters():
                param.requires_grad = True
        
        else:
            raise ValueError(f"Invalid training_stage: {self.training_stage}. Must be 'backbone_only', 'finetune', or 'full'")
    
    
    def align_features_for_distillation(self, student_feat, teacher_feat_dict, cam_names):
        """
        Align student (ResNet) and teacher (DINOv2) features.
        
        Args:
            student_feat: (B*N, C_s, H_s, W_s) - ResNet features
            teacher_feat_dict: {cam_name: (C_t, H_t, W_t)} - DINOv2 features
            cam_names: List of camera names
        
        Returns:
            student_aligned: (B*N, C_aligned, H_target, W_target)
            teacher_aligned: (B*N, C_aligned, H_target, W_target)
        """
        # Helper to check if we should log
        def should_log():
            if not self.training:
                return False
            try:
                return torch.distributed.is_initialized() and torch.distributed.get_rank() == 0
            except:
                return True  # Non-distributed training
        
        if student_feat is None or teacher_feat_dict is None:
            return None, None
        
        B_N, C_s, H_s, W_s = student_feat.shape
        N = len(cam_names)
        
        if N == 0 or B_N % N != 0:
            return None, None
        
        B = B_N // N
        device = student_feat.device
        
        # ═══════════════════════════════════════════════════════════
        # Step 1: Stack teacher features
        # ═══════════════════════════════════════════════════════════
        teacher_feats = []
        for cam_name in cam_names:
            if cam_name not in teacher_feat_dict:
                return None, None
            
            cam_feat = teacher_feat_dict[cam_name]  # (C_t, H_t, W_t)
            
            # Remove batch dim if present
            if cam_feat.dim() == 4:
                cam_feat = cam_feat.squeeze(0)
            
            cam_feat = cam_feat.to(device)
            teacher_feats.append(cam_feat)
        
        # Stack: (N, C_t, H_t, W_t)
        teacher_stacked = torch.stack(teacher_feats, dim=0)
        
        # Replicate for batch
        if B > 1:
            teacher_stacked = teacher_stacked.unsqueeze(0).repeat(B, 1, 1, 1, 1)
            teacher_stacked = teacher_stacked.reshape(B * N, *teacher_stacked.shape[2:])
        
        _, C_t, H_t, W_t = teacher_stacked.shape
        
        # ═══════════════════════════════════════════════════════════
        # Step 2: Choose interpolation mode
        # ═══════════════════════════════════════════════════════════
        if self.interpolate_student_to_teacher:
            # ❌ RARE: Interpolate student to teacher's resolution
            target_h, target_w = H_t, W_t
            
            student_resized = F.interpolate(
                student_feat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            teacher_resized = teacher_stacked  # No resizing needed
            
            if should_log():
                print(f"🔄 Interpolating Student ({H_s}×{W_s}) → Teacher ({H_t}×{W_t})")
        
        else:
            # ✅ DEFAULT/RECOMMENDED: Interpolate teacher to student's resolution
            target_h, target_w = H_s, W_s
            
            teacher_resized = F.interpolate(
                teacher_stacked,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            student_resized = student_feat  # No resizing needed
            
            if should_log():
                print(f"🔄 Interpolating Teacher ({H_t}×{W_t}) → Student ({H_s}×{W_s})")
        
        # ═══════════════════════════════════════════════════════════
        # Step 3: Normalize AFTER resizing
        # ═══════════════════════════════════════════════════════════
        if self.normalize_in_alignment:
            teacher_normalized = F.normalize(teacher_resized, p=2, dim=1)
            student_normalized = F.normalize(student_resized, p=2, dim=1)
        else:
            teacher_normalized = teacher_resized
            student_normalized = student_resized
        # teacher_normalized = teacher_resized
        # student_normalized = student_resized
        # ═══════════════════════════════════════════════════════════
        # Step 4: Channel alignment (if needed)
        # ═══════════════════════════════════════════════════════════
        if C_s != C_t:
            if self.channel_proj is None:
                self.channel_proj = nn.Conv2d(C_s, C_t, 1, bias=False).to(device)
                nn.init.xavier_uniform_(self.channel_proj.weight)
                
                if should_log():
                    print(f"🔧 Created channel projection: {C_s} → {C_t}")
            
            student_aligned = self.channel_proj(student_normalized)
        else:
            student_aligned = student_normalized

        # ─────────────────────────────────────────────────────────────
        # Optional: snapshot post-alignment features for TB visualization.
        # NO-OP unless a hook sets `self._capture_vis = True`.
        # Does not touch grads, losses, or parameters.
        # ─────────────────────────────────────────────────────────────
        if getattr(self, '_capture_vis', False):
            try:
                N = len(cam_names)
                s_snap = student_aligned[:N].detach().float().cpu()
                t_snap = teacher_normalized[:N].detach().float().cpu()
                # Store DINOv2 features on CPU for frozen-scene re-run
                dinov2_cpu = None
                if teacher_feat_dict is not None:
                    dinov2_cpu = {
                        k: v.squeeze(0).detach().float().cpu() if v.dim() == 4 else v.detach().float().cpu()
                        for k, v in teacher_feat_dict.items()
                        if isinstance(v, torch.Tensor)
                    }
                self._vis_cache = dict(
                    student=s_snap,
                    teacher=t_snap,
                    cams=list(cam_names),
                    interpolate_student_to_teacher=bool(self.interpolate_student_to_teacher),
                    normalize_in_alignment=bool(self.normalize_in_alignment),
                    dinov2_feats_cpu=dinov2_cpu,
                    cam_names_list=list(cam_names),
                )
            except Exception as _e:
                pass
            self._capture_vis = False

        # Both are now at (B*N, C_t, target_h, target_w)
        return student_aligned, teacher_normalized

    def _align_stacked_for_distillation(self, student_feat, teacher_feat_stacked):
        """
        Align student and teacher features when teacher is already a stacked tensor.

        Used for ConvNeXt on-the-fly distillation where the teacher forward pass
        directly produces (B*N, C_t, H_t, W_t) — no per-camera dict needed.

        Args:
            student_feat:        (B*N, C_s, H_s, W_s) ResNet intermediate features.
            teacher_feat_stacked:(B*N, C_t, H_t, W_t) ConvNeXt stage features.

        Returns:
            student_aligned: (B*N, C_t, target_H, target_W) – after channel proj
            teacher_aligned: (B*N, C_t, target_H, target_W) – L2 normalised if enabled
        """
        if student_feat is None or teacher_feat_stacked is None:
            return None, None

        B_N, C_s, H_s, W_s = student_feat.shape
        _, C_t, H_t, W_t = teacher_feat_stacked.shape
        device = student_feat.device
        teacher_feat_stacked = teacher_feat_stacked.to(device)

        # ── Spatial alignment ──────────────────────────────────────────────
        if self.interpolate_student_to_teacher:
            student_resized = F.interpolate(
                student_feat, size=(H_t, W_t), mode='bilinear', align_corners=False)
            teacher_resized = teacher_feat_stacked
        else:
            teacher_resized = F.interpolate(
                teacher_feat_stacked, size=(H_s, W_s), mode='bilinear', align_corners=False)
            student_resized = student_feat

        # ── L2 normalisation ───────────────────────────────────────────────
        if self.normalize_in_alignment:
            teacher_normalized = F.normalize(teacher_resized, p=2, dim=1)
            student_normalized = F.normalize(student_resized, p=2, dim=1)
        else:
            teacher_normalized = teacher_resized
            student_normalized = student_resized

        # ── Channel projection (student C_s → teacher C_t) ─────────────────
        # Uses a SEPARATE projection from self.channel_proj (DINOv2) so that
        # both distillation paths can coexist with different channel dims.
        teacher_aligned = teacher_normalized
        student_aligned = student_normalized

        if C_s != C_t:
            if self.convnext_channel_align == 'teacher_to_student':
                if self.channel_proj_convnext_teacher is None:
                    # fallback: shouldn't happen if __init__ registered correctly
                    self.channel_proj_convnext_teacher = nn.Conv2d(C_t, C_s, 1, bias=False).to(device)
                    nn.init.xavier_uniform_(self.channel_proj_convnext_teacher.weight)
                    print(f'[ConvNeXt distill] WARNING: lazy-created teacher proj {C_t}->{C_s}; '
                          f'check convnext_teacher_channels/convnext_student_channels in config')
                teacher_aligned = self.channel_proj_convnext_teacher(teacher_normalized)
                # Re-normalize after projection: linear transform breaks unit-norm,
                # so without this the dot product in the loss is unbounded (→ negative loss).
                if self.normalize_in_alignment:
                    teacher_aligned = F.normalize(teacher_aligned, p=2, dim=1)
                student_aligned = student_normalized
            else:
                if self.channel_proj_convnext is None:
                    # fallback: shouldn't happen if __init__ registered correctly
                    self.channel_proj_convnext = nn.Conv2d(C_s, C_t, 1, bias=False).to(device)
                    nn.init.xavier_uniform_(self.channel_proj_convnext.weight)
                    print(f'[ConvNeXt distill] WARNING: lazy-created student proj {C_s}->{C_t}; '
                          f'check convnext_student_channels/convnext_teacher_channels in config')
                student_aligned = self.channel_proj_convnext(student_normalized)
                # Re-normalize after projection: linear transform breaks unit-norm,
                # so without this the dot product in the loss is unbounded (→ negative loss).
                if self.normalize_in_alignment:
                    student_aligned = F.normalize(student_aligned, p=2, dim=1)
                teacher_aligned = teacher_normalized

        return student_aligned, teacher_aligned

    def _align_stacked_for_vit(self, student_feat, teacher_feat_stacked):
        """Align student (ResNet) and DINOv3 ViT teacher feature maps.

        Mirror of `_align_stacked_for_distillation` but using the separate ViT
        channel projections so the ConvNeXt path is left completely untouched.
        Inputs/outputs are (B*N, C, H, W). When channels already match (ViT-L/16
        vs ResNet layer3, both 1024) no projection is applied.
        """
        if student_feat is None or teacher_feat_stacked is None:
            return None, None

        B_N, C_s, H_s, W_s = student_feat.shape
        _, C_t, H_t, W_t = teacher_feat_stacked.shape
        device = student_feat.device
        teacher_feat_stacked = teacher_feat_stacked.to(device)

        # ── Spatial alignment ──────────────────────────────────────────────
        if self.interpolate_student_to_teacher:
            student_resized = F.interpolate(
                student_feat, size=(H_t, W_t), mode='bilinear', align_corners=False)
            teacher_resized = teacher_feat_stacked
        else:
            teacher_resized = F.interpolate(
                teacher_feat_stacked, size=(H_s, W_s), mode='bilinear', align_corners=False)
            student_resized = student_feat

        # ── L2 normalisation ───────────────────────────────────────────────
        if self.normalize_in_alignment:
            teacher_normalized = F.normalize(teacher_resized, p=2, dim=1)
            student_normalized = F.normalize(student_resized, p=2, dim=1)
        else:
            teacher_normalized = teacher_resized
            student_normalized = student_resized

        teacher_aligned = teacher_normalized
        student_aligned = student_normalized

        # ── Channel projection (only if dims differ) ───────────────────────
        if C_s != C_t:
            if self.vit_channel_align == 'teacher_to_student':
                if self.channel_proj_vit_teacher is None:
                    self.channel_proj_vit_teacher = nn.Conv2d(C_t, C_s, 1, bias=False).to(device)
                    nn.init.xavier_uniform_(self.channel_proj_vit_teacher.weight)
                    print(f'[DINOv3 ViT distill] WARNING: lazy-created teacher proj {C_t}->{C_s}; '
                          f'check vit_teacher_channels/vit_student_channels in config')
                teacher_aligned = self.channel_proj_vit_teacher(teacher_normalized)
                if self.normalize_in_alignment:
                    teacher_aligned = F.normalize(teacher_aligned, p=2, dim=1)
                student_aligned = student_normalized
            else:
                if self.channel_proj_vit is None:
                    self.channel_proj_vit = nn.Conv2d(C_s, C_t, 1, bias=False).to(device)
                    nn.init.xavier_uniform_(self.channel_proj_vit.weight)
                    print(f'[DINOv3 ViT distill] WARNING: lazy-created student proj {C_s}->{C_t}; '
                          f'check vit_student_channels/vit_teacher_channels in config')
                student_aligned = self.channel_proj_vit(student_normalized)
                if self.normalize_in_alignment:
                    student_aligned = F.normalize(student_aligned, p=2, dim=1)
                teacher_aligned = teacher_normalized

        return student_aligned, teacher_aligned

    def forward_train(
        self,
        points=None,
        img_metas=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_labels=None,
        gt_bboxes=None,
        img_inputs=None,
        proposals=None,
        gt_bboxes_ignore=None,
        **kwargs
    ):
        losses = dict()
        
        # ════════════════════════════════════════════════════════
        # STEP 1: Load DINOv2 features (for distillation)
        # ════════════════════════════════════════════════════════
        
        dinov2_feats = kwargs.get('dinov2_encoder_features')
        # this is a dict: {'CAM_FRONT': tensor(1024,30,40), 'CAM_BACK': ..., ...}
        # loaded by LoadDINOv2Features pipeline step
        
        if isinstance(dinov2_feats, list) and len(dinov2_feats) > 0:
            dinov2_feats = dinov2_feats[0].data if hasattr(dinov2_feats[0], 'data') else dinov2_feats[0]
        # unwrap DataContainer if needed
        
        dinov2_available = img_metas[0].get('dinov2_available', False) if img_metas else False
        # True if DINOv2 features were successfully loaded for this sample
        
        if isinstance(dinov2_feats, dict) and dinov2_available:
            device = img_inputs[0].device
            # move each camera's DINOv2 features to GPU
            dinov2_feats = {
                cam_name: feat.to(device) if isinstance(feat, torch.Tensor) else feat
                for cam_name, feat in dinov2_feats.items()
            }
            # dinov2_feats: {'CAM_FRONT': (1024,30,40) on GPU, 'CAM_BACK': ...}
        else:
            dinov2_feats = None
        
        need_distillation = (
            self.distillation_loss is not None and  # distillation loss configured
            dinov2_feats is not None and            # DINOv2 features available
            dinov2_available                         # flag says they loaded OK
        )
        # True/False: should we compute DINOv2 distillation loss this step?

        # ════════════════════════════════════════════════════════
        # STEP 1b: ConvNeXt on-the-fly distillation flag
        # ════════════════════════════════════════════════════════
        # Enabled when convnext_teacher is configured in the model.
        # Does NOT require any DINOv2 pipeline steps.
        # Loss key: 'loss_convnext_distill' (separate from DINOv2 'loss_distill').
        need_convnext_distill = (
            self.convnext_teacher is not None and
            self.distillation_loss is not None and
            self.training_stage in ['backbone_only', 'full']
        )

        # ════════════════════════════════════════════════════════
        # STEP 1c: DINOv3 ViT on-the-fly distillation flag
        # ════════════════════════════════════════════════════════
        # Enabled when vit_teacher is configured. Independent of DINOv2/ConvNeXt.
        # Loss key: 'loss_vit_distill'.
        need_vit_distill = (
            self.vit_teacher is not None and
            self.distillation_loss is not None and
            self.training_stage in ['backbone_only', 'full']
        )

        # ════════════════════════════════════════════════════════
        # STEP 2: Check if UFM depth is available
        # ════════════════════════════════════════════════════════
        
        ufm_depth_available = img_metas[0].get('ufm_depth_available', False) if img_metas else False
        # True if UFM depth files were found for this sample
        
        need_ufm_depth = (
            self.ufm_depth_loss is not None and  # UFM depth loss configured
            ufm_depth_available                   # UFM depth files exist
        )
        # True/False: should we compute UFM depth loss this step?
        
        # ════════════════════════════════════════════════════════
        # STEP 3: Extract all features
        # ════════════════════════════════════════════════════════
        
        # need intermediate feats if DINOv2, ConvNeXt OR DINOv3 ViT distillation is active
        need_intermediate = need_distillation or need_convnext_distill or need_vit_distill

        extract_results = self.extract_feat(
            points,
            img_inputs=img_inputs,
            img_metas=img_metas,
            return_intermediate=need_intermediate,  # get ResNet stage3 for distillation
            return_depth_features=False,            # old approach, not used anymore
            **kwargs
        )
        # ✅ NOW returns 6 values (added depth_logits)
        img_feats, pts_feats, depth, intermediate_feats, depth_feats, depth_logits = extract_results
        # img_feats: [(B, 256, 200, 200)] ← BEV features for occupancy
        # pts_feats: None (no LiDAR)
        # depth: (B*6, 88, 16, 44) ← softmax depth probabilities
        # intermediate_feats: (B*6, 1024, 16, 44) or None ← for DINOv2 distillation
        # depth_feats: None (old approach, not used)
        # depth_logits: (B*6, 88, 16, 44) ← RAW depth logits ← NEW!

        # ════════════════════════════════════════════════════════
        # STEP 3.5: Capture depth vis cache for DepthBEVVisHook
        # ════════════════════════════════════════════════════════
        if getattr(self, '_capture_depth_vis', False) and depth_logits is not None:
            try:
                with torch.no_grad():
                    prepared_inputs = self.prepare_inputs(img_inputs)
                    # prepared_inputs: [imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda]
                    coor = self.img_view_transformer.get_ego_coor(*prepared_inputs[1:7])
                    # coor: (B, N, D, fH, fW, 3) — ego-space coords of each frustum point

                ufm_depth_gt_raw = kwargs.get('ufm_depth_gt')
                ufm_depth_valid_raw = kwargs.get('ufm_depth_valid')
                lidar_depth_gt_raw = kwargs.get('gt_depth')  # (B, N, H_img, W_img) LiDAR projected

                def _to_cpu(t):
                    if isinstance(t, torch.Tensor):
                        return t.detach().cpu()
                    return t

                self._depth_vis_cache = {
                    'depth_logits': _to_cpu(depth_logits),      # (B*N, D, fH, fW)
                    'coor': _to_cpu(coor),                       # (B, N, D, fH, fW, 3)
                    'img_inputs_raw_cpu': [_to_cpu(t) for t in img_inputs],
                    'cam_names': img_metas[0].get('cam_names', []) if img_metas else [],
                    'ufm_depth_gt': _to_cpu(ufm_depth_gt_raw),  # (B, N, fH, fW) or None
                    'ufm_depth_valid': _to_cpu(ufm_depth_valid_raw),
                    'lidar_depth_gt': _to_cpu(lidar_depth_gt_raw),  # (B, N, H_img, W_img) or None
                }
            except Exception as _e:
                import traceback; traceback.print_exc()
            finally:
                self._capture_depth_vis = False

        # ════════════════════════════════════════════════════════
        # STEP 4: DINOv2 Distillation Loss (unchanged logic)
        # ════════════════════════════════════════════════════════
        
        if need_distillation and intermediate_feats is not None:
            if self.training_stage in ['backbone_only', 'full']:
                cam_names = img_metas[0].get('cam_names', [])
                # cam_names: ['CAM_FRONT_LEFT', 'CAM_FRONT', ..., 'CAM_BACK_RIGHT']
                
                student_aligned, teacher_aligned = self.align_features_for_distillation(
                    intermediate_feats,  # (B*6, 1024, 16, 44) ResNet features
                    dinov2_feats,        # dict of DINOv2 features per camera
                    cam_names
                )
                # student_aligned: (B*6, 1024, 16, 44) normalized ResNet features
                # teacher_aligned: (B*6, 1024, 16, 44) normalized DINOv2 features (resized to match)

                # Attach raw camera images to vis cache if hook requested capture
                if getattr(self, '_vis_cache', None) is not None and 'raw_imgs' not in self._vis_cache:
                    try:
                        # img_inputs[0]: (B, N, 3, H, W) – take first sample
                        raw = img_inputs[0][0].detach().cpu()  # (N, 3, H, W)
                        self._vis_cache['raw_imgs'] = raw
                        # Store full img_inputs list on CPU for frozen-scene re-run
                        self._vis_cache['img_inputs_cpu'] = [
                            t.detach().cpu() if isinstance(t, torch.Tensor) else t
                            for t in img_inputs
                        ]
                    except Exception:
                        pass

                if student_aligned is not None and teacher_aligned is not None:
                    loss_distill = self.distillation_loss(student_aligned, teacher_aligned)
                    # cosine similarity or PKD loss: scalar
                    losses['loss_distill'] = loss_distill
                    print(f"✅ Distillation Loss: {loss_distill.item():.4f}")
                else:
                    losses['loss_distill'] = torch.tensor(0.0, device=img_feats[0].device)

        # ════════════════════════════════════════════════════════
        # STEP 4b: ConvNeXt On-the-fly Distillation Loss
        # ════════════════════════════════════════════════════════
        # Runs the frozen DINOv3 ConvNeXt teacher on the batch images each step.
        # No pre-computed features needed — backward compatible (disabled by default).
        # Loss key: 'loss_convnext_distill'  (independent of 'loss_distill')

        if need_convnext_distill and intermediate_feats is not None:
            try:
                # ── Run teacher forward ────────────────────────────────────
                # img_inputs[0]: (B, N, 3, H, W), already ImageNet-normalised
                imgs = img_inputs[0]
                B_c, N_c = imgs.shape[:2]
                imgs_flat = imgs.view(B_c * N_c, *imgs.shape[2:])  # (B*N, 3, H, W)

                # teacher.forward() uses @torch.no_grad() internally
                teacher_feat = self.convnext_teacher(imgs_flat)
                # teacher_feat: (B*N, C_t, fH_t, fW_t)  e.g. (B*6, 384, 16, 44)

                # Debug summary for first few steps: confirms same-frame alignment,
                # feature sizes, and interpolation direction used by distillation.
                if not hasattr(self, '_convnext_total_steps'):
                    self._convnext_total_steps = 0
                self._convnext_total_steps += 1

                # Log for first debug_print_steps AND every 100 steps thereafter
                # to confirm teacher always sees the same images as student.
                _should_log = (self._convnext_debug_seen < self.convnext_debug_print_steps) or \
                              (self._convnext_total_steps % 100 == 0)
                if _should_log:
                    first_meta = img_metas[0] if img_metas else {}
                    sample_token = first_meta.get('sample_idx', first_meta.get('token', 'NA'))
                    sample_ts = first_meta.get('timestamp', first_meta.get('lidar2ego_timestamp', 'NA'))
                    interp_mode = 'student->teacher' if self.interpolate_student_to_teacher else 'teacher->student'
                    proj_info = ''
                    if self.channel_proj_convnext is not None:
                        proj_info = f' proj={tuple(self.channel_proj_convnext.weight.shape)}'
                    elif self.channel_proj_convnext_teacher is not None:
                        proj_info = f' proj={tuple(self.channel_proj_convnext_teacher.weight.shape)}'
                    print(
                        f"[ConvNeXt distill step={self._convnext_total_steps}] "
                        f"token={sample_token} ts={sample_ts} cams={N_c} "
                        f"imgs={tuple(imgs_flat.shape)} student_feat={tuple(intermediate_feats.shape)} "
                        f"teacher_feat={tuple(teacher_feat.shape)} interp={interp_mode}{proj_info}"
                    )
                    if self._convnext_debug_seen < self.convnext_debug_print_steps:
                        self._convnext_debug_seen += 1

                # ── Align student ↔ teacher ────────────────────────────────
                student_aligned_c, teacher_aligned_c = self._align_stacked_for_distillation(
                    intermediate_feats,  # (B*N, 1024, 16, 44)
                    teacher_feat,        # (B*N,  384, 16, 44) for stage 2
                )

                # Optional: snapshot post-alignment student/teacher features for
                # TensorBoard visualisation hooks (same format as DINOv2 path).
                if getattr(self, '_capture_vis', False):
                    try:
                        cam_names = img_metas[0].get('cam_names', []) if img_metas else []
                        N_vis = len(cam_names) if len(cam_names) > 0 else N_c

                        # For logging only, optionally switch teacher to a higher
                        # spatial stage (for example stage 0: 64x176) so maps are
                        # easier to interpret than 16x44.
                        vis_teacher = teacher_aligned_c
                        vis_student = student_aligned_c
                        if self.convnext_vis_stage_for_tb is not None:
                            stage_tb = int(self.convnext_vis_stage_for_tb)
                            if stage_tb != int(getattr(self.convnext_teacher, 'extract_stage', 2)):
                                vis_teacher = self.convnext_teacher.forward_stage(imgs_flat, stage=stage_tb)
                                if self.normalize_in_alignment:
                                    vis_teacher = F.normalize(vis_teacher, p=2, dim=1)

                                # Match student channels to teacher channels for TB-only views.
                                if vis_student.shape[1] != vis_teacher.shape[1]:
                                    if vis_student.shape[1] > vis_teacher.shape[1]:
                                        vis_student = vis_student[:, :vis_teacher.shape[1], :, :]
                                    else:
                                        rep = (vis_teacher.shape[1] + vis_student.shape[1] - 1) // vis_student.shape[1]
                                        vis_student = vis_student.repeat(1, rep, 1, 1)[:, :vis_teacher.shape[1], :, :]

                                if vis_student.shape[-2:] != vis_teacher.shape[-2:]:
                                    vis_student = F.interpolate(
                                        vis_student,
                                        size=vis_teacher.shape[-2:],
                                        mode='bilinear',
                                        align_corners=False)

                        s_snap = vis_student[:N_vis].detach().float().cpu()
                        t_snap = vis_teacher[:N_vis].detach().float().cpu()
                        self._vis_cache = dict(
                            student=s_snap,
                            teacher=t_snap,
                            cams=list(cam_names) if len(cam_names) > 0 else [f'cam{i}' for i in range(N_vis)],
                            interpolate_student_to_teacher=bool(self.interpolate_student_to_teacher),
                            normalize_in_alignment=bool(self.normalize_in_alignment),
                            convnext_vis_stage_for_tb=self.convnext_vis_stage_for_tb,
                        )
                        # Attach raw camera inputs so hook can render raw-vs-feature rows.
                        raw = img_inputs[0][0].detach().cpu()  # (N, 3, H, W)
                        self._vis_cache['raw_imgs'] = raw
                        self._vis_cache['img_inputs_cpu'] = [
                            t.detach().cpu() if isinstance(t, torch.Tensor) else t
                            for t in img_inputs
                        ]
                    except Exception:
                        pass
                    self._capture_vis = False

                if student_aligned_c is not None and teacher_aligned_c is not None:
                    loss_convnext = self.distillation_loss(student_aligned_c, teacher_aligned_c)
                    losses['loss_convnext_distill'] = loss_convnext
                    if self._convnext_debug_seen <= self.convnext_debug_print_steps:
                        print(
                            f"[ConvNeXt distill dbg] aligned student={tuple(student_aligned_c.shape)} "
                            f"teacher={tuple(teacher_aligned_c.shape)} loss={loss_convnext.item():.4f}"
                        )
                    print(f"🧩 ConvNeXt Distill Loss: {loss_convnext.item():.4f}")
                else:
                    losses['loss_convnext_distill'] = torch.tensor(
                        0.0, device=img_feats[0].device)
            except Exception as _e:
                import traceback
                print(f'[warn] ConvNeXt distillation failed: {_e}')
                traceback.print_exc()
                losses['loss_convnext_distill'] = torch.tensor(
                    0.0, device=img_feats[0].device)

        # ════════════════════════════════════════════════════════
        # STEP 4c: DINOv3 ViT On-the-fly Distillation Loss
        # ════════════════════════════════════════════════════════
        # Runs the frozen DINOv3 ViT teacher on the batch images each step.
        # No pre-computed features needed — backward compatible (disabled by
        # default). Loss key: 'loss_vit_distill' (independent of all others).
        if need_vit_distill and intermediate_feats is not None:
            try:
                imgs = img_inputs[0]                         # (B, N, 3, H, W)
                B_v, N_v = imgs.shape[:2]
                imgs_flat = imgs.view(B_v * N_v, *imgs.shape[2:])  # (B*N, 3, H, W)

                # teacher.forward() uses @torch.no_grad() internally.
                teacher_feat = self.vit_teacher(imgs_flat)  # (B*N, C_t, Hp, Wp)

                if not hasattr(self, '_vit_total_steps'):
                    self._vit_total_steps = 0
                self._vit_total_steps += 1

                _should_log = (self._vit_debug_seen < self.vit_debug_print_steps) or \
                              (self._vit_total_steps % 100 == 0)
                if _should_log:
                    first_meta = img_metas[0] if img_metas else {}
                    sample_token = first_meta.get('sample_idx', first_meta.get('token', 'NA'))
                    interp_mode = 'student->teacher' if self.interpolate_student_to_teacher else 'teacher->student'
                    proj_info = ''
                    if self.channel_proj_vit is not None:
                        proj_info = f' proj={tuple(self.channel_proj_vit.weight.shape)}'
                    elif self.channel_proj_vit_teacher is not None:
                        proj_info = f' proj={tuple(self.channel_proj_vit_teacher.weight.shape)}'
                    print(
                        f"[DINOv3 ViT distill step={self._vit_total_steps}] "
                        f"token={sample_token} cams={N_v} "
                        f"imgs={tuple(imgs_flat.shape)} student_feat={tuple(intermediate_feats.shape)} "
                        f"teacher_feat={tuple(teacher_feat.shape)} interp={interp_mode}{proj_info}"
                    )
                    if self._vit_debug_seen < self.vit_debug_print_steps:
                        self._vit_debug_seen += 1

                student_aligned_v, teacher_aligned_v = self._align_stacked_for_vit(
                    intermediate_feats,  # (B*N, 1024, 16, 44)
                    teacher_feat,        # (B*N, C_t, Hp, Wp)
                )

                if student_aligned_v is not None and teacher_aligned_v is not None:
                    loss_vit = self.distillation_loss(student_aligned_v, teacher_aligned_v)
                    losses['loss_vit_distill'] = loss_vit
                    print(f"🧠 DINOv3 ViT Distill Loss: {loss_vit.item():.4f}")
                else:
                    losses['loss_vit_distill'] = torch.tensor(
                        0.0, device=img_feats[0].device)
            except Exception as _e:
                import traceback
                print(f'[warn] DINOv3 ViT distillation failed: {_e}')
                traceback.print_exc()
                losses['loss_vit_distill'] = torch.tensor(
                    0.0, device=img_feats[0].device)

        # ════════════════════════════════════════════════════════
        # STEP 5: UFM Depth Distillation Loss ← NEW CORRECT APPROACH
        # ════════════════════════════════════════════════════════
        
        if need_ufm_depth and depth_logits is not None:
            if self.training_stage in ['backbone_only', 'full']:
                
                # Get UFM depth GT from kwargs (loaded by LoadUFMDepth pipeline step)
                depth_gt = kwargs.get('ufm_depth_gt')
                depth_valid = kwargs.get('ufm_depth_valid')
                # depth_gt: (B*6, 16, 44) float tensor, depth in meters
                #   e.g. pixel at [2, 8, 20] = 15.3 means camera 2, feature pixel (8,20) = 15.3 meters
                # depth_valid: (B*6, 16, 44) bool tensor
                #   True where UFM successfully triangulated depth
                #   False for sky, moving objects, textureless surfaces
                
                if depth_gt is None or depth_valid is None:
                    print("⚠️ UFM depth GT missing!")
                    losses['loss_ufm_depth'] = torch.tensor(0.0, device=img_feats[0].device)
                else:
                    device = depth_logits.device
                    
                    # ensure tensors are on correct device
                    if not isinstance(depth_gt, torch.Tensor):
                        depth_gt = torch.from_numpy(depth_gt).to(device)
                    else:
                        depth_gt = depth_gt.to(device)
                    # depth_gt: (B*6, 16, 44) float, on GPU
                    
                    if not isinstance(depth_valid, torch.Tensor):
                        depth_valid = torch.from_numpy(depth_valid).to(device)
                    else:
                        depth_valid = depth_valid.to(device)
                    # depth_valid: (B*6, 16, 44) bool, on GPU
                    
                    # ── Handle batch dimension ──────────────────────────
                    # depth_logits from extract_feat: (B*6, 88, 16, 44)
                    # depth_gt from LoadUFMDepth:     (B, 6, 16, 44) or (B*6, 16, 44)?
                    # Let's check and reshape if needed
                    
                    B = img_inputs[0].shape[0]   # batch size, e.g. 1 or 4
                    N = 6                         # number of cameras
                    
                    if depth_gt.dim() == 4:
                        # shape is (B, 6, 16, 44) → reshape to (B*6, 16, 44)
                        depth_gt = depth_gt.view(B * N, *depth_gt.shape[2:])
                        depth_valid = depth_valid.view(B * N, *depth_valid.shape[2:])
                    # now depth_gt:    (B*6, 16, 44)
                    # now depth_valid: (B*6, 16, 44)
                    
                    # depth_logits: (B*6, 88, 16, 44) ← FlashOcc's depth prediction
                    # depth_gt:     (B*6, 16, 44) ← UFM depth in meters
                    # depth_valid:  (B*6, 16, 44) ← valid mask
                    
                    # Compute the loss!
                    loss_ufm_depth = self.ufm_depth_loss(
                        depth_logits,   # (B*6, 88, 16, 44) raw logits
                        depth_gt,       # (B*6, 16, 44) meters from UFM
                        depth_valid     # (B*6, 16, 44) bool mask
                    )
                    # loss_ufm_depth is a scalar, e.g. 2.34
                    
                    losses['loss_ufm_depth'] = loss_ufm_depth
                    print(f"✅ UFM Depth Loss: {loss_ufm_depth.item():.4f}")
        
        # ════════════════════════════════════════════════════════
        # STEP 5b: LiDAR Depth Supervision Loss
        # Uses gt_depth from PointToMultiViewDepth (sparse but accurate).
        # gt_depth shape: (B, 6, H, W) at full image resolution,
        # we min-pool it down to feature resolution (B*6, fH, fW) then
        # feed the same UFMDepthDistillationLoss (or any CE-bin loss).
        # ════════════════════════════════════════════════════════
        if self.lidar_depth_loss is not None and depth_logits is not None:
            if self.training_stage in ['backbone_only', 'full']:
                gt_depth_raw = kwargs.get('gt_depth')   # (B, 6, H, W), 0 = invalid
                if gt_depth_raw is None:
                    losses['loss_lidar_depth'] = torch.tensor(
                        0.0, device=img_feats[0].device)
                else:
                    device = depth_logits.device
                    gt_d = gt_depth_raw.float().to(device) \
                        if isinstance(gt_depth_raw, torch.Tensor) \
                        else torch.from_numpy(gt_depth_raw).float().to(device)
                    B_l, N_l, H_l, W_l = gt_d.shape
                    ds = getattr(self.img_view_transformer, 'downsample', 16)
                    # Expected feature resolution
                    input_size = getattr(self.img_view_transformer, 'input_size', (256, 704))
                    fH_exp = input_size[0] // ds

                    if H_l == fH_exp:
                        # Already at feature resolution (PointToMultiViewDepth
                        # called with downsample=ds in the data pipeline).
                        lidar_depth = gt_d.view(B_l * N_l, H_l, W_l)
                    else:
                        # gt_d is at image resolution — min-pool to feature res.
                        fH, fW = H_l // ds, W_l // ds
                        gt_d_patches = gt_d.view(B_l * N_l, fH, ds, fW, ds) \
                                           .permute(0, 1, 3, 2, 4).contiguous() \
                                           .view(B_l * N_l * fH * fW, ds * ds)
                        gt_d_nz = torch.where(
                            gt_d_patches == 0.0,
                            gt_d_patches.new_full(gt_d_patches.shape, 1e5),
                            gt_d_patches,
                        )
                        lidar_depth = gt_d_nz.min(dim=-1).values \
                                             .view(B_l * N_l, fH, fW)
                        lidar_depth = torch.where(
                            lidar_depth >= 1e4,
                            torch.zeros_like(lidar_depth),
                            lidar_depth,
                        )
                    lidar_valid = lidar_depth > 0.0                  # (B*N, fH, fW)

                    loss_lidar_depth = self.lidar_depth_loss(
                        depth_logits, lidar_depth, lidar_valid)
                    losses['loss_lidar_depth'] = loss_lidar_depth

        # ════════════════════════════════════════════════════════
        # STEP 5c: LSSViewTransformerBEVDepth built-in depth loss
        # When img_view_transformer is LSSViewTransformerBEVDepth it has a
        # proper dedicated DepthNet + get_depth_loss(gt_depth, depth).
        # gt_depth: (B, N, H, W) sparse LiDAR at IMAGE resolution.
        # This is the standard BEVDepth approach — binary BCE on one-hot bins.
        # ════════════════════════════════════════════════════════
        if (hasattr(self.img_view_transformer, 'get_depth_loss') and
                self.training_stage in ['backbone_only', 'full']):
            gt_depth_raw = kwargs.get('gt_depth')
            if gt_depth_raw is not None:
                device = img_feats[0].device
                gt_d = gt_depth_raw.float().to(device) \
                    if isinstance(gt_depth_raw, torch.Tensor) \
                    else torch.from_numpy(gt_depth_raw).float().to(device)
                # gt_d: (B, N, H, W) — image resolution, 0 = no LiDAR hit
                loss_bevdepth = self.img_view_transformer.get_depth_loss(
                    gt_d,   # (B, N, H, W)  ← image-res LiDAR depth
                    depth,  # (B*N, D, fH, fW) ← softmax from DepthNet
                )
                losses['loss_bevdepth'] = loss_bevdepth

        # ════════════════════════════════════════════════════════
        # STEP 6: Occupancy Loss (unchanged)
        # ════════════════════════════════════════════════════════
        
        if self.training_stage in ['finetune', 'full']:
            # Semi-supervised support:
            # - labeled samples contribute occupancy head gradient
            # - unlabeled samples only report detached monitor loss
            voxel_semantics = kwargs.get('voxel_semantics')
            mask_camera = kwargs.get('mask_camera')
            occ_bev_feature = img_feats[0]

            if self.upsample:
                occ_bev_feature = F.interpolate(
                    occ_bev_feature, scale_factor=2,
                    mode='bilinear', align_corners=True
                )

            if voxel_semantics is not None and mask_camera is not None:
                if img_metas:
                    labeled_mask = torch.tensor(
                        [m.get('is_labeled', True) for m in img_metas],
                        device=occ_bev_feature.device,
                        dtype=torch.bool,
                    )
                else:
                    labeled_mask = torch.ones(
                        occ_bev_feature.shape[0],
                        device=occ_bev_feature.device,
                        dtype=torch.bool,
                    )

                if labeled_mask.any():
                    loss_occ = self.forward_occ_train(
                        occ_bev_feature[labeled_mask],
                        voxel_semantics[labeled_mask],
                        mask_camera[labeled_mask],
                    )
                    losses.update(loss_occ)

                # Optional monitoring on unlabeled subset
                unlabeled_mask = ~labeled_mask
                if unlabeled_mask.any():
                    with torch.no_grad():
                        loss_occ_mon = self.forward_occ_train(
                            occ_bev_feature[unlabeled_mask],
                            voxel_semantics[unlabeled_mask],
                            mask_camera[unlabeled_mask],
                        )
                        losses['loss_occ_monitor'] = loss_occ_mon['loss_occ'].detach()
        
        elif self.training_stage == 'backbone_only':
            # monitor occupancy without training it
            with torch.no_grad():
                voxel_semantics = kwargs['voxel_semantics']
                mask_camera = kwargs['mask_camera']
                occ_bev_feature = img_feats[0]
                if self.upsample:
                    occ_bev_feature = F.interpolate(
                        occ_bev_feature, scale_factor=2,
                        mode='bilinear', align_corners=True
                    )
                loss_occ_monitor = self.forward_occ_train(occ_bev_feature, voxel_semantics, mask_camera)
                losses['loss_occ_monitor'] = loss_occ_monitor['loss_occ'].detach()
        
        # Safety check: make sure at least one loss tensor participates in autograd.
        # In semi-supervised runs an iteration can be unlabeled and missing depth GT,
        # which leaves only detached monitor scalars in `losses`.
        has_trainable_loss = False
        for v in losses.values():
            if isinstance(v, torch.Tensor) and v.requires_grad:
                has_trainable_loss = True
                break

        if not has_trainable_loss:
            losses['loss_dummy'] = img_feats[0].sum() * 0.0
        
        return losses
    
    def forward_occ_train(self, img_feats, voxel_semantics, mask_camera):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
        """
        outs = self.occ_head(img_feats)
        loss_occ = self.occ_head.loss(
            outs,  # (B, Dx, Dy, Dz, n_cls)
            voxel_semantics,  # (B, Dx, Dy, Dz)
            mask_camera,  # (B, Dx, Dy, Dz)
        )
        return loss_occ

    def simple_test(
        self,
        points,
        img_metas,
        img=None,
        rescale=False,
        **kwargs
    ):
        """Test function without augmentation.
        
        Returns:
            occ_list: List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        # ✅ FIX: Handle variable return values from extract_feat
        extract_results = self.extract_feat(
            points, 
            img_inputs=img, 
            img_metas=img_metas,
            return_intermediate=False,  # ← No distillation during test
            return_depth_features=False,  # ← No depth reconstruction during test
            **kwargs
        )
        
        # ✅ Flexible unpacking based on what was returned
        if len(extract_results) == 5:
            img_feats, pts_feats, depth, intermediate_feats, depth_feats = extract_results
        elif len(extract_results) == 4:
            img_feats, pts_feats, depth, intermediate_feats = extract_results
        else:
            img_feats, pts_feats, depth = extract_results[:3]

        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(
                occ_bev_feature, scale_factor=2,
                mode='bilinear', align_corners=True
            )

        occ_list = self.simple_test_occ(occ_bev_feature, img_metas)
        return occ_list
    def simple_test_occ(self, img_feats, img_metas=None):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            img_metas:

        Returns:
            occ_preds: List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        outs = self.occ_head(img_feats)
        if not hasattr(self.occ_head, "get_occ_gpu"):
            occ_preds = self.occ_head.get_occ(outs, img_metas)
        else:
            occ_preds = self.occ_head.get_occ_gpu(outs, img_metas)
        return occ_preds

    def forward_dummy(
        self,
        points=None,
        img_metas=None,
        img_inputs=None,
        **kwargs
    ):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)
        outs = self.occ_head(occ_bev_feature)
        return outs

@DETECTORS.register_module()
class BEVDepthOCC(BEVDepth):
    def __init__(self,
                 occ_head=None,
                 upsample=False,
                 **kwargs):
        super(BEVDepthOCC, self).__init__(**kwargs)
        self.occ_head = build_head(occ_head)
        self.pts_bbox_head = None
        self.upsample = upsample

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        losses = dict()
        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        voxel_semantics = kwargs['voxel_semantics']     # (B, Dx, Dy, Dz)
        mask_camera = kwargs['mask_camera']     # (B, Dx, Dy, Dz)

        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)

        loss_occ = self.forward_occ_train(occ_bev_feature, voxel_semantics, mask_camera)
        losses.update(loss_occ)
        # ✅ SAFETY CHECK: Ensure losses is never None
        if losses is None or len(losses) == 0:
            print("⚠️  WARNING: No losses computed! Returning dummy loss.")
            return {'loss_dummy': torch.tensor(0.0, device=img_feats[0].device, requires_grad=True)}

        return losses

    def forward_occ_train(self, img_feats, voxel_semantics, mask_camera):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
        """
        outs = self.occ_head(img_feats)
        # assert voxel_semantics.min() >= 0 and voxel_semantics.max() <= 17
        loss_occ = self.occ_head.loss(
            outs,  # (B, Dx, Dy, Dz, n_cls)
            voxel_semantics,  # (B, Dx, Dy, Dz)
            mask_camera,  # (B, Dx, Dy, Dz)
        )
        return loss_occ

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img, img_metas=img_metas, **kwargs)

        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)

        occ_list = self.simple_test_occ(occ_bev_feature, img_metas)    # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_list

    def simple_test_occ(self, img_feats, img_metas=None):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            img_metas:

        Returns:
            occ_preds: List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        outs = self.occ_head(img_feats)
        # occ_preds = self.occ_head.get_occ(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        occ_preds = self.occ_head.get_occ_gpu(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_preds

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)
        outs = self.occ_head(occ_bev_feature)
        return outs


@DETECTORS.register_module()
class BEVDepthPano(BEVDepthOCC):
    def __init__(self,
                 aux_centerness_head=None,
                 **kwargs):
        super(BEVDepthPano, self).__init__(**kwargs)
        self.aux_centerness_head = None
        if aux_centerness_head:
            train_cfg = kwargs['train_cfg']
            test_cfg = kwargs['test_cfg']
            pts_train_cfg = train_cfg.pts if train_cfg else None
            aux_centerness_head.update(train_cfg=pts_train_cfg)
            pts_test_cfg = test_cfg.pts if test_cfg else None
            aux_centerness_head.update(test_cfg=pts_test_cfg)
            self.aux_centerness_head = build_head(aux_centerness_head)
        if 'inst_class_ids' in kwargs:
            self.inst_class_ids = kwargs['inst_class_ids']
        else:
            self.inst_class_ids = [2, 3, 4, 5, 6, 7, 9, 10]
            
        X1, Y1, Z1 = 200, 200, 16
        coords_x = torch.arange(X1).float()
        coords_y = torch.arange(Y1).float()
        coords_z = torch.arange(Z1).float()
        self.coords = torch.stack(torch.meshgrid([coords_x, coords_y, coords_z])).permute(1, 2, 3, 0)  # W, H, D, 3
        self.st = torch.tensor([grid_config_occ['x'][0], grid_config_occ['y'][0], grid_config_occ['z'][0]])
        self.sx = torch.tensor([grid_config_occ['x'][2], grid_config_occ['y'][2], 0.4])
        self.is_to_d = False

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        losses = dict()
        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        voxel_semantics = kwargs['voxel_semantics']     # (B, Dx, Dy, Dz)
        mask_camera = kwargs['mask_camera']     # (B, Dx, Dy, Dz)

        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)

        loss_occ = self.forward_occ_train(occ_bev_feature, voxel_semantics, mask_camera)
        losses.update(loss_occ)
        
        losses_aux_centerness = self.forward_aux_centerness_train([occ_bev_feature], gt_bboxes_3d,
                                    gt_labels_3d, img_metas,
                                    gt_bboxes_ignore)
        losses.update(losses_aux_centerness)
        return losses
    
    def forward_aux_centerness_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None):
        outs = self.aux_centerness_head(pts_feats)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
        losses = self.aux_centerness_head.loss(*loss_inputs)
        return losses
        
    def simple_test_aux_centerness(self, x, img_metas, rescale=False, **kwargs):
        """Test function of point cloud branch."""
        # outs = self.aux_centerness_head(x)
        tx = self.aux_centerness_head.shared_conv(x[0])     # (B, C'=share_conv_channel, H, W)
        outs_inst_center_reg = self.aux_centerness_head.task_heads[0].reg(tx)
        outs_inst_center_height = self.aux_centerness_head.task_heads[0].height(tx)
        outs_inst_center_heatmap = self.aux_centerness_head.task_heads[0].heatmap(tx)
        outs = ([{
            "reg" : outs_inst_center_reg,
            "height" : outs_inst_center_height,
            "heatmap" : outs_inst_center_heatmap,
        }],)
                
        # # bbox_list = self.aux_centerness_head.get_bboxes(
        # #     outs, img_metas, rescale=rescale)
        # # bbox_results = [
        # #     bbox3d2result(bboxes, scores, labels)
        # #     for bboxes, scores, labels in bbox_list
        # # ]
        ins_cen_list = self.aux_centerness_head.get_centers(
            outs, img_metas, rescale=rescale)
        # return bbox_results, ins_cen_list
        return None, ins_cen_list

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        result_list = [dict() for _ in range(len(img_metas))]
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        w_pano = kwargs['w_pano'] if 'w_pano' in kwargs else True
        if w_pano == True:
            bbox_pts, ins_cen_list = self.simple_test_aux_centerness([occ_bev_feature], img_metas, rescale=rescale, **kwargs)

        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)

        occ_list = self.simple_test_occ(occ_bev_feature, img_metas)    # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        for result_dict, occ_pred in zip(result_list, occ_list):
            result_dict['pred_occ'] = occ_pred
     
        w_panoproc = kwargs['w_panoproc'] if 'w_panoproc' in kwargs else True                # 37.53 ms
        if w_panoproc == True:
            # # for pano
            inst_xyz = ins_cen_list[0][0]
            if self.is_to_d == False:
                self.st = self.st.to(inst_xyz)
                self.sx = self.sx.to(inst_xyz)
                self.coords = self.coords.to(inst_xyz)
                self.is_to_d = True
            
            inst_xyz = ((inst_xyz - self.st) / self.sx).int()
            
            inst_cls = ins_cen_list[2][0].int()
            
            inst_num = 18                                                                    # 37.62 ms
            # inst_occ = torch.tensor(occ_pred).to(inst_cls)
            # inst_occ = occ_pred.clone().detach()
            inst_occ = occ_pred.clone().detach()                                             # 37.61 ms
            if len(inst_cls) > 0:
                cls_sort, indices = inst_cls.sort()
                l2s = {}
                if len(inst_cls) == 1:
                    l2s[cls_sort[0].item()] = 0
                l2s[cls_sort[0].item()] = 0
                # # tind_list = cls_sort[1:] - cls_sort[:-1]!=0
                # # for tind in range(len(tind_list)):
                # #     if tind_list[tind] == True:
                # #         l2s[cls_sort[1+tind].item()] = tind + 1
                tind_list = (cls_sort[1:] - cls_sort[:-1])!=0
                if tind_list.__len__() > 0:
                    for tind in torch.range(0,len(tind_list)-1)[tind_list]:
                        l2s[cls_sort[1+int(tind.item())].item()] = int(tind.item()) + 1

                is_cuda = True
                # is_cuda = False
                if is_cuda == True:
                    inst_id_list = indices + inst_num
                    l2s_key = indices.new_tensor([detind2occind[k] for k in l2s.keys()]).to(torch.int)
                    inst_occ = nearest_assign(
                        occ_pred.to(torch.int), 
                        l2s_key.to(torch.int),
                        indices.new_tensor(occind2detind_cuda).to(torch.int),
                        inst_cls.to(torch.int),
                        inst_xyz.to(torch.int),
                        inst_id_list.to(torch.int)
                        )
                else:
                    for cls_label_num_in_occ in self.inst_class_ids:
                        mask = occ_pred == cls_label_num_in_occ
                        if mask.sum() == 0:
                            continue
                        else:
                            cls_label_num_in_inst = occind2detind[cls_label_num_in_occ]
                            select_mask = inst_cls==cls_label_num_in_inst
                            if sum(select_mask) > 0:
                                indices = self.coords[mask]
                                inst_index_same_cls = inst_xyz[select_mask]
                                select_ind = ((indices[:,None,:] - inst_index_same_cls[None,:,:])**2).sum(-1).argmin(axis=1).int()
                                inst_occ[mask] = select_ind + inst_num + l2s[cls_label_num_in_inst]
                
            result_list[0]['pano_inst'] = inst_occ #.cpu().numpy()

        return result_list

@DETECTORS.register_module()
class BEVDepth4DOCC(BEVDepth4D):
    def __init__(self,
                 occ_head=None,
                 upsample=False,
                 **kwargs):
        super(BEVDepth4DOCC, self).__init__(**kwargs)
        self.occ_head = build_head(occ_head)
        self.pts_bbox_head = None
        self.upsample = upsample

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        losses = dict()
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        voxel_semantics = kwargs['voxel_semantics']     # (B, Dx, Dy, Dz)
        mask_camera = kwargs['mask_camera']     # (B, Dx, Dy, Dz)
        loss_occ = self.forward_occ_train(img_feats[0], voxel_semantics, mask_camera)
        losses.update(loss_occ)
        return losses

    def forward_occ_train(self, img_feats, voxel_semantics, mask_camera):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
        """
        outs = self.occ_head(img_feats)
        assert voxel_semantics.min() >= 0 and voxel_semantics.max() <= 17
        loss_occ = self.occ_head.loss(
            outs,  # (B, Dx, Dy, Dz, n_cls)
            voxel_semantics,  # (B, Dx, Dy, Dz)
            mask_camera,  # (B, Dx, Dy, Dz)
        )
        return loss_occ

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img, img_metas=img_metas, **kwargs)

        occ_list = self.simple_test_occ(img_feats[0], img_metas)    # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_list

    def simple_test_occ(self, img_feats, img_metas=None):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            img_metas:

        Returns:
            occ_preds: List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        outs = self.occ_head(img_feats)
        # occ_preds = self.occ_head.get_occ(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        occ_preds = self.occ_head.get_occ_gpu(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_preds

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)
        outs = self.occ_head(occ_bev_feature)
        return outs

@DETECTORS.register_module()
class BEVDepth4DPano(BEVDepth4DOCC):
    def __init__(self,
                 aux_centerness_head=None,
                 **kwargs):
        super(BEVDepth4DPano, self).__init__(**kwargs)
        self.aux_centerness_head = None
        if aux_centerness_head:
            train_cfg = kwargs['train_cfg']
            test_cfg = kwargs['test_cfg']
            pts_train_cfg = train_cfg.pts if train_cfg else None
            aux_centerness_head.update(train_cfg=pts_train_cfg)
            pts_test_cfg = test_cfg.pts if test_cfg else None
            aux_centerness_head.update(test_cfg=pts_test_cfg)
            self.aux_centerness_head = build_head(aux_centerness_head)
        if 'inst_class_ids' in kwargs:
            self.inst_class_ids = kwargs['inst_class_ids']
        else:
            self.inst_class_ids = [2, 3, 4, 5, 6, 7, 9, 10]

        X1, Y1, Z1 = 200, 200, 16
        coords_x = torch.arange(X1).float()
        coords_y = torch.arange(Y1).float()
        coords_z = torch.arange(Z1).float()
        self.coords = torch.stack(torch.meshgrid([coords_x, coords_y, coords_z])).permute(1, 2, 3, 0)  # W, H, D, 3
        self.st = torch.tensor([grid_config_occ['x'][0], grid_config_occ['y'][0], grid_config_occ['z'][0]])
        self.sx = torch.tensor([grid_config_occ['x'][2], grid_config_occ['y'][2], 0.4])
        self.is_to_d = False

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        losses = dict()
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        voxel_semantics = kwargs['voxel_semantics']     # (B, Dx, Dy, Dz)
        mask_camera = kwargs['mask_camera']     # (B, Dx, Dy, Dz)
        loss_occ = self.forward_occ_train(img_feats[0], voxel_semantics, mask_camera)
        losses.update(loss_occ)
        
        losses_aux_centerness = self.forward_aux_centerness_train([img_feats[0]], gt_bboxes_3d,
                                    gt_labels_3d, img_metas,
                                    gt_bboxes_ignore)
        losses.update(losses_aux_centerness)
        return losses
    
    def forward_aux_centerness_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None):
        outs = self.aux_centerness_head(pts_feats)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
        losses = self.aux_centerness_head.loss(*loss_inputs)
        return losses
        
    def simple_test_aux_centerness(self, x, img_metas, rescale=False, **kwargs):
        """Test function of point cloud branch."""
        outs = self.aux_centerness_head(x)
        bbox_list = self.aux_centerness_head.get_bboxes(
            outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        ins_cen_list = self.aux_centerness_head.get_centers(
            outs, img_metas, rescale=rescale)
        return bbox_results, ins_cen_list

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        result_list = [dict() for _ in range(len(img_metas))]
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        w_pano = kwargs['w_pano'] if 'w_pano' in kwargs else True
        if w_pano == True:
            bbox_pts, ins_cen_list = self.simple_test_aux_centerness([occ_bev_feature], img_metas, rescale=rescale, **kwargs)

        occ_list = self.simple_test_occ(occ_bev_feature, img_metas)    # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        for result_dict, occ_pred in zip(result_list, occ_list):
            result_dict['pred_occ'] = occ_pred

        w_panoproc = kwargs['w_panoproc'] if 'w_panoproc' in kwargs else True
        if w_panoproc == True:
            # # for pano
            inst_xyz = ins_cen_list[0][0]
            if self.is_to_d == False:
                self.st = self.st.to(inst_xyz)
                self.sx = self.sx.to(inst_xyz)
                self.coords = self.coords.to(inst_xyz)
                self.is_to_d = True
            
            inst_xyz = ((inst_xyz - self.st) / self.sx).int()
            
            inst_cls = ins_cen_list[2][0].int()
            
            inst_num = 18                                                                    # 37.62 ms
            # inst_occ = torch.tensor(occ_pred).to(inst_cls)
            # inst_occ = occ_pred.clone().detach()
            inst_occ = occ_pred.clone().detach()                                             # 37.61 ms
            if len(inst_cls) > 0:
                cls_sort, indices = inst_cls.sort()
                l2s = {}
                if len(inst_cls) == 1:
                    l2s[cls_sort[0].item()] = 0
                l2s[cls_sort[0].item()] = 0
                # # tind_list = cls_sort[1:] - cls_sort[:-1]!=0
                # # for tind in range(len(tind_list)):
                # #     if tind_list[tind] == True:
                # #         l2s[cls_sort[1+tind].item()] = tind + 1
                tind_list = (cls_sort[1:] - cls_sort[:-1])!=0
                if tind_list.__len__() > 0:
                    for tind in torch.range(0,len(tind_list)-1)[tind_list]:
                        l2s[cls_sort[1+int(tind.item())].item()] = int(tind.item()) + 1

                is_cuda = True
                # is_cuda = False
                if is_cuda == True:
                    inst_id_list = indices + inst_num
                    l2s_key = indices.new_tensor([detind2occind[k] for k in l2s.keys()]).to(torch.int)
                    inst_occ = nearest_assign(
                        occ_pred.to(torch.int), 
                        l2s_key.to(torch.int),
                        indices.new_tensor(occind2detind_cuda).to(torch.int),
                        inst_cls.to(torch.int),
                        inst_xyz.to(torch.int),
                        inst_id_list.to(torch.int)
                        )
                else:
                    for cls_label_num_in_occ in self.inst_class_ids:
                        mask = occ_pred == cls_label_num_in_occ
                        if mask.sum() == 0:
                            continue
                        else:
                            cls_label_num_in_inst = occind2detind[cls_label_num_in_occ]
                            select_mask = inst_cls==cls_label_num_in_inst
                            if sum(select_mask) > 0:
                                indices = self.coords[mask]
                                inst_index_same_cls = inst_xyz[select_mask]
                                select_ind = ((indices[:,None,:] - inst_index_same_cls[None,:,:])**2).sum(-1).argmin(axis=1).int()
                                inst_occ[mask] = select_ind + inst_num + l2s[cls_label_num_in_inst]
                
            result_list[0]['pano_inst'] = inst_occ #.cpu().numpy()

        return result_list

@DETECTORS.register_module()
class BEVStereo4DOCC(BEVStereo4D):
    def __init__(self,
                 occ_head=None,
                 upsample=False,
                 **kwargs):
        super(BEVStereo4DOCC, self).__init__(**kwargs)
        self.occ_head = build_head(occ_head)
        self.pts_bbox_head = None
        self.upsample = upsample

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        losses = dict()
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        voxel_semantics = kwargs['voxel_semantics']     # (B, Dx, Dy, Dz)
        mask_camera = kwargs['mask_camera']     # (B, Dx, Dy, Dz)
        loss_occ = self.forward_occ_train(img_feats[0], voxel_semantics, mask_camera)
        losses.update(loss_occ)
        return losses

    def forward_occ_train(self, img_feats, voxel_semantics, mask_camera):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
        """
        outs = self.occ_head(img_feats)
        assert voxel_semantics.min() >= 0 and voxel_semantics.max() <= 17
        loss_occ = self.occ_head.loss(
            outs,  # (B, Dx, Dy, Dz, n_cls)
            voxel_semantics,  # (B, Dx, Dy, Dz)
            mask_camera,  # (B, Dx, Dy, Dz)
        )
        return loss_occ

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img, img_metas=img_metas, **kwargs)

        occ_list = self.simple_test_occ(img_feats[0], img_metas)    # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_list

    def simple_test_occ(self, img_feats, img_metas=None):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx) / (B, C, Dy, Dx)
            img_metas:

        Returns:
            occ_preds: List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        outs = self.occ_head(img_feats)
        # occ_preds = self.occ_head.get_occ(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        occ_preds = self.occ_head.get_occ_gpu(outs, img_metas)      # List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        return occ_preds

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        # img_feats: List[(B, C, Dz, Dy, Dx)/(B, C, Dy, Dx) , ]
        # pts_feats: None
        # depth: (B*N_views, D, fH, fW)
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        occ_bev_feature = img_feats[0]
        if self.upsample:
            occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                            mode='bilinear', align_corners=True)
        outs = self.occ_head(occ_bev_feature)
        return outs
    

@DETECTORS.register_module()
class BEVDetOCCTRT(BEVDetOCC):
    def __init__(self,
                 wocc=True,
                 wdet3d=True,
                 uni_train=True,
                 **kwargs):
        super(BEVDetOCCTRT, self).__init__(**kwargs)
        self.wocc = wocc
        self.wdet3d = wdet3d
        self.uni_train = uni_train
        
    def result_serialize(self, outs_det3d=None, outs_occ=None):
        outs_ = []
        if outs_det3d is not None:
            for out in outs_det3d:
                for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                    outs_.append(out[0][key])
        if outs_occ is not None:
            outs_.append(outs_occ)
        return outs_

    def result_deserialize(self, outs):
        outs_ = []
        keys = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']
        for head_id in range(len(outs) // 6):
            outs_head = [dict()]
            for kid, key in enumerate(keys):
                outs_head[0][key] = outs[head_id * 6 + kid]
            outs_.append(outs_head)
        return outs_

    def forward_part1(
        self,
        img,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x[0])
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        # depth = depth.reshape(-1)
        # tran_feat = tran_feat.flatten(0,2)
        return tran_feat.flatten(0,2), depth.reshape(-1)

    def forward_part2(
        self,
        tran_feat,
        depth,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
    ):
        tran_feat = tran_feat.reshape(6, 16, 44, 64)
        depth = depth.reshape(6, 16, 44, 44)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths,
                               int(self.img_view_transformer.grid_size[0].item()),
                               int(self.img_view_transformer.grid_size[1].item()),
                               int(self.img_view_transformer.grid_size[2].item())
                               ) # -> [1, 64, 200, 200]
        return x.reshape(-1)

    def forward_part3(
        self,
        x
    ):
        x = x.reshape(1, 200, 200, 64)
        x = x.permute(0, 3, 1, 2).contiguous()
        # return [x, 2*x, 3*x, 4*x, 5*x, 6*x, 7*x]
        bev_feature = self.img_bev_encoder_backbone(x)
        occ_bev_feature = self.img_bev_encoder_neck(bev_feature)

        outs_occ = None
        if self.wocc == True:
            if self.uni_train == True:
                if self.upsample:
                    occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                                    mode='bilinear', align_corners=True)
            outs_occ = self.occ_head(occ_bev_feature)

        outs_det3d = None
        if self.wdet3d == True:
            outs_det3d = self.pts_bbox_head([occ_bev_feature])

        outs = self.result_serialize(outs_det3d, outs_occ)
        return outs
    
    def forward_ori(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x[0])
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths,
                               int(self.img_view_transformer.grid_size[0].item()),
                               int(self.img_view_transformer.grid_size[1].item()),
                               int(self.img_view_transformer.grid_size[2].item())
                               )
        x = x.permute(0, 3, 1, 2).contiguous()
        # return [x, 2*x, 3*x, 4*x, 5*x, 6*x, 7*x]
        bev_feature = self.img_bev_encoder_backbone(x)
        occ_bev_feature = self.img_bev_encoder_neck(bev_feature)

        outs_occ = None
        if self.wocc == True:
            if self.uni_train == True:
                if self.upsample:
                    occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                                    mode='bilinear', align_corners=True)
            outs_occ = self.occ_head(occ_bev_feature)

        outs_det3d = None
        if self.wdet3d == True:
            outs_det3d = self.pts_bbox_head([occ_bev_feature])

        outs = self.result_serialize(outs_det3d, outs_occ)
        return outs

    def forward_with_argmax(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
    ):

        outs = self.forward_ori(
                img,
                ranks_depth,
                ranks_feat,
                ranks_bev,
                interval_starts,
                interval_lengths,
            )
        pred_occ_label = outs[0].argmax(-1)
        return pred_occ_label


    def get_bev_pool_input(self, input):
        input = self.prepare_inputs(input)
        coor = self.img_view_transformer.get_lidar_coor(*input[1:7])
        return self.img_view_transformer.voxel_pooling_prepare_v2(coor)


@DETECTORS.register_module()
class BEVDepthOCCTRT(BEVDetOCC):
    def __init__(self,
                 wocc=True,
                 wdet3d=True,
                 uni_train=True,
                 **kwargs):
        super(BEVDepthOCCTRT, self).__init__(**kwargs)
        self.wocc = wocc
        self.wdet3d = wdet3d
        self.uni_train = uni_train
        
    def result_serialize(self, outs_det3d=None, outs_occ=None):
        outs_ = []
        if outs_det3d is not None:
            for out in outs_det3d:
                for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                    outs_.append(out[0][key])
        if outs_occ is not None:
            outs_.append(outs_occ)
        return outs_

    def result_deserialize(self, outs):
        outs_ = []
        keys = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']
        for head_id in range(len(outs) // 6):
            outs_head = [dict()]
            for kid, key in enumerate(keys):
                outs_head[0][key] = outs[head_id * 6 + kid]
            outs_.append(outs_head)
        return outs_

    def forward_ori(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
        mlp_input,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x[0], mlp_input)
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths,
                               int(self.img_view_transformer.grid_size[0].item()),
                               int(self.img_view_transformer.grid_size[1].item()),
                               int(self.img_view_transformer.grid_size[2].item())
                               )
        x = x.permute(0, 3, 1, 2).contiguous()
        # return [x, 2*x, 3*x, 4*x, 5*x, 6*x, 7*x]
        bev_feature = self.img_bev_encoder_backbone(x)
        occ_bev_feature = self.img_bev_encoder_neck(bev_feature)

        outs_occ = None
        if self.wocc == True:
            if self.uni_train == True:
                if self.upsample:
                    occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                                    mode='bilinear', align_corners=True)
            outs_occ = self.occ_head(occ_bev_feature)

        outs_det3d = None
        if self.wdet3d == True:
            outs_det3d = self.pts_bbox_head([occ_bev_feature])

        outs = self.result_serialize(outs_det3d, outs_occ)
        return outs

    def forward_with_argmax(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
        mlp_input,
    ):

        outs = self.forward_ori(
                img,
                ranks_depth,
                ranks_feat,
                ranks_bev,
                interval_starts,
                interval_lengths,
                mlp_input,
            )
        pred_occ_label = outs[0].argmax(-1)
        return pred_occ_label


    def get_bev_pool_input(self, input):
        input = self.prepare_inputs(input)
        coor = self.img_view_transformer.get_lidar_coor(*input[1:7])
        mlp_input = self.img_view_transformer.get_mlp_input(*input[1:7])
                # sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda)  # (B, N_views, 27)
        return self.img_view_transformer.voxel_pooling_prepare_v2(coor), mlp_input


@DETECTORS.register_module()
class BEVDepthPanoTRT(BEVDepthPano):
    def __init__(self,
                 wocc=True,
                 wdet3d=True,
                 uni_train=True,
                 **kwargs):
        super(BEVDepthPanoTRT, self).__init__(**kwargs)
        self.wocc = wocc
        self.wdet3d = wdet3d
        self.uni_train = uni_train
        
    def result_serialize(self, outs_det3d=None, outs_occ=None):
        outs_ = []
        if outs_det3d is not None:
            for out in outs_det3d:
                for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                    outs_.append(out[0][key])
        if outs_occ is not None:
            outs_.append(outs_occ)
        return outs_

    def result_deserialize(self, outs):
        outs_ = []
        keys = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']
        for head_id in range(len(outs) // 6):
            outs_head = [dict()]
            for kid, key in enumerate(keys):
                outs_head[0][key] = outs[head_id * 6 + kid]
            outs_.append(outs_head)
        return outs_

    def forward_part1(
        self,
        img,
        mlp_input,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x[0], mlp_input)
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        # depth = depth.reshape(-1)
        # tran_feat = tran_feat.flatten(0,2)
        return tran_feat.flatten(0,2), depth.reshape(-1)

    def forward_part2(
        self,
        tran_feat,
        depth,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
    ):
        tran_feat = tran_feat.reshape(6, 16, 44, 64)
        depth = depth.reshape(6, 16, 44, 44)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths,
                               int(self.img_view_transformer.grid_size[0].item()),
                               int(self.img_view_transformer.grid_size[1].item()),
                               int(self.img_view_transformer.grid_size[2].item())
                               ) # -> [1, 64, 200, 200]
        return x.reshape(-1)

    def forward_part3(
        self,
        x
    ):
        x = x.reshape(1, 200, 200, 64)
        x = x.permute(0, 3, 1, 2).contiguous()
        # return [x, 2*x, 3*x, 4*x, 5*x, 6*x, 7*x]
        bev_feature = self.img_bev_encoder_backbone(x)
        occ_bev_feature = self.img_bev_encoder_neck(bev_feature)

        outs_occ = None
        if self.wocc == True:
            if self.uni_train == True:
                if self.upsample:
                    occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                                    mode='bilinear', align_corners=True)
            outs_occ = self.occ_head(occ_bev_feature)

        outs_det3d = None
        if self.wdet3d == True:
            outs_det3d = self.pts_bbox_head([occ_bev_feature])
        outs = self.result_serialize(outs_det3d, outs_occ)
        
        # outs_inst_center = self.aux_centerness_head([occ_bev_feature])
        x = self.aux_centerness_head.shared_conv(occ_bev_feature)     # (B, C'=share_conv_channel, H, W)
        # ���в�ͬtask_head,
        outs_inst_center_reg = self.aux_centerness_head.task_heads[0].reg(x)
        outs.append(outs_inst_center_reg)
        outs_inst_center_height = self.aux_centerness_head.task_heads[0].height(x)
        outs.append(outs_inst_center_height)
        outs_inst_center_heatmap = self.aux_centerness_head.task_heads[0].heatmap(x)
        outs.append(outs_inst_center_heatmap)

    def forward_ori(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
        mlp_input,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x[0], mlp_input)
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths,
                               int(self.img_view_transformer.grid_size[0].item()),
                               int(self.img_view_transformer.grid_size[1].item()),
                               int(self.img_view_transformer.grid_size[2].item())
                               )
        x = x.permute(0, 3, 1, 2).contiguous()
        # return [x, 2*x, 3*x, 4*x, 5*x, 6*x, 7*x]
        bev_feature = self.img_bev_encoder_backbone(x)
        occ_bev_feature = self.img_bev_encoder_neck(bev_feature)

        outs_occ = None
        if self.wocc == True:
            if self.uni_train == True:
                if self.upsample:
                    occ_bev_feature = F.interpolate(occ_bev_feature, scale_factor=2,
                                                    mode='bilinear', align_corners=True)
            outs_occ = self.occ_head(occ_bev_feature)

        outs_det3d = None
        if self.wdet3d == True:
            outs_det3d = self.pts_bbox_head([occ_bev_feature])
        outs = self.result_serialize(outs_det3d, outs_occ)

        # outs_inst_center = self.aux_centerness_head([occ_bev_feature])
        x = self.aux_centerness_head.shared_conv(occ_bev_feature)     # (B, C'=share_conv_channel, H, W)
        # ���в�ͬtask_head,
        outs_inst_center_reg = self.aux_centerness_head.task_heads[0].reg(x)
        outs.append(outs_inst_center_reg)
        outs_inst_center_height = self.aux_centerness_head.task_heads[0].height(x)
        outs.append(outs_inst_center_height)
        outs_inst_center_heatmap = self.aux_centerness_head.task_heads[0].heatmap(x)
        outs.append(outs_inst_center_heatmap)

        return outs

    def forward_with_argmax(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
        mlp_input,
    ):

        outs = self.forward_ori(
                img,
                ranks_depth,
                ranks_feat,
                ranks_bev,
                interval_starts,
                interval_lengths,
                mlp_input,
            )
        pred_occ_label = outs[0].argmax(-1)
        return pred_occ_label, *outs[1:]

    def get_bev_pool_input(self, input):
        input = self.prepare_inputs(input)
        coor = self.img_view_transformer.get_lidar_coor(*input[1:7])
        mlp_input = self.img_view_transformer.get_mlp_input(*input[1:7])
                # sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda)  # (B, N_views, 27)
        return self.img_view_transformer.voxel_pooling_prepare_v2(coor), mlp_input
