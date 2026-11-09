# Copyright (c) Phigent Robotics. All rights reserved.
import torch
import torch.nn.functional as F
from mmcv.runner import force_fp32

from mmdet3d.models import DETECTORS
from mmdet3d.models import CenterPoint
from mmdet3d.models import builder


@DETECTORS.register_module()
class BEVDet(CenterPoint):
    def __init__(self, img_backbone, img_neck, img_view_transformer, img_bev_encoder_backbone, img_bev_encoder_neck,
                 pts_bbox_head=None, **kwargs):
        super(BEVDet, self).__init__(img_backbone=img_backbone, img_neck=img_neck, pts_bbox_head=pts_bbox_head,
                                     **kwargs)
        self.img_view_transformer = builder.build_neck(img_view_transformer)
        self.img_bev_encoder_backbone = builder.build_backbone(img_bev_encoder_backbone)
        self.img_bev_encoder_neck = builder.build_neck(img_bev_encoder_neck)

    def image_encoder(self, img, stereo=False, return_intermediate=False, return_depth_features=False):
        """
        Args:
            img: (B, N, 3, H, W)
            stereo: bool
            return_intermediate: bool, whether to return intermediate features for distillation
            return_depth_features: bool, whether to return features for depth prediction
        Returns:
            x: (B, N, C, fH, fW)
            stereo_feat: (B*N, C_stereo, fH_stereo, fW_stereo) / None
            intermediate_feats: (B*N, C_intermediate, fH_int, fW_int) / None
            depth_feats: (B*N, C_depth, fH_depth, fW_depth) / None  ← NEW
        """
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        
        # Get backbone features
        x = self.img_backbone(imgs)
        
        stereo_feat = None
        intermediate_feats = None
        depth_feats = None  # ← NEW
        
        if stereo:
            stereo_feat = x[0]
            x = x[1:]
        
        # ✅ Capture intermediate features for distillation
        if return_intermediate and isinstance(x, (tuple, list)):
            intermediate_feats = x[0] if len(x) > 0 else None
        
        # ✅ NEW: Capture features for depth prediction (same as distillation)
        if return_depth_features and isinstance(x, (tuple, list)):
            depth_feats = x[0] if len(x) > 0 else None
        
        if self.with_img_neck:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:
                x = x[0]
        
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        
        return x, stereo_feat, intermediate_feats, depth_feats  # ← UPDATED return

    @force_fp32()
    def bev_encoder(self, x):
        """
        Args:
            x: (B, C, Dy, Dx)
        Returns:
            x: (B, C', 2*Dy, 2*Dx)
        """
        x = self.img_bev_encoder_backbone(x)
        x = self.img_bev_encoder_neck(x)
        if type(x) in [list, tuple]:
            x = x[0]
        return x

    def prepare_inputs(self, inputs):
        # split the inputs into each frame
        assert len(inputs) == 7
        B, N, C, H, W = inputs[0].shape
        imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda = \
            inputs

        sensor2egos = sensor2egos.view(B, N, 4, 4)
        ego2globals = ego2globals.view(B, N, 4, 4)

        # calculate the transformation from adj sensor to key ego
        keyego2global = ego2globals[:, 0,  ...].unsqueeze(1)    # (B, 1, 4, 4)
        global2keyego = torch.inverse(keyego2global.double())   # (B, 1, 4, 4)
        sensor2keyegos = \
            global2keyego @ ego2globals.double() @ sensor2egos.double()     # (B, N_views, 4, 4)
        sensor2keyegos = sensor2keyegos.float()

        return [imgs, sensor2keyegos, ego2globals, intrins,
                post_rots, post_trans, bda]

    def extract_img_feat(self, img_inputs, img_metas, return_intermediate=False, return_depth_features=False, **kwargs):
        # Step 1: prepare camera calibration inputs
        img_inputs = self.prepare_inputs(img_inputs)
        # img_inputs is now a list of 7 tensors:
        # [imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda]
        
        # Step 2: run backbone (ResNet) + neck (FPN)
        x, _, intermediate_feats, depth_feats = self.image_encoder(
            img_inputs[0],                           # imgs: (B, N, 3, H, W)
            return_intermediate=return_intermediate,  # for DINOv2 distillation
            return_depth_features=return_depth_features  # old approach, keep for compat
        )
        # x shape after image_encoder: (B, N, 256, 16, 44)
        # intermediate_feats: (B*N, 1024, 16, 44) or None
        # depth_feats: (B*N, 1024, 16, 44) or None (old approach)
        
        # Step 3: run view transformer (LSS)
        # ✅ If transformer is LSSViewTransformerBEVDepth, it needs mlp_input
        # (camera intrinsics + extrinsics embedded for the deeper DepthNet).
        # Base LSSViewTransformer only needs 7-element input.
        has_mlp = hasattr(self.img_view_transformer, 'get_mlp_input')
        if has_mlp:
            mlp_input = self.img_view_transformer.get_mlp_input(
                *img_inputs[1:7]   # sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda
            )                      # → (B, N, 27)
            transformer_input = [x] + img_inputs[1:7] + [mlp_input]
        else:
            transformer_input = [x] + img_inputs[1:7]

        # ✅ Both LSSViewTransformer and LSSViewTransformerBEVDepth now return
        # 3 values: (bev_feat, depth_softmax, depth_logits)
        bev_feat, depth, depth_logits = self.img_view_transformer(transformer_input)
        # bev_feat: (B, 64, 200, 200) ← BEV feature map
        # depth: (B*6, 88, 16, 44) ← softmax probabilities (used internally)
        # depth_logits: (B*6, 88, 16, 44) ← RAW logits BEFORE softmax ← NEW!
        
        # Step 4: run BEV encoder (ResNet on BEV features)
        x = self.bev_encoder(bev_feat)
        # x shape: (B, 256, 200, 200) ← enhanced BEV features
        
        # ✅ CHANGED: return depth_logits as 5th value
        return [x], depth, intermediate_feats, depth_feats, depth_logits
        # [x]: list containing (B, 256, 200, 200) ← for occupancy head
        # depth: (B*6, 88, 16, 44) softmax probs
        # intermediate_feats: (B*6, 1024, 16, 44) or None
        # depth_feats: (B*6, 1024, 16, 44) or None
        # depth_logits: (B*6, 88, 16, 44) RAW logits ← NEW

    def extract_feat(self, points, img_inputs, img_metas, return_intermediate=False, return_depth_features=False, **kwargs):
        # call extract_img_feat which now returns 5 values
        img_feats, depth, intermediate_feats, depth_feats, depth_logits = \
            self.extract_img_feat(
                img_inputs, img_metas,
                return_intermediate=return_intermediate,
                return_depth_features=return_depth_features,
                **kwargs
            )
        # img_feats: [(B, 256, 200, 200)] ← list with one element
        # depth: (B*6, 88, 16, 44) ← softmax depth probabilities
        # intermediate_feats: (B*6, 1024, 16, 44) or None
        # depth_feats: (B*6, 1024, 16, 44) or None
        # depth_logits: (B*6, 88, 16, 44) ← RAW logits ← NEW
        
        pts_feats = None  # no LiDAR used
        
        # ✅ CHANGED: return 6 values now (added depth_logits)
        return img_feats, pts_feats, depth, intermediate_feats, depth_feats, depth_logits

    def forward_train(self,
                      points=None,
                      img_inputs=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      img_metas=None,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_inputs:
                imgs:  (B, N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N_views, 4, 4)
                ego2globals: (B, N_views, 4, 4)
                intrins:     (B, N_views, 3, 3)
                post_rots:   (B, N_views, 3, 3)
                post_trans:  (B, N_views, 3)
                bda_rot:  (B, 3, 3)
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, _ , _= self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        losses = dict()
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses

    def forward_test(self,
                     points=None,
                     img_inputs=None,
                     img_metas=None,
                     **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        for var, name in [(img_inputs, 'img_inputs'),
                          (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))

        num_augs = len(img_inputs)
        if num_augs != len(img_metas):
            raise ValueError(
                'num of augmentations ({}) != num of image meta ({})'.format(
                    len(img_inputs), len(img_metas)))

        if not isinstance(img_inputs[0][0], list):
            img_inputs = [img_inputs] if img_inputs is None else img_inputs
            points = [points] if points is None else points
            return self.simple_test(points[0], img_metas[0], img_inputs[0],
                                    **kwargs)
        else:
            return self.aug_test(None, img_metas[0], img_inputs[0], **kwargs)

    def aug_test(self, points, img_metas, img=None, rescale=False):
        """Test function without augmentaiton."""
        assert False

    def simple_test(self,
                    points,
                    img_metas,
                    img_inputs=None,
                    rescale=False,
                    **kwargs):
        """Test function without augmentaiton.
        Returns:
            bbox_list: List[dict0, dict1, ...]   len = bs
            dict: {
                'pts_bbox':  dict: {
                              'boxes_3d': (N, 9)
                              'scores_3d': (N, )
                              'labels_3d': (N, )
                             }
            }
        """
        img_feats, _, _,_ = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        bbox_list = [dict() for _ in range(len(img_metas))]
        bbox_pts = self.simple_test_pts(img_feats, img_metas, rescale=rescale)
        # bbox_pts: List[dict0, dict1, ...],  len = batch_size
        # dict: {
        #   'boxes_3d': (N, 9)
        #   'scores_3d': (N, )
        #   'labels_3d': (N, )
        # }
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return bbox_list

    def forward_dummy(self, points=None, img_metas=None, img_inputs=None, **kwargs):
        img_feats, _, _, _ = self.extract_feat( 
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        assert self.with_pts_bbox
        outs = self.pts_bbox_head(img_feats)
        return outs