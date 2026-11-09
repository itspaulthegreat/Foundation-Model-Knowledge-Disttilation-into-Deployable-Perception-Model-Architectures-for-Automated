# projects/mmdet3d_plugin/models/dense_heads/image_depth_head.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet3d.models.builder import HEADS, build_loss


@HEADS.register_module(force=True)
class ImageDepthHead(BaseModule):
    """
    Predict depth from image features for reconstruction loss.
    
    Args:
        in_channels (int): Input feature channels (e.g., 1024 from ResNet layer2)
        mid_channels (int): Hidden layer channels
        num_depth_bins (int): Number of discrete depth bins (default: 88 for 1-45m @ 0.5m)
        depth_min (float): Minimum depth in meters
        depth_max (float): Maximum depth in meters
        use_sigmoid (bool): Use sigmoid activation for continuous depth prediction
        loss_depth (dict): Depth reconstruction loss config
    """
    
    def __init__(
        self,
        in_channels=1024,
        mid_channels=256,
        num_depth_bins=88,
        depth_min=1.0,
        depth_max=45.0,
        use_sigmoid=True,
        loss_depth=dict(
            type='SmoothL1Loss',
            reduction='none',
            loss_weight=1.0
        ),
        init_cfg=None,
    ):
        super(ImageDepthHead, self).__init__(init_cfg=init_cfg)
        
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.num_depth_bins = num_depth_bins
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.use_sigmoid = use_sigmoid
        
        # Depth prediction network
        self.depth_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 1),  # Output 1 channel for depth
        )
        
        self.loss_depth = build_loss(loss_depth)
        
        # For normalization
        self.depth_range = depth_max - depth_min
    
    def forward(self, x):
        """
        Args:
            x: (B*N, C, fH, fW) - Image features from backbone
        
        Returns:
            depth_pred: (B*N, 1, fH, fW) - Predicted depth in meters
        """
        depth_logits = self.depth_conv(x)  # (B*N, 1, fH, fW)
        
        if self.use_sigmoid:
            # Sigmoid: 0-1 → depth_min to depth_max
            depth_pred = torch.sigmoid(depth_logits)
            depth_pred = self.depth_min + depth_pred * self.depth_range
        else:
            # Direct regression (use with caution)
            depth_pred = F.relu(depth_logits) + self.depth_min
        
        return depth_pred
    

    def loss(self, depth_pred, depth_gt, valid_mask):
        """
        Compute depth reconstruction loss.
        
        Args:
            depth_pred: (B*N, 1, fH_pred, fW_pred) - Predicted depth
            depth_gt: (B*N, fH_gt, fW_gt) - Ground truth UFM depth (NO batch dim!)
            valid_mask: (B*N, fH_gt, fW_gt) - Valid depth mask
        
        Returns:
            dict: Loss dictionary
        """
        # ✅ STEP 1: Remove channel dimension from prediction
        if depth_pred.dim() == 4:
            depth_pred = depth_pred.squeeze(1)  # (B*N, fH_pred, fW_pred)
        print("console4",depth_pred.shape)
        # ✅ STEP 2: Ensure GT has correct shape (should already be B*N, H, W)
        if depth_gt.dim() == 4 and depth_gt.shape[0] == 1:
            # If somehow batched, remove batch dim
            depth_gt = depth_gt.squeeze(0)  # (N, H, W)
            valid_mask = valid_mask.squeeze(0)  # (N, H, W)
        print("console4",depth_gt.shape)
        print("console4",valid_mask.shape)
        # ✅ STEP 3: AUTO-RESIZE GT TO MATCH PREDICTION
        if depth_pred.shape[-2:] != depth_gt.shape[-2:]:
            print(f"⚠️  Resizing GT from {depth_gt.shape[-2:]} to {depth_pred.shape[-2:]}")
            
            # Resize depth_gt
            depth_gt = F.interpolate(
                depth_gt.unsqueeze(1).float(),  # (B*N, 1, fH_gt, fW_gt)
                size=depth_pred.shape[-2:],      # (fH_pred, fW_pred)
                mode='nearest'
            ).squeeze(1)  # (B*N, fH_pred, fW_pred)
            
            # Resize valid_mask
            valid_mask = F.interpolate(
                valid_mask.unsqueeze(1).float(),
                size=depth_pred.shape[-2:],
                mode='nearest'
            ).squeeze(1).bool()  # (B*N, fH_pred, fW_pred)
        
       
        # ✅ STEP 4: COMPUTE LOSS (on log-normalized depth for better gradient)
        # Normalize both pred and gt to [0,1] range before SmoothL1
        depth_range = self.depth_max - self.depth_min
        depth_pred_norm = (depth_pred - self.depth_min) / depth_range
        depth_gt_norm = (depth_gt - self.depth_min) / depth_range
        depth_gt_norm = torch.clamp(depth_gt_norm, 0.0, 1.0)
        
        loss = self.loss_depth(depth_pred_norm, depth_gt_norm)  # (B*N, fH, fW)
        print("console4", loss.shape)
        # Mask invalid pixels
        valid_mask = valid_mask.float()
        loss = loss * valid_mask
        
        # ✅ STEP 5: AGGREGATE
        num_valid = valid_mask.sum()
        if num_valid > 0:
            loss_depth = loss.sum() / (num_valid + 1e-6)
        else:
            print(f"⚠️  No valid pixels for depth loss!")
            loss_depth = torch.tensor(0.0, device=depth_pred.device, requires_grad=True)
        
        return {'loss_img_depth': loss_depth}