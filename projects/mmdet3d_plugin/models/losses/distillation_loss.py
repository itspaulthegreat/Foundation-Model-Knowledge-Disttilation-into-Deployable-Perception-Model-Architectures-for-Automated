# projects/mmdet3d_plugin/models/losses/distillation_loss.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import LOSSES


# ═══════════════════════════════════════════════════════════════════════════
# 1. ORIGINAL COSINE SIMILARITY LOSS (✅ KEEP - Backward Compatible)
# ═══════════════════════════════════════════════════════════════════════════

@LOSSES.register_module(name='CosineSimilarityLoss', force=True)
class DistillationLoss(nn.Module):
    """Original cosine similarity loss."""
    def __init__(
        self,
        loss_type='cosine',
        loss_weight=0.7,
        temperature=1.0,
        normalize_features=True,
        skip_normalization_if_done=False,
    ):
        super(DistillationLoss, self).__init__()
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.temperature = temperature
        self.normalize_features = normalize_features
        self.skip_normalization_if_done = skip_normalization_if_done
    
    def cosine_loss(self, student_feat, teacher_feat):
        """Cosine similarity loss with normalization."""
        B_N, C, H, W = student_feat.shape
        
        # Flatten spatial
        student_flat = student_feat.permute(0, 2, 3, 1).reshape(-1, C)
        teacher_flat = teacher_feat.permute(0, 2, 3, 1).reshape(-1, C)
        
        # Normalization logic
        if self.normalize_features and not self.skip_normalization_if_done:
            student_flat = F.normalize(student_flat, p=2, dim=1)
            teacher_flat = F.normalize(teacher_flat, p=2, dim=1)
        
        # Compute cosine similarity
        cosine_sim = (student_flat * teacher_flat).sum(dim=1)
        cosine_sim = cosine_sim / self.temperature
        
        loss = 1.0 - cosine_sim.mean()
        
        return loss
    
    def mse_loss(self, student_feat, teacher_feat):
        """Mean squared error between student and teacher features."""
        if self.normalize_features and not self.skip_normalization_if_done:
            student_feat = F.normalize(student_feat, p=2, dim=1)
            teacher_feat = F.normalize(teacher_feat, p=2, dim=1)
        return F.mse_loss(student_feat, teacher_feat)

    def forward(self, student_feat, teacher_feat):
        if self.loss_type == 'cosine':
            loss = self.cosine_loss(student_feat, teacher_feat)
        elif self.loss_type == 'mse':
            loss = self.mse_loss(student_feat, teacher_feat)
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented")
        
        return self.loss_weight * loss


@LOSSES.register_module(name='MSEDistillationLoss', force=True)
class MSEDistillationLoss(DistillationLoss):
    """Distillation using feature MSE loss instead of cosine similarity."""
    def __init__(
        self,
        loss_weight=1.0,
        normalize_features=False,
        skip_normalization_if_done=False,
    ):
        super().__init__(
            loss_type='mse',
            loss_weight=loss_weight,
            normalize_features=normalize_features,
            skip_normalization_if_done=skip_normalization_if_done,
        )


# ═══════════════════════════════════════════════════════════════════════════
# 2. PKD LOSS (✅ KEEP - Backward Compatible)
# ═══════════════════════════════════════════════════════════════════════════

@LOSSES.register_module(name='PKDLoss', force=True)
class PKDLoss(nn.Module):
    """
    Pearson Correlation Coefficient-based Knowledge Distillation.
    
    From: "PKD: General Distillation Framework for Object Detectors via 
           Pearson Correlation Coefficient" (NeurIPS 2022)
    """
    def __init__(self, loss_weight=1.0, eps=1e-8):
        super(PKDLoss, self).__init__()
        self.loss_weight = loss_weight
        self.eps = eps
    
    def forward(self, student_feat, teacher_feat):
        """
        Args:
            student_feat: (B, C, H, W)
            teacher_feat: (B, C, H, W)
        """
        B, C, H, W = student_feat.shape
        
        # Flatten spatial dimensions: (B, C, H*W)
        student_flat = student_feat.view(B, C, -1)
        teacher_flat = teacher_feat.view(B, C, -1)
        
        # Step 1: Zero-mean normalization (per channel)
        student_mean = student_flat.mean(dim=2, keepdim=True)
        teacher_mean = teacher_flat.mean(dim=2, keepdim=True)
        
        student_centered = student_flat - student_mean
        teacher_centered = teacher_flat - teacher_mean
        
        # Step 2: L2 normalization (unit variance)
        student_norm = F.normalize(student_centered, p=2, dim=2, eps=self.eps)
        teacher_norm = F.normalize(teacher_centered, p=2, dim=2, eps=self.eps)
        
        # Step 3: Pearson correlation = dot product of normalized features
        correlation = (student_norm * teacher_norm).sum(dim=2).mean()
        
        # Loss: maximize correlation (minimize 1 - correlation)
        loss = 1.0 - correlation
        
        return self.loss_weight * loss


# ═══════════════════════════════════════════════════════════════════════════
# 3. ATTENTION TRANSFER LOSS (✅ KEEP - Backward Compatible)
# ═══════════════════════════════════════════════════════════════════════════

@LOSSES.register_module(name='AttentionLoss', force=True)
class AttentionLoss(nn.Module):
    """
    Attention Transfer Loss.
    
    From: "Paying More Attention to Attention: Improving the Performance of 
           Convolutional Neural Networks via Attention Transfer" (ICLR 2017)
    """
    def __init__(self, loss_weight=1.0, beta=2, normalize=True):
        super(AttentionLoss, self).__init__()
        self.loss_weight = loss_weight
        self.beta = beta
        self.normalize = normalize
    
    def compute_attention_map(self, feat):
        """
        Args:
            feat: (B, C, H, W)
        Returns:
            attn: (B, H*W) - normalized attention weights
        """
        B, C, H, W = feat.shape
        
        # Sum of absolute activations across channels, raised to power beta
        attn = feat.abs().pow(self.beta).sum(dim=1)  # (B, H, W)
        
        # Flatten spatial dimensions
        attn = attn.view(B, -1)  # (B, H*W)
        
        if self.normalize:
            attn = F.normalize(attn, p=1, dim=1)
        
        return attn
    
    def forward(self, student_feat, teacher_feat):
        student_attn = self.compute_attention_map(student_feat)
        teacher_attn = self.compute_attention_map(teacher_feat)
        
        # MSE loss between attention maps
        loss = F.mse_loss(student_attn, teacher_attn)
        
        return self.loss_weight * loss


# ═══════════════════════════════════════════════════════════════════════════
# 4. NEW: UNCERTAINTY WEIGHTING MODULE
# ═══════════════════════════════════════════════════════════════════════════

class UncertaintyWeighting(nn.Module):
    """
    Learnable uncertainty-based loss weighting.
    
    From: "Multi-Task Learning Using Uncertainty to Weigh Losses" (CVPR 2018)
    https://arxiv.org/abs/1705.07115
    
    Formula: weighted_loss = (1 / (2*sigma^2)) * loss + log(sigma)
    Where: sigma = exp(log_var / 2)
    
    Args:
        num_losses (int): Number of losses to balance
        init_log_var (float): Initial value for log_var (default: 0.0 -> sigma=1.0)
    """
    def __init__(self, num_losses, init_log_var=0.0):
        super(UncertaintyWeighting, self).__init__()
        # Learnable log variance for each loss
        self.log_vars = nn.Parameter(torch.full((num_losses,), init_log_var))
    
    def forward(self, losses):
        """
        Args:
            losses (list of Tensors): [loss1, loss2, ...]
        
        Returns:
            weighted_loss (Tensor): Combined weighted loss
            loss_dict (dict): Individual weighted losses for logging
        """
        weighted_losses = []
        loss_dict = {}
        
        for i, loss in enumerate(losses):
            # Compute precision = 1 / (2 * sigma^2)
            precision = torch.exp(-self.log_vars[i])
            
            # Weighted loss = precision * loss + log_var
            weighted = precision * loss + self.log_vars[i]
            weighted_losses.append(weighted)
            
            # For logging
            sigma = torch.exp(0.5 * self.log_vars[i])
            loss_dict[f'loss_{i}'] = loss.item()
            loss_dict[f'sigma_{i}'] = sigma.item()
        
        return torch.stack(weighted_losses).sum(), loss_dict


# ═══════════════════════════════════════════════════════════════════════════
# 5. COMBINED DISTILLATION LOSS (✅ UPDATED - Now with Uncertainty Weighting)
# ═══════════════════════════════════════════════════════════════════════════

@LOSSES.register_module(name='CombinedDistillationLoss', force=True)
class CombinedDistillationLoss(nn.Module):
    """
    Combined distillation loss with OPTIONAL uncertainty weighting.
    
    ✅ BACKWARD COMPATIBLE: All old configs work without changes!
    
    Usage:
        1. MANUAL WEIGHTS (default, backward compatible):
           CombinedDistillationLoss(
               use_pkd=True, 
               use_attention=True,
               pkd_weight=0.5, 
               attention_weight=0.5
           )
        
        2. UNCERTAINTY WEIGHTING (new feature):
           CombinedDistillationLoss(
               use_pkd=True, 
               use_attention=True,
               use_uncertainty_weighting=True  # ← Just add this!
           )
    """
    def __init__(
        self,
        # Flags to enable/disable each loss
        use_cosine=True,
        use_pkd=False,
        use_attention=False,
        
        # ✅ NEW: Uncertainty weighting flag (DEFAULT: False for backward compatibility)
        use_uncertainty_weighting=False,
        
        # Individual loss weights (used when use_uncertainty_weighting=False)
        cosine_weight=1.0,
        pkd_weight=1.0,
        attention_weight=1.0,
        
        # Cosine-specific params
        temperature=1.0,
        normalize_features=True,
        
        # Attention-specific params
        attention_beta=2,
        attention_normalize=True
    ):
        super(CombinedDistillationLoss, self).__init__()
        
        self.use_cosine = use_cosine
        self.use_pkd = use_pkd
        self.use_attention = use_attention
        self.use_uncertainty_weighting = use_uncertainty_weighting
        
        # Count active losses
        self.active_losses = []
        if use_cosine:
            self.active_losses.append('cosine')
        if use_pkd:
            self.active_losses.append('pkd')
        if use_attention:
            self.active_losses.append('attention')
        
        if len(self.active_losses) == 0:
            raise ValueError("At least one loss type must be enabled!")
        
        # ✅ Initialize uncertainty weighting if enabled
        if use_uncertainty_weighting:
            self.uncertainty_weighting = UncertaintyWeighting(
                num_losses=len(self.active_losses)
            )
            print(f"\n{'='*80}")
            print("🎯 UNCERTAINTY WEIGHTING ENABLED")
            print(f"{'='*80}")
            print(f"Active losses: {self.active_losses}")
            print(f"Learnable parameters: {len(self.active_losses)} log_vars")
            print(f"Initial sigma values: [1.0] * {len(self.active_losses)}")
            print(f"{'='*80}\n")
        else:
            self.uncertainty_weighting = None
            self.manual_weights = {
                'cosine': cosine_weight,
                'pkd': pkd_weight,
                'attention': attention_weight
            }
            print(f"\n{'='*80}")
            print("📊 MANUAL LOSS WEIGHTING (Backward Compatible Mode)")
            print(f"{'='*80}")
            for name in self.active_losses:
                print(f"  {name}: weight={self.manual_weights[name]}")
            print(f"{'='*80}\n")
        
        # Initialize loss modules (unchanged)
        if use_cosine:
            self.cosine_loss = DistillationLoss(
                loss_type='cosine',
                loss_weight=1.0,  # Will be scaled externally
                temperature=temperature,
                normalize_features=normalize_features
            )
        
        if use_pkd:
            self.pkd_loss = PKDLoss(loss_weight=1.0)
        
        if use_attention:
            self.attn_loss = AttentionLoss(
                loss_weight=1.0,
                beta=attention_beta,
                normalize=attention_normalize
            )
    
    def forward(self, student_feat, teacher_feat):
        """
        Args:
            student_feat: (B, C, H, W)
            teacher_feat: (B, C, H, W)
        
        Returns:
            total_loss (Tensor): Weighted sum of all losses
        """
        # Compute all active losses
        losses = []
        loss_names = []
        
        if self.use_cosine:
            losses.append(self.cosine_loss(student_feat, teacher_feat))
            loss_names.append('cosine')
        
        if self.use_pkd:
            losses.append(self.pkd_loss(student_feat, teacher_feat))
            loss_names.append('pkd')
        
        if self.use_attention:
            losses.append(self.attn_loss(student_feat, teacher_feat))
            loss_names.append('attention')
        
        # ✅ Apply weighting strategy
        if self.use_uncertainty_weighting:
            # NEW: Automatic weighting via uncertainty
            total_loss, log_dict = self.uncertainty_weighting(losses)
            
            # Optional: Print during training (rank 0 only)
            try:
                if torch.distributed.is_initialized():
                    is_main_process = torch.distributed.get_rank() == 0
                else:
                    is_main_process = True
            except:
                is_main_process = True
            
            if is_main_process:
                if not hasattr(self, '_log_counter'):
                    self._log_counter = 0
                self._log_counter += 1
                
                # Log every 50 iterations
                if self._log_counter % 50 == 0:
                    print(f"\n[Uncertainty Weighting] Iteration {self._log_counter}")
                    for i, name in enumerate(loss_names):
                        print(f"  {name}: loss={log_dict[f'loss_{i}']:.4f}, "
                              f"sigma={log_dict[f'sigma_{i}']:.4f}")
        else:
            # OLD: Manual weighting (backward compatible)
            total_loss = 0.0
            for loss, name in zip(losses, loss_names):
                total_loss += self.manual_weights[name] * loss
        
        return total_loss

# ADD TO: projects/mmdet3d_plugin/models/losses/distillation_loss.py

@LOSSES.register_module()
class DepthReconstructionLoss(nn.Module):
    """
    Depth reconstruction loss with adaptive weighting.
    
    Supports:
    - L1 loss (robust to outliers)
    - SmoothL1 loss (less sensitive to outliers)
    - Log depth loss (emphasizes relative error)
    """
    
    def __init__(
        self,
        loss_type='smoothl1',  # 'l1', 'smoothl1', 'log'
        loss_weight=1.0,
        beta=1.0,  # For SmoothL1
        log_eps=1e-3,  # For log loss
    ):
        super(DepthReconstructionLoss, self).__init__()
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.beta = beta
        self.log_eps = log_eps
    
    def forward(self, depth_pred, depth_gt, weight=None):
        """
        Args:
            depth_pred: (N,) or (B, H, W)
            depth_gt: same shape as depth_pred
            weight: (optional) per-pixel weight
        """
        if self.loss_type == 'l1':
            loss = F.l1_loss(depth_pred, depth_gt, reduction='none')
        
        elif self.loss_type == 'smoothl1':
            loss = F.smooth_l1_loss(depth_pred, depth_gt, reduction='none', beta=self.beta)
        
        elif self.loss_type == 'log':
            # Log depth loss (scale-invariant)
            log_pred = torch.log(depth_pred + self.log_eps)
            log_gt = torch.log(depth_gt + self.log_eps)
            loss = F.l1_loss(log_pred, log_gt, reduction='none')
        
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Apply per-pixel weight if provided
        if weight is not None:
            loss = loss * weight
        
        return self.loss_weight * loss.mean()