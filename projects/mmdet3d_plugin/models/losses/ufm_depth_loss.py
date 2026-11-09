import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import LOSSES


@LOSSES.register_module()
class UFMDepthDistillationLoss(nn.Module):
    """
    Compare FlashOcc's depth bins with UFM's triangulated depth.
    
    FlashOcc has: (B*6, 88, 16, 44) raw logits over 88 depth bins
    UFM gives us: (B*6, 16, 44) depth in meters (sparse, from triangulation)
    
    We convert UFM meters → which bin → CrossEntropy
    """
    
    def __init__(
        self,
        depth_min=1.0,    # minimum depth = 1 meter
        depth_max=45.0,   # maximum depth = 45 meters
        num_bins=88,      # 88 bins (1m to 45m, 0.5m each)
        loss_weight=1.0,
        min_valid_pixels=10,  # skip if UFM depth too sparse
        # ── KL Gaussian mode (off by default → backward compatible) ──────
        use_kl_gaussian=False,  # True → soft Gaussian target instead of hard CE
        kl_sigma_bins=2.0,      # Gaussian std in bin units (2 bins = 1m at 0.5m/bin)
    ):
        super(UFMDepthDistillationLoss, self).__init__()

        self.depth_min = depth_min
        self.depth_max = depth_max
        self.num_bins = num_bins
        self.loss_weight = loss_weight
        self.min_valid_pixels = min_valid_pixels
        self.use_kl_gaussian = use_kl_gaussian
        self.kl_sigma_bins = kl_sigma_bins

        # bin_size = (45 - 1) / 88 = 0.5 meters per bin
        self.bin_size = (depth_max - depth_min) / num_bins
        # bin_size = 0.5
    
    def forward(self, depth_logits, depth_gt_meters, valid_mask):
        """
        Args:
            depth_logits:    (B*6, 88, 16, 44) ← FlashOcc raw logits from depth_net
            depth_gt_meters: (B*6, 16, 44) ← UFM depth in meters (float)
            valid_mask:      (B*6, 16, 44) ← True where UFM has valid depth (bool)
        Returns:
            loss: scalar tensor
        """
        
        # ── Step 1: Check shapes ─────────────────────────────────────────
        # depth_logits:    (B*6, 88, 16, 44)
        # depth_gt_meters: (B*6, 16, 44)
        # valid_mask:      (B*6, 16, 44)
        
        device = depth_logits.device
        
        # move GT to same GPU as model
        depth_gt_meters = depth_gt_meters.float().to(device)
        # (B*6, 16, 44) floats, e.g. values like 3.2, 15.7, 0.0 meters
        
        valid_mask = valid_mask.bool().to(device)
        # (B*6, 16, 44) True/False
        # True = UFM successfully triangulated depth here
        # False = no depth available (sky, moving objects, textureless areas)
        
        # ── Step 2: Check if we have enough valid pixels ─────────────────
        num_valid = valid_mask.sum().item()
        # count how many pixels have valid UFM depth
        # e.g. might be 5000 out of 6*16*44 = 4224 total pixels
        
        if num_valid < self.min_valid_pixels:
            # too few valid pixels, loss would be meaningless
            # return zero loss (won't affect training)
            print(f"⚠️ Only {num_valid} valid depth pixels, skipping loss")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # ── Step 3: Convert meters → bin index ───────────────────────────
        # Example: depth = 3.2 meters
        #   bin_size = 0.5 meters
        #   bin_index = (3.2 - 1.0) / 0.5 = 4.4 → floor → bin 4
        #   bin 4 covers range [1.0 + 4*0.5, 1.0 + 5*0.5] = [3.0, 3.5] meters
        
        bin_indices = ((depth_gt_meters - self.depth_min) / self.bin_size).long()
        # (B*6, 16, 44) with integer values
        # e.g. pixel with 3.2m depth → value 4
        # e.g. pixel with 15.0m depth → value 28
        # e.g. pixel with 1.0m depth → value 0
        # e.g. pixel with 44.9m depth → value 87
        
        bin_indices = bin_indices.clamp(0, self.num_bins - 1)
        # clamp to [0, 87] to avoid out of bounds
        # any depth > 45m gets bin 87, any depth < 1m gets bin 0

        # ── Step 4a: KL Gaussian mode ─────────────────────────────────────
        if self.use_kl_gaussian:
            # Build a soft Gaussian target distribution centred at GT bin.
            # bin_centers shape broadcast: (1, D, 1, 1)
            D = self.num_bins
            bin_range = torch.arange(D, device=device, dtype=torch.float32)
            # bin_indices: (B*6, fH, fW) → (B*6, 1, fH, fW) for broadcasting
            mu = bin_indices.float().unsqueeze(1).clamp(0, D - 1)  # (B*6, 1, fH, fW)
            sigma = self.kl_sigma_bins
            # Unnormalised Gaussian: exp(-0.5 * ((k - mu) / sigma)^2)
            gauss = torch.exp(
                -0.5 * ((bin_range.view(1, D, 1, 1) - mu) / sigma) ** 2
            )  # (B*6, D, fH, fW)
            # Normalise to a proper probability distribution over bins
            target_dist = gauss / (gauss.sum(dim=1, keepdim=True) + 1e-8)
            # (B*6, D, fH, fW)

            # KL(target || pred) = sum target * log(target / pred)
            # = sum target * (log target - log pred)
            log_pred = F.log_softmax(depth_logits, dim=1)   # (B*6, D, fH, fW)
            kl = (target_dist * (target_dist.clamp(min=1e-8).log() - log_pred)).sum(dim=1)
            # (B*6, fH, fW)

            # Only average over valid pixels
            valid_float = valid_mask.float()
            loss = (kl * valid_float).sum() / valid_float.sum().clamp(min=1.0)
            return self.loss_weight * loss

        # ── Step 4b: Original hard cross-entropy mode ────────────────────
        # Mark invalid pixels as -1
        # CrossEntropy will IGNORE pixels with target=-1
        bin_indices[~valid_mask] = -1
        # (B*6, 16, 44)
        # valid pixels: values 0-87 (which bin the depth falls in)
        # invalid pixels: value -1 (will be ignored in loss)

        # ── Step 4: Compute CrossEntropy loss ────────────────────────────
        # F.cross_entropy expects:
        #   input:  (N, C, H, W) = (B*6, 88, 16, 44) ← logits (NOT softmax!)
        #   target: (N, H, W)    = (B*6, 16, 44) ← class indices 0-87, or -1
        #   ignore_index=-1      ← skip invalid pixels automatically
        
        loss = F.cross_entropy(
            depth_logits,   # (B*6, 88, 16, 44) ← RAW logits from depth_net
            bin_indices,    # (B*6, 16, 44) ← which bin each pixel should predict
            ignore_index=-1,  # skip pixels where UFM has no depth
            reduction='mean'  # average over all valid pixels
        )
        # loss is a single number, e.g. 2.34
        # lower = FlashOcc's depth bins match UFM's depth
        # higher = mismatch
        
        return self.loss_weight * loss