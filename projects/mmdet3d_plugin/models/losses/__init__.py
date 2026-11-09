# projects/mmdet3d_plugin/models/losses/__init__.py

from .cross_entropy_loss import CrossEntropyLoss
from .focal_loss import CustomFocalLoss
from .distillation_loss import (
    DistillationLoss,
    PKDLoss,
    AttentionLoss,
    CombinedDistillationLoss
)
from .ufm_depth_loss import (
    UFMDepthDistillationLoss
)
__all__ = [
    'CrossEntropyLoss', 
    'CustomFocalLoss', 
    'DistillationLoss',
    'PKDLoss',
    'AttentionLoss',
    'CombinedDistillationLoss',
    'UFMDepthDistillationLoss'
]