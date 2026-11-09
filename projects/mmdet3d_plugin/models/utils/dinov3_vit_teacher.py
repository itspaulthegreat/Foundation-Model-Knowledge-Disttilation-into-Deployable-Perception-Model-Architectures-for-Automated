"""
Frozen DINOv3 ViT teacher for on-the-fly feature distillation.

This is the Vision-Transformer counterpart of `convnext_teacher.ConvNextTeacher`.
Where the ConvNeXt teacher returns a conv stage feature map, this teacher runs a
DINOv3 ViT (e.g. `facebook/dinov3-vitl16-pretrain-lvd1689m`) on the batch and
reshapes its patch tokens back into a spatial NCHW feature map so it can reuse the
exact same distillation / alignment / loss path in `bevdet_occ.py`.

Interface (identical to ConvNextTeacher):
    teacher = DinoV3ViTTeacher(model_name=..., local_model_path=...)
    feat = teacher(imgs_flashocc_norm)   # (B*N, C, H/patch, W/patch), float, no_grad

For a 256x704 input and patch=16 the output is 16x44 @ hidden_size channels
(1024 for ViT-L/16, 768 for ViT-B/16, 384 for ViT-S/16), which lines up 1:1 with
the ResNet-50 layer3 student feature (1024ch @ 16x44).

Loading is HuggingFace-only here (no from-scratch fallback like the ConvNeXt
loader): DINOv3 ViT support requires a transformers version that registers the
`dinov3_vit` model type, or `trust_remote_code=True` against a snapshot that ships
its own modelling code. See the config header for the snapshot download command.
"""

import torch
import torch.nn as nn


class DinoV3ViTTeacher(nn.Module):
    """Frozen DINOv3 ViT teacher producing spatial patch-token feature maps."""

    def __init__(
        self,
        model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        local_model_path=None,
        patch_size=16,
        trust_remote_code=False,
        flashocc_mean=None,
        flashocc_std=None,
        teacher_mean=None,
        teacher_std=None,
    ):
        super().__init__()

        self.model_name = model_name
        self.patch_size = int(patch_size)

        model_source = local_model_path if local_model_path else model_name
        print(f'[DinoV3ViTTeacher] Loading model from: {model_source}')
        self.teacher = self._load_teacher(model_source, trust_remote_code)

        # Infer patch size / hidden size from config when available.
        self.hidden_size = None
        cfg = getattr(self.teacher, 'config', None)
        if cfg is not None:
            cfg_patch = getattr(cfg, 'patch_size', None)
            if isinstance(cfg_patch, int) and cfg_patch > 0:
                self.patch_size = cfg_patch
            hs = getattr(cfg, 'hidden_size', None)
            if isinstance(hs, int) and hs > 0:
                self.hidden_size = hs

        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        # FlashOcc images arrive ImageNet-normalised with these stats (in 0..255
        # space, see PrepareImageInputs). We undo that, then re-normalise with the
        # teacher's expected stats — identical convention to ConvNextTeacher.
        fc_mean = flashocc_mean or [123.675, 116.28, 103.53]
        fc_std = flashocc_std or [58.395, 57.12, 57.375]
        t_mean = teacher_mean or [0.485, 0.456, 0.406]
        t_std = teacher_std or [0.229, 0.224, 0.225]

        self.register_buffer(
            'fc_mean', torch.tensor(fc_mean, dtype=torch.float32).view(1, 3, 1, 1) / 255.0
        )
        self.register_buffer(
            'fc_std', torch.tensor(fc_std, dtype=torch.float32).view(1, 3, 1, 1) / 255.0
        )
        self.register_buffer('t_mean', torch.tensor(t_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('t_std', torch.tensor(t_std, dtype=torch.float32).view(1, 3, 1, 1))

        print(
            f'[DinoV3ViTTeacher] Ready. patch={self.patch_size} '
            f'hidden={self.hidden_size if self.hidden_size is not None else "?"} '
            f'[on-the-fly, frozen]'
        )

    def _load_teacher(self, model_source, trust_remote_code):
        from transformers import AutoModel

        try:
            return AutoModel.from_pretrained(
                model_source, trust_remote_code=trust_remote_code
            )
        except Exception as e:
            raise RuntimeError(
                '[DinoV3ViTTeacher] Failed to load DINOv3 ViT via AutoModel. '
                'Ensure your transformers version registers the dinov3 ViT model '
                'type, or pass a local snapshot with trust_remote_code=True. '
                f'Source: {model_source}. Original error: {type(e).__name__}: {e}'
            )

    @torch.no_grad()
    def forward(self, imgs_flashocc_norm):
        """imgs_flashocc_norm: (B*N, 3, H, W) -> (B*N, C, H/patch, W/patch) float."""
        # FlashOcc-norm -> [0,1] -> teacher-norm
        img_01 = imgs_flashocc_norm.float() * self.fc_std + self.fc_mean
        pixel_values = (img_01 - self.t_mean) / self.t_std

        B, _, H, W = pixel_values.shape
        Hp = H // self.patch_size
        Wp = W // self.patch_size
        n_patches = Hp * Wp

        self.teacher.eval()
        outputs = self.teacher(pixel_values=pixel_values)

        tokens = getattr(outputs, 'last_hidden_state', None)
        if tokens is None and isinstance(outputs, (tuple, list)):
            tokens = outputs[0]
        if tokens is None:
            raise RuntimeError(
                '[DinoV3ViTTeacher] Model output has no last_hidden_state; '
                f'got type {type(outputs)}'
            )

        # tokens: (B, num_prefix + n_patches, C). Prefix = CLS + register tokens.
        # Take the LAST n_patches tokens — robust to however many prefix tokens
        # the model uses (DINOv3 adds CLS + 4 register tokens).
        if tokens.dim() != 3:
            raise RuntimeError(
                f'[DinoV3ViTTeacher] Expected 3D token tensor, got {tuple(tokens.shape)}'
            )
        if tokens.shape[1] < n_patches:
            raise RuntimeError(
                f'[DinoV3ViTTeacher] Token count {tokens.shape[1]} < expected patches '
                f'{n_patches} (Hp={Hp}, Wp={Wp}). Check patch_size / input size.'
            )

        patch_tokens = tokens[:, -n_patches:, :]            # (B, n_patches, C)
        C = patch_tokens.shape[-1]
        feat = patch_tokens.reshape(B, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()
        return feat.float()
