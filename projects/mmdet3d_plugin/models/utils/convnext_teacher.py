"""
Frozen ConvNeXt teacher for on-the-fly feature distillation.

Supports two loading paths:
1) Standard HuggingFace AutoModel path for environments where
   `model_type=dinov3_convnext` is registered in transformers.
2) Local DINOv3 compatibility path that loads `model.safetensors` from a
   downloaded snapshot directory on older transformers versions.
"""

import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn


class _DINOv3LayerNorm(nn.LayerNorm):
    """LayerNorm supporting channels_last and channels_first tensors."""

    def __init__(self, normalized_shape, eps=1e-6, data_format='channels_last'):
        super().__init__(normalized_shape, eps=eps)
        self.data_format = data_format

    def forward(self, x):
        if self.data_format == 'channels_last':
            return super().forward(x)
        # channels_first: normalize channel dim for NCHW
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _DINOv3Block(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.layer_norm = _DINOv3LayerNorm(dim, eps=1e-6, data_format='channels_last')
        self.pointwise_conv1 = nn.Linear(dim, 4 * dim)
        self.activation = nn.GELU()
        self.pointwise_conv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * layer_scale_init_value)

    def forward(self, x):
        residual = x
        x = self.depthwise_conv(x)  # NCHW
        x = x.permute(0, 2, 3, 1).contiguous()  # NHWC
        x = self.layer_norm(x)
        x = self.pointwise_conv1(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2).contiguous()  # NCHW
        return residual + x


class _DINOv3Stage(nn.Module):
    def __init__(self, in_ch, out_ch, depth, layer_scale_init_value=1e-6, stage_idx=0):
        super().__init__()
        if stage_idx == 0:
            self.downsample_layers = nn.ModuleList([
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=4),
                _DINOv3LayerNorm(out_ch, eps=1e-6, data_format='channels_first'),
            ])
        else:
            self.downsample_layers = nn.ModuleList([
                _DINOv3LayerNorm(in_ch, eps=1e-6, data_format='channels_first'),
                nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2),
            ])

        self.layers = nn.ModuleList([
            _DINOv3Block(out_ch, layer_scale_init_value=layer_scale_init_value)
            for _ in range(depth)
        ])

    def forward(self, x):
        x = self.downsample_layers[0](x)
        x = self.downsample_layers[1](x)
        for blk in self.layers:
            x = blk(x)
        return x


class _LocalDINOv3ConvNext(nn.Module):
    """Minimal DINOv3 ConvNeXt implementation for old transformers environments."""

    def __init__(self, hidden_sizes, depths, layer_scale_init_value=1e-6):
        super().__init__()
        self.stages = nn.ModuleList()
        in_ch = 3
        for i, (out_ch, depth) in enumerate(zip(hidden_sizes, depths)):
            self.stages.append(
                _DINOv3Stage(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    depth=depth,
                    layer_scale_init_value=layer_scale_init_value,
                    stage_idx=i,
                )
            )
            in_ch = out_ch
        self.layer_norm = nn.LayerNorm(hidden_sizes[-1], eps=1e-6)

    def forward(self, pixel_values=None, output_hidden_states=False):
        if pixel_values is None:
            raise ValueError('pixel_values is required')

        x = pixel_values
        hidden_states = [x] if output_hidden_states else None
        for stage in self.stages:
            x = stage(x)
            if output_hidden_states:
                hidden_states.append(x)

        # Pool from final stage after channels-last norm (for compatibility only).
        pooled = x.mean(dim=(-2, -1))
        pooled = self.layer_norm(pooled)

        return SimpleNamespace(
            last_hidden_state=x,
            hidden_states=tuple(hidden_states) if hidden_states is not None else None,
            pooler_output=pooled,
        )


class ConvNextTeacher(nn.Module):
    """Frozen ConvNeXt teacher for on-the-fly feature distillation."""

    DEFAULT_STAGE_CHANNELS = {0: 96, 1: 192, 2: 384, 3: 768}

    def __init__(
        self,
        model_name='facebook/dinov3-convnext-small-pretrain-lvd1689m',
        extract_stage=2,
        local_model_path=None,
        flashocc_mean=None,
        flashocc_std=None,
        teacher_mean=None,
        teacher_std=None,
    ):
        super().__init__()

        self.model_name = model_name
        self.extract_stage = extract_stage

        model_source = local_model_path if local_model_path else model_name
        print(f'[ConvNextTeacher] Loading model from: {model_source}')
        self.teacher = self._load_teacher(model_source)

        self.stage_channels = dict(self.DEFAULT_STAGE_CHANNELS)
        self._try_infer_stage_channels()

        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        self._feat_buffer = [None]
        self._hook = None
        self._hook_path = None
        self._register_hook()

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

        exp_ch = self.stage_channels.get(extract_stage, '?')
        print(f'[ConvNextTeacher] Ready. Stage {extract_stage} -> ~{exp_ch}ch feature maps.')

    def _load_teacher(self, model_source):
        """
        Load teacher with a robust strategy:
        1) AutoModel.from_pretrained
        2) Local DINOv3 safetensors compatibility loader
        """
        try:
            from transformers import AutoModel

            return AutoModel.from_pretrained(model_source)
        except Exception as e:
            if not os.path.isdir(model_source):
                raise RuntimeError(
                    '[ConvNextTeacher] AutoModel load failed and no local snapshot directory was provided. '
                    f'Original error: {type(e).__name__}: {e}'
                )
            return self._load_local_dinov3_snapshot(model_source, original_error=e)

    def _load_local_dinov3_snapshot(self, model_dir, original_error):
        config_path = os.path.join(model_dir, 'config.json')
        weights_path = os.path.join(model_dir, 'model.safetensors')

        if not os.path.exists(config_path) or not os.path.exists(weights_path):
            raise RuntimeError(
                '[ConvNextTeacher] Local snapshot must contain config.json and model.safetensors. '
                f'Path: {model_dir}. AutoModel error: {type(original_error).__name__}: {original_error}'
            )

        with open(config_path, 'r') as f:
            cfg = json.load(f)

        model_type = cfg.get('model_type', '')
        if model_type != 'dinov3_convnext':
            raise RuntimeError(
                '[ConvNextTeacher] Local fallback only supports model_type=dinov3_convnext. '
                f'Found: {model_type}. AutoModel error: {type(original_error).__name__}: {original_error}'
            )

        hidden_sizes = cfg.get('hidden_sizes', [96, 192, 384, 768])
        depths = cfg.get('depths', [3, 3, 27, 3])
        layer_scale_init_value = cfg.get('layer_scale_init_value', 1e-6)

        self.stage_channels = {i: int(ch) for i, ch in enumerate(hidden_sizes)}

        teacher = _LocalDINOv3ConvNext(
            hidden_sizes=hidden_sizes,
            depths=depths,
            layer_scale_init_value=layer_scale_init_value,
        )

        from safetensors.torch import load_file

        state_dict = load_file(weights_path)
        missing, unexpected = teacher.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                '[ConvNextTeacher] Local DINOv3 load mismatch. '
                f'missing={len(missing)}, unexpected={len(unexpected)}. '
                f'First missing: {missing[:5]}, first unexpected: {unexpected[:5]}'
            )

        print(
            '[ConvNextTeacher] Loaded local DINOv3 ConvNeXt snapshot via compatibility loader '
            f'({model_dir}).'
        )
        return teacher

    def _try_infer_stage_channels(self):
        cfg = getattr(self.teacher, 'config', None)
        if cfg is None:
            return

        hidden_sizes = getattr(cfg, 'hidden_sizes', None)
        if hidden_sizes is None:
            hidden_sizes = getattr(cfg, 'hidden_size', None)

        if isinstance(hidden_sizes, (list, tuple)) and len(hidden_sizes) >= 4:
            self.stage_channels = {i: int(ch) for i, ch in enumerate(hidden_sizes[:4])}

    def _register_hook(self):
        stage = None
        tried = []

        for path_fn, desc in [
            (lambda m: m.encoder.stages[self.extract_stage], f'encoder.stages[{self.extract_stage}]'),
            (lambda m: m.convnext.encoder.stages[self.extract_stage], f'convnext.encoder.stages[{self.extract_stage}]'),
            (lambda m: m.model.encoder.stages[self.extract_stage], f'model.encoder.stages[{self.extract_stage}]'),
            (lambda m: m.stages[self.extract_stage], f'stages[{self.extract_stage}]'),
        ]:
            tried.append(desc)
            try:
                stage = path_fn(self.teacher)
                self._hook_path = desc
                break
            except Exception:
                continue

        if stage is None:
            print(
                f'[ConvNextTeacher] WARNING: Could not locate stage {self.extract_stage} at any of: {tried}. '
                'Will use hidden_states fallback.'
            )
            return

        def _hook_fn(module, inp, out):
            feat = out if isinstance(out, torch.Tensor) else out[0]
            self._feat_buffer[0] = feat

        self._hook = stage.register_forward_hook(_hook_fn)
        print(f'[ConvNextTeacher] Hook registered on: teacher.{self._hook_path} ({type(stage).__name__})')

    @torch.no_grad()
    def forward(self, imgs_flashocc_norm):
        self._feat_buffer[0] = None

        img_01 = imgs_flashocc_norm.float() * self.fc_std + self.fc_mean
        pixel_values = (img_01 - self.t_mean) / self.t_std

        self.teacher.eval()
        self.teacher(pixel_values=pixel_values)

        feat = self._feat_buffer[0]
        if feat is None:
            outputs = self.teacher(pixel_values=pixel_values, output_hidden_states=True)
            hs = getattr(outputs, 'hidden_states', None)
            if hs and len(hs) > self.extract_stage + 1:
                feat = hs[self.extract_stage + 1]
            else:
                feat = outputs.last_hidden_state
            if feat is None:
                raise RuntimeError(
                    f'[ConvNextTeacher] No features captured for stage {self.extract_stage}. '
                    f'Hook path: {self._hook_path}'
                )

        if feat.dim() == 4:
            exp_ch = self.stage_channels.get(self.extract_stage, None)
            # Prefer channel-count based disambiguation over shape heuristics.
            if exp_ch is not None and feat.shape[1] != exp_ch and feat.shape[-1] == exp_ch:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            elif exp_ch is None and feat.shape[-1] > feat.shape[1]:
                feat = feat.permute(0, 3, 1, 2).contiguous()

        return feat.float()

    @torch.no_grad()
    def forward_stage(self, imgs_flashocc_norm, stage=2):
        if stage < 0 or stage > 3:
            raise ValueError(f'[ConvNextTeacher] stage must be 0..3, got {stage}')

        img_01 = imgs_flashocc_norm.float() * self.fc_std + self.fc_mean
        pixel_values = (img_01 - self.t_mean) / self.t_std

        self.teacher.eval()
        outputs = self.teacher(pixel_values=pixel_values, output_hidden_states=True)
        hs = getattr(outputs, 'hidden_states', None)
        if hs is None or len(hs) <= stage + 1:
            raise RuntimeError(
                f'[ConvNextTeacher] hidden_states unavailable for stage {stage}. '
                f'Got len={0 if hs is None else len(hs)}'
            )

        feat = hs[stage + 1]
        if feat.dim() == 4:
            exp_ch = self.stage_channels.get(stage, None)
            if exp_ch is not None and feat.shape[1] != exp_ch and feat.shape[-1] == exp_ch:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            elif exp_ch is None and feat.shape[-1] > feat.shape[1]:
                feat = feat.permute(0, 3, 1, 2).contiguous()
        return feat.float()

    def __del__(self):
        if self._hook is not None:
            try:
                self._hook.remove()
            except Exception:
                pass
