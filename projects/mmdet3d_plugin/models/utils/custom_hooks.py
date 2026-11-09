# projects/mmdet3d_plugin/models/utils/custom_hooks.py

from mmcv.runner.hooks import HOOKS, LoggerHook
import numpy as np
import torch


@HOOKS.register_module()
class OccupancyLoggerHook(LoggerHook):
    
    def get_priority(self, priority='NORMAL'):
        """
        Override priority to run BEFORE TensorboardLoggerHook.
        
        Priority order (higher runs first):
        - HIGHEST (0)
        - VERY_HIGH (10)
        - HIGH (30)
        - ABOVE_NORMAL (40)
        - NORMAL (50)  ← OccupancyLoggerHook (this hook)
        - BELOW_NORMAL (60)
        - LOW (70)
        - VERY_LOW (90)  ← TensorboardLoggerHook
        - LOWEST (100)
        """
        return 'NORMAL'  # Runs before VERY_LOW (TensorBoard)
    
    def log(self, runner):
        """Convert array-valued metrics to scalar mIoU before logging."""
        
        # ✅ Fix any array-valued metrics in the log buffer
        for key in list(runner.log_buffer.output.keys()):
            if 'mIoU' in key or 'IoU' in key:
                value = runner.log_buffer.output[key]
                
                # Handle different array types
                if isinstance(value, (list, tuple)):
                    # Python list/tuple
                    valid = [float(v) for v in value if not (isinstance(v, float) and np.isnan(v))]
                    runner.log_buffer.output[key] = float(np.mean(valid)) if valid else 0.0
                
                elif isinstance(value, np.ndarray):
                    # NumPy array
                    valid = value[~np.isnan(value)]
                    runner.log_buffer.output[key] = float(valid.mean()) if len(valid) > 0 else 0.0
                
                elif isinstance(value, torch.Tensor):
                    # PyTorch tensor
                    arr = value.cpu().numpy()
                    valid = arr[~np.isnan(arr)]
                    runner.log_buffer.output[key] = float(valid.mean()) if len(valid) > 0 else 0.0
        
        # ✅ Now call parent log() - TensorBoard will see scalar values
        super().log(runner)


# ═══════════════════════════════════════════════════════════════════
#  Feature-map visualization hook
# ═══════════════════════════════════════════════════════════════════
from mmcv.runner.hooks import Hook

# Pillow 10 removed PIL.Image.ANTIALIAS; shim it so older torchvision /
# tensorboardX code paths don't crash.
try:
    import PIL.Image as _PILImage
    if not hasattr(_PILImage, 'ANTIALIAS'):
        _PILImage.ANTIALIAS = _PILImage.Resampling.LANCZOS
except Exception:
    pass


# Precomputed 8-stop viridis lookup table (R, G, B in [0,1])
_VIRIDIS_STOPS = torch.tensor([
    [0.267004, 0.004874, 0.329415],
    [0.282623, 0.140926, 0.457517],
    [0.253935, 0.265254, 0.529983],
    [0.206756, 0.371758, 0.553117],
    [0.163625, 0.471133, 0.558148],
    [0.127568, 0.566949, 0.550556],
    [0.134692, 0.658636, 0.517649],
    [0.266941, 0.748751, 0.440573],
    [0.477504, 0.821444, 0.318195],
    [0.741388, 0.873449, 0.149561],
    [0.993248, 0.906157, 0.143936],
], dtype=torch.float32)


def _apply_viridis(x01):
    """x01: (N,H,W) in [0,1] -> (N,3,H,W). Pure torch, no PIL/matplotlib."""
    x = x01.clamp(0.0, 1.0)
    stops = _VIRIDIS_STOPS  # (S,3)
    S = stops.shape[0]
    # map x in [0,1] to index range [0, S-1]
    idx_f = x * (S - 1)
    idx_lo = idx_f.floor().long().clamp(0, S - 1)
    idx_hi = (idx_lo + 1).clamp(0, S - 1)
    frac = (idx_f - idx_lo.float()).unsqueeze(-1)  # (N,H,W,1)
    lo = stops[idx_lo]  # (N,H,W,3)
    hi = stops[idx_hi]
    rgb = lo + (hi - lo) * frac  # (N,H,W,3)
    return rgb.permute(0, 3, 1, 2).contiguous()  # (N,3,H,W)


@HOOKS.register_module()
class FeatureMapVisHook(Hook):
    """
    Log student (ResNet) vs teacher (DINOv2) aligned feature maps to TensorBoard.

    Three visualization modes are produced each logging epoch:

    1. L2-norm activation heatmap (channel-reduced magnitude) — "where the
       network is excited".
    2. **Cosine-similarity / self-attention map** for a set of query pixels
       — the canonical DINOv2 "click a pixel, see semantic matches" view.
       Cosine similarity between a chosen query pixel's feature vector and
       every other pixel's feature vector is computed per camera.
    3. PCA-RGB (top-3 principal components → RGB) — keeps structure better
       than L2-norm and lets you eyeball whether student and teacher share
       a similar part decomposition.

    Zero training impact: purely a read-only snapshot captured once per epoch.

    Args:
        reduction (str): 'l2' (default) or 'mean' for the magnitude heatmap.
        interval_epochs (int): log every N epochs.
        max_cams (int): number of cameras to visualize.
        query_points (list[tuple[float,float]] | None): relative (y, x) in
            [0, 1] for cosine-similarity query pixels. Default: a few points
            spread across the image.
    """

    DEFAULT_QUERIES = [
        (0.5, 0.5),   # center
        (0.3, 0.3),   # upper-left-is
        (0.7, 0.7),   # lower-right-ish
        (0.3, 0.7),
        (0.7, 0.3),
    ]

    def __init__(self, reduction='l2', interval_epochs=1, max_cams=6,
                 query_points=None, zoom_factor=8):
        assert reduction in ('l2', 'mean')
        self.reduction = reduction
        self.interval_epochs = int(interval_epochs)
        self.max_cams = int(max_cams)
        self.query_points = query_points or list(self.DEFAULT_QUERIES)
        self.zoom_factor = max(1, int(zoom_factor))
        self._writer = None
        self._last_logged_epoch = -1  # guard against multiple logs per epoch
        self._frozen_ref = None        # fixed reference scene captured at epoch 0

    # ---- helpers ----------------------------------------------------
    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, 'module') else model

    def _get_writer(self, runner):
        if self._writer is not None:
            return self._writer
        for h in runner.hooks:
            if h.__class__.__name__ == 'TensorboardLoggerHook':
                self._writer = getattr(h, 'writer', None)
                if self._writer is not None:
                    return self._writer
        return None

    @staticmethod
    def _reduce(feat, reduction):
        if reduction == 'l2':
            return feat.norm(dim=1)
        return feat.mean(dim=1)

    @staticmethod
    def _norm01(x):
        x = x.clone().float()
        N = x.shape[0]
        flat = x.view(N, -1)
        mn = flat.min(dim=1).values.view(N, 1, 1)
        mx = flat.max(dim=1).values.view(N, 1, 1)
        return (x - mn) / (mx - mn + 1e-6)

    @staticmethod
    def _tile_row(imgs, pad=2):
        """imgs: (N,3,H,W) -> (3, H, N*W + (N-1)*pad) with white padding."""
        if imgs.numel() == 0:
            return imgs
        N, C, H, W = imgs.shape
        if N == 1:
            return imgs[0]
        pad_strip = torch.ones(C, H, pad, dtype=imgs.dtype)
        pieces = []
        for i in range(N):
            pieces.append(imgs[i])
            if i != N - 1:
                pieces.append(pad_strip)
        return torch.cat(pieces, dim=-1)

    @staticmethod
    def _cosine_similarity_map(feat, qy, qx):
        """
        feat: (N, C, H, W). Returns (N, H, W) cosine similarity between the
        feature at (qy, qx) and every other spatial location.
        """
        N, C, H, W = feat.shape
        qy = max(0, min(H - 1, int(qy)))
        qx = max(0, min(W - 1, int(qx)))
        f = feat.float()
        f_norm = torch.nn.functional.normalize(f, p=2, dim=1)  # (N,C,H,W)
        q = f_norm[:, :, qy, qx].unsqueeze(-1).unsqueeze(-1)   # (N,C,1,1)
        sim = (f_norm * q).sum(dim=1)                          # (N,H,W) in [-1,1]
        return sim

    @staticmethod
    def _pca_rgb(feat):
        """
        feat: (N, C, H, W) -> (N, 3, H, W) using per-image top-3 PCA of
        channel features, rescaled to [0,1]. Pure torch.
        """
        out = []
        for i in range(feat.shape[0]):
            x = feat[i].float()                 # (C,H,W)
            C, H, W = x.shape
            flat = x.reshape(C, -1)             # (C, HW)
            flat = flat - flat.mean(dim=1, keepdim=True)
            # (HW, C)
            m = flat.t()
            try:
                U, S, V = torch.pca_lowrank(m, q=3, center=False, niter=2)
                proj = m @ V                    # (HW, 3)
            except Exception:
                proj = m[:, :3]
            proj = proj.t().reshape(3, H, W)
            # normalize each channel to [0,1]
            for c in range(3):
                ch = proj[c]
                mn, mx = ch.min(), ch.max()
                proj[c] = (ch - mn) / (mx - mn + 1e-6)
            out.append(proj)
        return torch.stack(out, dim=0)

    @staticmethod
    def _mark_query(img_chw, qy, qx, radius=2):
        """Draw a red crosshair on a CHW image (in place) at (qy, qx)."""
        _, H, W = img_chw.shape
        qy = max(0, min(H - 1, int(qy)))
        qx = max(0, min(W - 1, int(qx)))
        y0, y1 = max(0, qy - radius), min(H, qy + radius + 1)
        x0, x1 = max(0, qx - radius), min(W, qx + radius + 1)
        img_chw[0, y0:y1, x0:x1] = 1.0
        img_chw[1, y0:y1, x0:x1] = 0.0
        img_chw[2, y0:y1, x0:x1] = 0.0
        return img_chw

    @staticmethod
    def _zoom_chw(img_chw, scale):
        """Nearest-neighbor zoom for CHW image tensors."""
        if scale <= 1:
            return img_chw
        return torch.nn.functional.interpolate(
            img_chw.unsqueeze(0),
            scale_factor=scale,
            mode='nearest').squeeze(0)

    # ---- lifecycle --------------------------------------------------
    def _populate_vis_from_frozen(self, model):
        """
        Re-run the student backbone on the frozen epoch-0 scene with current
        model weights, then populate model._vis_cache.  Teacher and raw_imgs
        are always taken from _frozen_ref, so the reference scene never changes.
        """
        try:
            ref = self._frozen_ref
            device = next(model.parameters()).device

            # Move frozen img_inputs list back to GPU
            img_inputs = [
                t.to(device) if isinstance(t, torch.Tensor) else t
                for t in ref['img_inputs_cpu']
            ]
            # Move frozen DINOv2 features back to GPU
            dinov2_feats = {
                k: v.to(device) for k, v in ref['dinov2_feats_cpu'].items()
            }
            cam_names = ref['cam_names_list']
            # Minimal img_metas with only what extract_feat/align needs
            img_metas = [{'cam_names': cam_names, 'dinov2_available': True}]

            with torch.no_grad():
                _, _, _, intermediate_feats, _, _ = model.extract_feat(
                    None, img_inputs=img_inputs, img_metas=img_metas,
                    return_intermediate=True, return_depth_features=False
                )
                if intermediate_feats is None:
                    return
                # Temporarily enable capture so align_features stores vis cache
                model._capture_vis = True
                model._vis_cache = None
                model.align_features_for_distillation(
                    intermediate_feats, dinov2_feats, cam_names
                )
                # _capture_vis is set False inside align_features

            # Override teacher and raw_imgs with frozen reference
            if model._vis_cache is not None:
                model._vis_cache['teacher'] = ref['teacher']
                model._vis_cache['raw_imgs'] = ref.get('raw_imgs')
                model._vis_cache['cams'] = list(cam_names)
        except Exception as e:
            model._capture_vis = False
            model._vis_cache = None

    def _populate_vis_from_frozen_convnext(self, model):
        """
        Re-run the student backbone AND ConvNeXt teacher on the frozen epoch-0
        scene with current student weights.  Teacher is re-run each epoch so
        its output always corresponds to the frozen images (teacher weights are
        always frozen; student weights evolve).
        """
        try:
            ref = self._frozen_ref
            device = next(model.parameters()).device

            img_inputs = [
                t.to(device) if isinstance(t, torch.Tensor) else t
                for t in ref['img_inputs_cpu']
            ]
            cam_names = ref['cam_names_list']
            img_metas = [{'cam_names': cam_names}]

            with torch.no_grad():
                _, _, _, intermediate_feats, _, _ = model.extract_feat(
                    None, img_inputs=img_inputs, img_metas=img_metas,
                    return_intermediate=True, return_depth_features=False
                )
                if intermediate_feats is None:
                    return

                imgs = img_inputs[0]            # (B, N, 3, H, W)
                B_c, N_c = imgs.shape[:2]
                imgs_flat = imgs.view(B_c * N_c, *imgs.shape[2:])

                teacher_feat = model.convnext_teacher(imgs_flat)

                student_aligned_c, teacher_aligned_c = \
                    model._align_stacked_for_distillation(intermediate_feats, teacher_feat)

                N_vis = len(cam_names) if cam_names else N_c
                vis_student = student_aligned_c
                vis_teacher = teacher_aligned_c

                # Optional: use a higher-res stage for TB visualisation
                vis_stage = ref.get('convnext_vis_stage_for_tb')
                if vis_stage is not None:
                    stage_tb = int(vis_stage)
                    if stage_tb != int(getattr(model.convnext_teacher, 'extract_stage', 2)):
                        vis_teacher = model.convnext_teacher.forward_stage(
                            imgs_flat, stage=stage_tb)
                        if ref.get('normalize_in_alignment', True):
                            vis_teacher = torch.nn.functional.normalize(
                                vis_teacher, p=2, dim=1)
                        if vis_student.shape[1] != vis_teacher.shape[1]:
                            if vis_student.shape[1] > vis_teacher.shape[1]:
                                vis_student = vis_student[:, :vis_teacher.shape[1]]
                            else:
                                rep = (vis_teacher.shape[1] + vis_student.shape[1] - 1) \
                                      // vis_student.shape[1]
                                vis_student = vis_student.repeat(1, rep, 1, 1)[
                                    :, :vis_teacher.shape[1]]
                        if vis_student.shape[-2:] != vis_teacher.shape[-2:]:
                            vis_student = torch.nn.functional.interpolate(
                                vis_student, size=vis_teacher.shape[-2:],
                                mode='bilinear', align_corners=False)

            model._vis_cache = dict(
                student=vis_student[:N_vis].detach().float().cpu(),
                teacher=vis_teacher[:N_vis].detach().float().cpu(),
                cams=list(cam_names) if cam_names else [f'cam{i}' for i in range(N_vis)],
                interpolate_student_to_teacher=ref.get('interpolate_student_to_teacher', False),
                normalize_in_alignment=ref.get('normalize_in_alignment', True),
                convnext_vis_stage_for_tb=vis_stage,
                raw_imgs=ref.get('raw_imgs'),
                img_inputs_cpu=ref.get('img_inputs_cpu'),
            )
        except Exception:
            model._capture_vis = False
            model._vis_cache = None

    def before_train_epoch(self, runner):
        if (runner.epoch % self.interval_epochs) != 0:
            return
        model = self._unwrap(runner.model)
        if self._frozen_ref is not None:
            if self._frozen_ref.get('mode') == 'convnext':
                # ConvNeXt path: re-run student + teacher on frozen images
                self._populate_vis_from_frozen_convnext(model)
            else:
                # DINOv2 path: re-run student on frozen images, keep frozen teacher
                self._populate_vis_from_frozen(model)
        else:
            # First time: capture from the first training batch normally
            model._capture_vis = True
            model._vis_cache = None

    def after_train_iter(self, runner):
        model = self._unwrap(runner.model)
        cache = getattr(model, '_vis_cache', None)
        if cache is None:
            return

        # Guard: only log once per epoch even if _vis_cache is set multiple times
        if runner.epoch == self._last_logged_epoch:
            model._vis_cache = None
            model._capture_vis = False
            return

        # On first capture, freeze the reference scene for all future epochs
        if self._frozen_ref is None:
            ref_dinov2 = cache.get('dinov2_feats_cpu')
            ref_img_inputs = cache.get('img_inputs_cpu')
            if ref_img_inputs is not None:
                if ref_dinov2 is not None:
                    # DINOv2 path: freeze teacher features + images
                    self._frozen_ref = dict(
                        mode='dinov2',
                        teacher=cache['teacher'].clone(),
                        raw_imgs=cache.get('raw_imgs'),
                        cams=list(cache.get('cams', [])),
                        dinov2_feats_cpu=ref_dinov2,
                        img_inputs_cpu=ref_img_inputs,
                        cam_names_list=list(cache.get('cam_names_list', cache.get('cams', []))),
                    )
                elif getattr(model, 'convnext_teacher', None) is not None:
                    # ConvNeXt path: freeze only the raw images; teacher runs live
                    self._frozen_ref = dict(
                        mode='convnext',
                        raw_imgs=cache.get('raw_imgs'),
                        cams=list(cache.get('cams', [])),
                        img_inputs_cpu=ref_img_inputs,
                        cam_names_list=list(cache.get('cams', [])),
                        convnext_vis_stage_for_tb=cache.get('convnext_vis_stage_for_tb'),
                        interpolate_student_to_teacher=cache.get(
                            'interpolate_student_to_teacher', False),
                        normalize_in_alignment=cache.get('normalize_in_alignment', True),
                    )

        writer = self._get_writer(runner)
        if writer is None:
            runner.logger.warning(
                '[FeatureMapVisHook] TensorboardLoggerHook writer is None; '
                'cannot log feature maps.')
            model._vis_cache = None
            return

        try:
            s = cache['student']   # (N,C,H,W)
            t = cache['teacher']   # (N,C,H',W')
            cams = cache.get('cams', [f'cam{i}' for i in range(s.shape[0])])

            N = min(self.max_cams, s.shape[0], t.shape[0])
            s, t = s[:N], t[:N]
            cams = cams[:N]

            self._last_logged_epoch = runner.epoch

            # ── 1. L2 / mean magnitude heatmap ────────────────────────
            s_mag = self._norm01(self._reduce(s, self.reduction))
            t_mag = self._norm01(self._reduce(t, self.reduction))
            if s_mag.shape[-2:] != t_mag.shape[-2:]:
                s_mag_up = torch.nn.functional.interpolate(
                    s_mag.unsqueeze(1), size=t_mag.shape[-2:],
                    mode='bilinear', align_corners=False
                ).squeeze(1)
            else:
                s_mag_up = s_mag
            s_mag_rgb = _apply_viridis(s_mag_up)
            t_mag_rgb = _apply_viridis(t_mag)
            top = self._tile_row(s_mag_rgb, pad=2)
            bot = self._tile_row(t_mag_rgb, pad=2)
            mag_top, mag_bot = top, bot  # saved for the combined raw+mag grid later
            vpad = torch.ones(3, 2, top.shape[-1], dtype=top.dtype)
            mag_grid = torch.cat([top, vpad, bot], dim=-2)
            writer.add_image(
                'distill_mag/all_cams_student_top__teacher_bottom',
                mag_grid, global_step=runner.epoch + 1, dataformats='CHW')
            if self.zoom_factor > 1:
                writer.add_image(
                    f'distill_mag_zoomx{self.zoom_factor}/all_cams_student_top__teacher_bottom',
                    self._zoom_chw(mag_grid, self.zoom_factor),
                    global_step=runner.epoch + 1,
                    dataformats='CHW')

            # ── 2. Cosine-similarity maps (DINOv2-style) ──────────────
            # For each query point, compute sim maps per cam for student
            # and teacher, colourize, tile side-by-side with a red dot on
            # the query. Student is upsampled to teacher's HxW for fair
            # visual comparison if sizes differ.
            Ht, Wt = t.shape[-2:]
            Hs, Ws = s.shape[-2:]
            if (Hs, Ws) != (Ht, Wt):
                s_for_sim = torch.nn.functional.interpolate(
                    s, size=(Ht, Wt), mode='bilinear', align_corners=False)
            else:
                s_for_sim = s

            for qi, (ry, rx) in enumerate(self.query_points):
                qy = int(round(ry * (Ht - 1)))
                qx = int(round(rx * (Wt - 1)))
                s_sim = self._cosine_similarity_map(s_for_sim, qy, qx)  # (N,H,W)
                t_sim = self._cosine_similarity_map(t, qy, qx)
                # map [-1,1] -> [0,1] for colormap
                s_sim01 = (s_sim + 1.0) * 0.5
                t_sim01 = (t_sim + 1.0) * 0.5
                s_rgb = _apply_viridis(s_sim01)
                t_rgb = _apply_viridis(t_sim01)
                # Mark the query pixel
                for k in range(N):
                    self._mark_query(s_rgb[k], qy, qx, radius=2)
                    self._mark_query(t_rgb[k], qy, qx, radius=2)
                top = self._tile_row(s_rgb, pad=2)
                bot = self._tile_row(t_rgb, pad=2)
                vpad = torch.ones(3, 2, top.shape[-1], dtype=top.dtype)
                sim_grid = torch.cat([top, vpad, bot], dim=-2)
                writer.add_image(
                    f'distill_cosine/query_{qi}_y{qy}_x{qx}__student_top__teacher_bottom',
                    sim_grid, global_step=runner.epoch + 1, dataformats='CHW')
                if self.zoom_factor > 1:
                    writer.add_image(
                        f'distill_cosine_zoomx{self.zoom_factor}/query_{qi}_y{qy}_x{qx}__student_top__teacher_bottom',
                        self._zoom_chw(sim_grid, self.zoom_factor),
                        global_step=runner.epoch + 1,
                        dataformats='CHW')

            # ── 3. PCA-RGB (structure-preserving) ─────────────────────
            # Teacher PCA is cached after first computation — pca_lowrank is
            # randomized so recomputing it would give different colors each epoch.
            if self._frozen_ref is not None and 'teacher_pca' not in self._frozen_ref:
                self._frozen_ref['teacher_pca'] = self._pca_rgb(t)
            t_pca = self._frozen_ref['teacher_pca'] if self._frozen_ref is not None \
                else self._pca_rgb(t)
            s_pca = self._pca_rgb(s_for_sim)
            top = self._tile_row(s_pca, pad=2)
            bot = self._tile_row(t_pca, pad=2)
            vpad = torch.ones(3, 2, top.shape[-1], dtype=top.dtype)
            pca_grid = torch.cat([top, vpad, bot], dim=-2)
            writer.add_image(
                'distill_pca/all_cams_student_top__teacher_bottom',
                pca_grid, global_step=runner.epoch + 1, dataformats='CHW')
            if self.zoom_factor > 1:
                writer.add_image(
                    f'distill_pca_zoomx{self.zoom_factor}/all_cams_student_top__teacher_bottom',
                    self._zoom_chw(pca_grid, self.zoom_factor),
                    global_step=runner.epoch + 1,
                    dataformats='CHW')

            # ── 4. Raw camera images ──────────────────────────────────
            raw_imgs = cache.get('raw_imgs', None)
            if raw_imgs is not None:
                raw_imgs = raw_imgs[:N].float()  # (N, 3, H_img, W_img)
                # Denormalize ImageNet mean/std
                _mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                _std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                raw_imgs = (raw_imgs * _std + _mean).clamp(0.0, 1.0)
                # Log at full original resolution (256x704 per cam) — no downsampling
                raw_row = self._tile_row(raw_imgs, pad=4)
                writer.add_image(
                    'distill_raw/all_cams_raw_input',
                    raw_row, global_step=runner.epoch + 1, dataformats='CHW')

                # Combined grid: raw (top) | student mag (mid) | teacher mag (bot)
                # Resize each camera to PER-CAMERA feature-map size.
                # NOTE: mag_top is already a tiled row (3, H, N*W + pads), so
                # using mag_top.shape[-2:] here would incorrectly resize each raw
                # camera to the full row width and break concatenation.
                raw_rgb_rs = torch.nn.functional.interpolate(
                    raw_imgs, size=t.shape[-2:], mode='bilinear', align_corners=False)
                raw_row2 = self._tile_row(raw_rgb_rs, pad=2)
                vpad2 = torch.ones(3, 2, raw_row2.shape[-1], dtype=raw_row2.dtype)
                combined = torch.cat([raw_row2, vpad2, mag_top, vpad2, mag_bot], dim=-2)
                writer.add_image(
                    'distill_mag/raw_student_teacher_rows',
                    combined, global_step=runner.epoch + 1, dataformats='CHW')

            # ── Metadata ──────────────────────────────────────────────
            info = (
                f"cams={cams} | "
                f"student_shape={tuple(s.shape)} | teacher_shape={tuple(t.shape)} | "
                f"interp_student_to_teacher={cache.get('interpolate_student_to_teacher')} | "
                f"normalize_in_alignment={cache.get('normalize_in_alignment')} | "
                f"convnext_vis_stage_for_tb={cache.get('convnext_vis_stage_for_tb', 'NA')} | "
                f"reduction={self.reduction} | "
                f"query_points_rel={self.query_points}"
            )
            writer.add_text('distill/vis_info', info, global_step=runner.epoch + 1)

            try:
                writer.flush()
            except Exception:
                pass

            runner.logger.info(
                f'[FeatureMapVisHook] wrote feature maps @ epoch {runner.epoch}'
            )
        except Exception as e:
            runner.logger.warning(f'[FeatureMapVisHook] failed: {e}')
        finally:
            model._vis_cache = None
            model._capture_vis = False

    def after_run(self, runner):
        self._writer = None
        self._frozen_ref = None


# ═══════════════════════════════════════════════════════════════════
#  BEV Depth Ray Visualization Hook
# ═══════════════════════════════════════════════════════════════════

@HOOKS.register_module()
class DepthBEVVisHook(Hook):
    """
    Visualizes LSS depth-ray distributions projected into BEV space per epoch.

    The LSS view transformer predicts a per-pixel probability distribution over
    depth bins.  Summing those probabilities into the BEV plane creates a
    *ray activation heatmap* — a top-down view showing where the model
    concentrates its depth mass:

      * Early training  → wide, diffuse smears (depth uncertain)
      * After distillation → sharp, compact dots near real surfaces

    Three panels are logged to TensorBoard each ``interval_epochs`` epochs:

    1. **BEV ray activation** – depth-prob mass projected top-down.
       Side-by-side with UFM GT (if available).
    2. **Expected depth per camera** – weighted mean depth (meters) shown as
       a colour map over the feature grid.
    3. **Depth entropy per camera** – Shannon entropy H = −Σ p log p per pixel.
       Decreasing entropy over epochs means the model is getting more confident.

    A *frozen reference scene* (captured at epoch 0) is reused every epoch so
    you see how the same scene evolves, not a different batch each time.

    Args:
        interval_epochs (int): Log every N epochs. Default: 1.
        grid_config (dict | None): BEV and depth grid, same format as the
            model config.  Falls back to the FlashOcc mini defaults.
        bev_size (int): BEV grid resolution (cells per axis). Default: 200.
    """

    # ------------------------------------------------------------------ #
    _DEFAULT_GRID = {
        'x':     [-40.0, 40.0, 0.4],
        'y':     [-40.0, 40.0, 0.4],
        'depth': [1.0,  45.0, 0.5],
    }

    def __init__(self, interval_epochs=1, grid_config=None, bev_size=200):
        self.interval_epochs   = int(interval_epochs)
        self.grid_config       = grid_config or dict(self._DEFAULT_GRID)
        self.bev_size          = int(bev_size)
        self._writer           = None
        self._frozen_ref       = None
        self._last_logged_epoch = -1

    # ------------------------------------------------------------------ #
    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, 'module') else model

    def _get_writer(self, runner):
        if self._writer is not None:
            return self._writer
        for h in runner.hooks:
            if h.__class__.__name__ == 'TensorboardLoggerHook':
                self._writer = h.writer
                return self._writer
        return None

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #

    def _depth_probs_to_bev(self, depth_probs, coor):
        """Scatter depth probability mass into a BEV heatmap.

        Args:
            depth_probs: (B, N, D, fH, fW) float — softmax over D depth bins.
            coor:        (B, N, D, fH, fW, 3) float — ego-space XYZ of each
                         frustum point.
        Returns:
            bev_maps: (B, bev_size, bev_size) float — normalised [0, 1].
        """
        x_min, _, x_res = self.grid_config['x']
        y_min, _, y_res = self.grid_config['y']
        S = self.bev_size

        bev_x = ((coor[..., 0] - x_min) / x_res).long()   # (B,N,D,fH,fW)
        bev_y = ((coor[..., 1] - y_min) / y_res).long()

        valid = (bev_x >= 0) & (bev_x < S) & (bev_y >= 0) & (bev_y < S)

        B = depth_probs.shape[0]
        bev_maps = torch.zeros(B, S, S, dtype=torch.float32)
        for b in range(B):
            mask = valid[b]                          # (N,D,fH,fW)
            flat = bev_x[b][mask] * S + bev_y[b][mask]
            bev_maps[b].view(-1).scatter_add_(0, flat, depth_probs[b][mask].float())

        # normalise per-sample
        mx = bev_maps.view(B, -1).max(dim=1).values.view(B, 1, 1).clamp(min=1e-6)
        return bev_maps / mx

    def _ufm_depth_to_bev(self, depth_gt, depth_valid, coor):
        """Project UFM depth GT into BEV, coloured by depth value.

        Each valid GT pixel is placed at its BEV cell and given the
        normalised depth value (same colour-scale as expected-depth panel:
        dark-blue=near, yellow=far).  A 5×5 max-pool dilation makes each
        sparse feature-grid point visible as a small dot.

        Args:
            depth_gt:    (B, N, fH, fW) float — depth in metres.
            depth_valid: (B, N, fH, fW) bool  — valid measurement mask.
            coor:        (B, N, D, fH, fW, 3) float — ego-space XYZ.
        Returns:
            bev_gt: (B, bev_size, bev_size) float — in [0, 1].
        """
        x_min, _, x_res = self.grid_config['x']
        y_min, _, y_res = self.grid_config['y']
        d_min, d_max,  d_step = self.grid_config['depth']
        S = self.bev_size
        D = coor.shape[2]

        d_idx = ((depth_gt - d_min) / d_step).long().clamp(0, D - 1)  # (B,N,fH,fW)
        coor_r = coor.permute(0, 1, 3, 4, 2, 5).float()  # (B,N,fH,fW,D,3)
        idx_g  = d_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, -1, 1, 3)
        ego_pts = coor_r.gather(4, idx_g).squeeze(4)      # (B,N,fH,fW,3)

        bev_x = ((ego_pts[..., 0] - x_min) / x_res).long()
        bev_y = ((ego_pts[..., 1] - y_min) / y_res).long()
        # Filter by Z height: keep only points near the ground plane (-1m to +5.4m)
        # (same as the z grid config).  This removes sky / tall objects that
        # project to a valid X,Y cell but would never be occupied in the occ grid.
        z_ego  = ego_pts[..., 2]
        z_grid = self.grid_config.get('z', [-1.0, 5.4, 6.4])
        z_min, z_max = z_grid[0], z_grid[1]
        valid_bev = (depth_valid &
                     (bev_x >= 0) & (bev_x < S) &
                     (bev_y >= 0) & (bev_y < S) &
                     (z_ego >= z_min) & (z_ego <= z_max))

        # Normalise GT depth to [0,1] (same scale as predicted expected depth)
        d_range = max(d_max - d_min, 1e-6)
        depth_norm = ((depth_gt - d_min) / d_range).clamp(0.0, 1.0)

        B = depth_gt.shape[0]
        bev_gt = torch.zeros(B, S, S, dtype=torch.float32)
        for b in range(B):
            mask = valid_bev[b]
            flat = bev_x[b][mask] * S + bev_y[b][mask]
            bev_gt[b].view(-1).scatter_(0, flat, depth_norm[b][mask].float())

        # Dilate each point to a 5×5 dot so sparse feature-grid points are visible
        bev_gt = torch.nn.functional.max_pool2d(
            bev_gt.unsqueeze(1), kernel_size=5, stride=1, padding=2
        ).squeeze(1)

        return bev_gt

    # ------------------------------------------------------------------ #
    # Frozen-scene re-run
    # ------------------------------------------------------------------ #

    @staticmethod
    def _cam_imgs_from_raw(img_inputs_raw_cpu):
        """Denormalise ImageNet-normalised (B,N,3,H,W) to float32 (N,3,H,W) [0,1]."""
        _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        _STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        imgs = img_inputs_raw_cpu[0].float()  # (B, N, 3, H, W)
        if imgs.dim() == 5:
            imgs = imgs[0]  # pick batch 0 -> (N, 3, H, W)
        imgs = imgs * _STD + _MEAN
        return imgs.clamp(0.0, 1.0)  # (N, 3, H, W)

    def _make_cam_depth_overlay(self, imgs_norm, depth_feature, valid_or_none,
                                 depth_range, upscale_to_img=True):
        """Overlay a (N, fH, fW) depth map on (N, 3, H, W) camera images.

        Args:
            imgs_norm:   (N, 3, H, W) float [0,1] camera images.
            depth_feature: (N, fH, fW) float depth in [0,1] already normalised,
                           OR (N, fH, fW) depth in metres when valid_or_none is given.
            valid_or_none: (N, fH, fW) bool mask, or None if depth already [0,1].
            depth_range: (d_min, d_max) used only when valid_or_none is not None.
            upscale_to_img: upsample depth to image H×W before overlay.
        Returns:
            row: (3, H, N*W + gaps) uint8 CHW image strip.
        """
        N, _, H, W = imgs_norm.shape
        d_feat = depth_feature.float()  # (N, fH, fW)

        if valid_or_none is not None:
            d_min, d_max = depth_range
            d_range = max(d_max - d_min, 1e-6)
            d_norm  = ((d_feat - d_min) / d_range).clamp(0.0, 1.0)
            valid   = valid_or_none.bool()
        else:
            d_norm = d_feat.clamp(0.0, 1.0)
            valid  = None

        if upscale_to_img:
            d_up = torch.nn.functional.interpolate(
                d_norm.unsqueeze(1), size=(H, W), mode='nearest').squeeze(1)  # (N,H,W)
            v_up = (torch.nn.functional.interpolate(
                valid.float().unsqueeze(1), size=(H, W), mode='nearest').squeeze(1) > 0.5
                if valid is not None else None)
        else:
            d_up, v_up = d_norm, valid

        depth_rgb = _apply_viridis(d_up)  # (N, 3, H, W)
        mask = v_up if v_up is not None else torch.ones(N, H, W, dtype=torch.bool)

        out_imgs = []
        for n in range(N):
            im = imgs_norm[n].clone()  # (3, H, W)
            im[:, mask[n]] = depth_rgb[n][:, mask[n]]
            out_imgs.append(im)

        pad = 4
        pieces = []
        for n, im in enumerate(out_imgs):
            pieces.append(im)
            if n < len(out_imgs) - 1:
                pieces.append(torch.ones(3, H, pad))
        row = torch.cat(pieces, dim=2)  # (3, H, N*W+gaps)
        return (row * 255).clamp(0, 255).byte()

    def _populate_depth_vis_from_frozen(self, model):
        """Re-run the student on the frozen epoch-0 scene to get fresh
        depth_logits with current model weights."""
        try:
            ref    = self._frozen_ref
            device = next(model.parameters()).device

            img_inputs = [
                t.to(device) if isinstance(t, torch.Tensor) else t
                for t in ref['img_inputs_raw_cpu']
            ]
            img_metas = [{'cam_names': ref['cam_names'],
                          'dinov2_available': False,
                          'ufm_depth_available': False}]

            with torch.no_grad():
                _, _, _, _, depth_logits = model.extract_img_feat(img_inputs, img_metas)
                prepared = model.prepare_inputs(img_inputs)
                coor = model.img_view_transformer.get_ego_coor(*prepared[1:7])

            model._depth_vis_cache = {
                'depth_logits': depth_logits.detach().cpu(),
                'coor':         coor.detach().cpu(),
                'ufm_depth_gt':    ref.get('ufm_depth_gt'),
                'ufm_depth_valid': ref.get('ufm_depth_valid'),
            }
        except Exception:
            import traceback; traceback.print_exc()
            model._capture_depth_vis = False
            model._depth_vis_cache   = None

    # ------------------------------------------------------------------ #
    # Hook lifecycle
    # ------------------------------------------------------------------ #

    def before_train_epoch(self, runner):
        if (runner.epoch % self.interval_epochs) != 0:
            return
        model = self._unwrap(runner.model)
        if self._frozen_ref is not None:
            self._populate_depth_vis_from_frozen(model)
        else:
            model._capture_depth_vis = True
            model._depth_vis_cache   = None

    def after_train_iter(self, runner):
        model = self._unwrap(runner.model)
        cache = getattr(model, '_depth_vis_cache', None)
        if cache is None:
            return

        # Guard: log at most once per epoch
        if runner.epoch == self._last_logged_epoch:
            model._depth_vis_cache   = None
            model._capture_depth_vis = False
            return

        # Freeze the reference scene on first capture
        if self._frozen_ref is None:
            raw_cpu = cache.get('img_inputs_raw_cpu')
            if raw_cpu is not None:
                self._frozen_ref = dict(
                    img_inputs_raw_cpu = raw_cpu,
                    cam_names          = cache.get('cam_names', []),
                    ufm_depth_gt       = cache.get('ufm_depth_gt'),
                    ufm_depth_valid    = cache.get('ufm_depth_valid'),
                    lidar_depth_gt     = cache.get('lidar_depth_gt'),
                )

        writer = self._get_writer(runner)
        if writer is None:
            runner.logger.warning(
                '[DepthBEVVisHook] TensorboardLoggerHook writer is None.')
            model._depth_vis_cache = None
            return

        try:
            depth_logits = cache['depth_logits'].float()  # (B*N, D, fH, fW)
            coor         = cache['coor'].float()           # (B, N, D, fH, fW, 3)

            B, N, D, fH, fW = coor.shape[0], coor.shape[1], coor.shape[2], coor.shape[3], coor.shape[4]

            # softmax → probability distribution over depth bins
            depth_probs = torch.softmax(depth_logits, dim=1)   # (B*N, D, fH, fW)
            depth_probs = depth_probs.view(B, N, D, fH, fW)

            self._last_logged_epoch = runner.epoch

            # ── 1. BEV ray activation map ──────────────────────────
            bev_pred = self._depth_probs_to_bev(depth_probs, coor)  # (B, S, S) in [0,1]
            bev_pred_rgb = _apply_viridis(bev_pred)                  # (B, 3, S, S)

            ufm_gt    = cache.get('ufm_depth_gt')
            ufm_valid = cache.get('ufm_depth_valid')
            _frozen_lidar = (self._frozen_ref or {}).get('lidar_depth_gt')
            lidar_gt_raw = _frozen_lidar if _frozen_lidar is not None \
                           else cache.get('lidar_depth_gt')  # (B, N, H_img, W_img)

            # ── 0a. Camera-view GT overlay (static — logged once) ─────
            _frozen_raw = (self._frozen_ref or {}).get('img_inputs_raw_cpu')
            raw_cpu = _frozen_raw if _frozen_raw is not None \
                      else cache.get('img_inputs_raw_cpu')
            have_raw = raw_cpu is not None
            if have_raw and ufm_gt is not None:
                try:
                    imgs_norm = self._cam_imgs_from_raw(raw_cpu)        # (N,3,H,W)
                    gt_f  = ufm_gt.float()
                    vl_f  = ufm_valid.bool() if ufm_valid is not None else None
                    if gt_f.dim() == 3:
                        gt_f = gt_f.view(B, N, fH, fW)
                        vl_f = vl_f.view(B, N, fH, fW) if vl_f is not None else None
                    d_min_v, d_max_v = self.grid_config['depth'][0], \
                                       self.grid_config['depth'][0] + D * self.grid_config['depth'][2]
                    row_gt = self._make_cam_depth_overlay(
                        imgs_norm, gt_f[0], vl_f[0] if vl_f is not None else None,
                        (d_min_v, d_max_v))
                    writer.add_image('depth_bev/cam_view_ufm_gt',
                                     row_gt, global_step=runner.epoch + 1, dataformats='CHW')
                except Exception as _oe:
                    import traceback; traceback.print_exc()

            # ── 0b. Camera-view predicted expected depth (per epoch) ──
            # Computed here so we have depth_probs already in scope
            if have_raw:
                try:
                    imgs_norm = self._cam_imgs_from_raw(raw_cpu)  # (N,3,H,W)
                    d_min_v, d_step_v = self.grid_config['depth'][0], self.grid_config['depth'][2]
                    d_max_v = d_min_v + D * d_step_v
                    bin_centers_v = torch.arange(D).float() * d_step_v + d_min_v
                    exp_d = (depth_probs[0] * bin_centers_v.view(1, D, 1, 1)).sum(dim=1)  # (N,fH,fW) in metres
                    # Normalize to [0,1] so _make_cam_depth_overlay doesn't clamp everything to 1.0
                    exp_d_norm = ((exp_d - d_min_v) / max(d_max_v - d_min_v, 1e-6)).clamp(0.0, 1.0)
                    row_pred = self._make_cam_depth_overlay(
                        imgs_norm, exp_d_norm, None,
                        (d_min_v, d_max_v))
                    writer.add_image('depth_bev/cam_view_pred_depth',
                                     row_pred, global_step=runner.epoch + 1, dataformats='CHW')
                except Exception as _pe:
                    import traceback; traceback.print_exc()

            # ── UFM GT BEV (two variants) ───────────────────────────────
            have_ufm_gt = (ufm_gt is not None and ufm_valid is not None)
            if have_ufm_gt:
                try:
                    gt_f = ufm_gt.float()
                    vl_f = ufm_valid.bool()
                    if gt_f.dim() == 3:
                        gt_f = gt_f.view(B, N, fH, fW)
                        vl_f = vl_f.view(B, N, fH, fW)

                    # Variant A — sparse dots (depth value at real 3D position)
                    bev_ufm_gt     = self._ufm_depth_to_bev(gt_f, vl_f, coor)
                    bev_ufm_gt_rgb = _apply_viridis(bev_ufm_gt)

                    # Variant B — same ray structure as pred (one-hot probability
                    # at the GT depth bin, then scatter into BEV like pred).
                    # Lets you compare pred vs GT as apple-to-apple spiderweb maps.
                    d_min_g, _, d_step_g = self.grid_config['depth']
                    bin_idx = ((gt_f - d_min_g) / d_step_g).long().clamp(0, D - 1)
                    # build one-hot: (B, N, D, fH, fW) — 1.0 at GT bin, 0 elsewhere
                    gt_onehot = torch.zeros(B, N, D, fH, fW, dtype=torch.float32)
                    gt_onehot.scatter_(2, bin_idx.unsqueeze(2), 1.0)
                    gt_onehot *= vl_f.unsqueeze(2).float()   # zero out invalid pixels
                    bev_ufm_gt_ray     = self._depth_probs_to_bev(gt_onehot, coor)
                    bev_ufm_gt_ray_rgb = _apply_viridis(bev_ufm_gt_ray)
                except Exception:
                    have_ufm_gt = False

            # ── LiDAR GT BEV (static — logged once alongside UFM GT) ──
            # LiDAR gt_depth is at full image resolution (B, N, H, W).
            # Downsample to feature resolution (fH, fW) using max_pool to
            # preserve LiDAR hits that fall within each feature cell.
            have_lidar_gt = lidar_gt_raw is not None
            if have_lidar_gt:
                try:
                    lidar_f = lidar_gt_raw.float()            # (B, N, H, W)
                    if lidar_f.dim() == 3:                    # (N, H, W) → (1, N, H, W)
                        lidar_f = lidar_f.unsqueeze(0)
                    BL, NL, HL, WL = lidar_f.shape
                    # max_pool over each 16×16 patch to keep any non-zero depth hit
                    stride_h, stride_w = HL // fH, WL // fW
                    lidar_ds = torch.nn.functional.max_pool2d(
                        lidar_f.view(BL * NL, 1, HL, WL),
                        kernel_size=(stride_h, stride_w),
                        stride=(stride_h, stride_w),
                    ).view(BL, NL, fH, fW)                    # (B, N, fH, fW)
                    lidar_valid = lidar_ds > 0
                    bev_lidar_gt     = self._ufm_depth_to_bev(lidar_ds, lidar_valid, coor)
                    bev_lidar_gt_rgb = _apply_viridis(bev_lidar_gt)
                except Exception:
                    import traceback; traceback.print_exc()
                    have_lidar_gt = False

            # ── Panel: LiDAR GT | UFM GT (logged every epoch) ──────────
            if have_lidar_gt and have_ufm_gt:
                try:
                    pair_static = torch.cat(
                        [bev_lidar_gt_rgb[0], bev_ufm_gt_rgb[0]], dim=-1)
                    writer.add_image(
                        'depth_bev/lidar_gt_left__ufm_gt_right',
                        pair_static, global_step=runner.epoch + 1, dataformats='CHW')
                except Exception:
                    pass

            # ── Per-epoch panel A: sparse-dots — LiDAR GT | UFM GT | Pred ────
            for b in range(min(B, 2)):
                panels = []
                if have_lidar_gt:
                    panels.append(bev_lidar_gt_rgb[b])
                if have_ufm_gt:
                    panels.append(bev_ufm_gt_rgb[b])
                panels.append(bev_pred_rgb[b])

                if len(panels) > 1:
                    combined = torch.cat(panels, dim=-1)
                    label = '_'.join(
                        (['lidar'] if have_lidar_gt else []) +
                        (['ufm'] if have_ufm_gt else []) +
                        ['pred']
                    )
                    writer.add_image(
                        f'depth_bev/b{b}_{label}',
                        combined, global_step=runner.epoch + 1, dataformats='CHW')
                else:
                    writer.add_image(
                        f'depth_bev/b{b}_pred',
                        bev_pred_rgb[b], global_step=runner.epoch + 1, dataformats='CHW')

            # ── Per-epoch panel B: ray-structured — UFM GT ray | Pred ────────
            # Both rendered the same way (probability mass scattered into BEV),
            # so you can directly compare the distribution shape.
            if have_ufm_gt:
                for b in range(min(B, 2)):
                    ray_pair = torch.cat([bev_ufm_gt_ray_rgb[b], bev_pred_rgb[b]], dim=-1)
                    writer.add_image(
                        f'depth_bev/b{b}_gt_ray_left__pred_right',
                        ray_pair, global_step=runner.epoch + 1, dataformats='CHW')

            # ── 2. Expected depth per camera (weighted mean over bins) ─
            d_min, _, d_step = self.grid_config['depth']
            bin_centers = torch.arange(D).float() * d_step + d_min  # (D,) metres
            # weighted mean: Σ p[d] * d_metres
            exp_depth = (depth_probs * bin_centers.view(1, 1, D, 1, 1)).sum(dim=2)
            # (B, N, fH, fW) in metres
            d_max = d_min + D * d_step
            exp_depth_norm = (exp_depth - d_min) / (d_max - d_min)  # → [0,1]
            cam_depth_rgb = _apply_viridis(exp_depth_norm[0])         # (N, 3, fH, fW)
            # upsample to readable size (feature grid 16×44 is too small)
            cam_depth_rgb_up = torch.nn.functional.interpolate(
                cam_depth_rgb, scale_factor=8, mode='nearest')
            depth_row = FeatureMapVisHook._tile_row(cam_depth_rgb_up, pad=4)
            writer.add_image(
                'depth_bev/expected_depth_per_cam',
                depth_row, global_step=runner.epoch + 1, dataformats='CHW')

            # ── 3. Shannon entropy per camera (depth confidence) ──────
            # H(p) = −Σ p log p  ∈ [0, log(D)]  (nats)
            # max entropy = log(D) ≈ log(88) ≈ 4.48 for uniform distribution
            eps = 1e-8
            entropy = -(depth_probs * (depth_probs + eps).log()).sum(dim=2)
            # (B, N, fH, fW) — low = confident, high = uncertain
            # ✅ FIX: divide by log(D) not D  (entropy is in nats, max = log(D))
            log_D = float(torch.tensor(float(D)).log().item())
            ent_norm = (entropy / (log_D + eps)).clamp(0.0, 1.0)
            cam_ent_rgb = _apply_viridis(ent_norm[0])  # (N, 3, fH, fW)
            # upsample to readable size
            cam_ent_rgb_up = torch.nn.functional.interpolate(
                cam_ent_rgb, scale_factor=8, mode='nearest')
            ent_row = FeatureMapVisHook._tile_row(cam_ent_rgb_up, pad=4)
            writer.add_image(
                'depth_bev/entropy_per_cam__low_is_confident',
                ent_row, global_step=runner.epoch + 1, dataformats='CHW')

            # ── 4. Scalar: mean entropy (headline metric) ─────────────
            writer.add_scalar(
                'depth_bev/mean_entropy',
                entropy.mean().item(),
                global_step=runner.epoch + 1)

            try:
                writer.flush()
            except Exception:
                pass

            runner.logger.info(
                f'[DepthBEVVisHook] wrote BEV depth maps @ epoch {runner.epoch}')

        except Exception as e:
            runner.logger.warning(f'[DepthBEVVisHook] failed: {e}')
            import traceback; traceback.print_exc()
        finally:
            model._depth_vis_cache   = None
            model._capture_depth_vis = False

    def after_run(self, runner):
        self._writer     = None
        self._frozen_ref = None