# FlashOcc - Experiments & Distillation Details (Defense-ready)

This document summarizes the FlashOcc codebase pieces relevant to the distillation experiments you ran, the dataset / feature formats, the precise tensor shapes and channel mappings, the hook visualizations, and how each loss is computed. Read this top-to-bottom in a defense: the aim is to provide deterministic, citeable code references and simple reproduction notes.

**Repository pointers**
- **Code (distill + model):** [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L1-L60)
- **ConvNeXt teacher (on-the-fly):** [projects/mmdet3d_plugin/models/utils/convnext_teacher.py](projects/mmdet3d_plugin/models/utils/convnext_teacher.py#L1-L40)
- **DINOv2 feature loader:** [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L680-L740)
- **UFM depth loader & preprocessing:** [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1250-L1290)
- **Feature-map visualization & depth hooks:** [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L1-L40)
- **BEV student changes (intermediate + depth features):** [projects/mmdet3d_plugin/models/detectors/bevdet.py](projects/mmdet3d_plugin/models/detectors/bevdet.py#L1-L30)

**Experiments (quick summary - fill numbers after review)**
- **With BEVDet checkpoint + DINOv2 distillation:** reported mIoU approx 32.8 (user note: distillation with precomputed DINOv2 often worsened results).
- **With UFM depth distillation:** small improvement (~+0.3 mIoU reported).
- **Without checkpoint (ImageNet / no backbone ckpt):** large improvement observed (many full-workdirs in work_dirs_full/allepochs_4_BS_LATEST contain results; ImageNet folder corresponds to runs without backbone ckpt).
- Variants: no-aug, all-aug, flip-aug. UFM depth is offline (precomputed) and thus flip-handling in the loader is important - see loader flags and `use_flip_features`.

**How we load features & depth (data pipeline)**
- DINOv2 features: consolidated NPZ layout with per-scene .npz files containing all cameras. See `LoadDINOv2Features` for matching logic and camera-key naming: [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L680-L740).
  - Timestamp formatting: microsecond strings like 1535489296547795.000000 (see `_format_timestamp`).
  - Loaded encoder feature key example: `{cam_name}/source_encoder_{layer}` or `{cam_name}/target_encoder_{layer}`; layer is configured by `use_encoder_layer`.
  - Loader returns `results['dinov2_features'] = {cam_name: feat}`; per-camera feature shape printed at load time.
- UFM depth: `LoadUFMDepth` reads `{timestamp}_{cam_name}_depth.npz`, clips depth to [depth_min, depth_max], resizes from (450,800) -> (256,704) -> (fH,fW) where fH=256/downsample and fW=704/downsample (default downsample_factor=16 -> fH=16, fW=44). See [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1250-L1290).
  - Output shapes: `depth_gt` stacked as (N_cams, fH, fW) per sample, then used as `(B, N, fH, fW)` or reshaped to `(B*N, fH, fW)` in the model.
  - Valid mask `depth_valid` same shape; invalid pixels are set by range clipping.

**Feature extraction & tensor shapes (student pipeline)**
- `extract_feat` / `extract_img_feat` returns (example names): `img_feats, pts_feats, depth, intermediate_feats, depth_feats, depth_logits`.
  - `intermediate_feats` (used for distillation): shape (B*N, C_s, fH, fW). For ResNet-50 student with out_indices covering stage2/3, common example: C_s=1024, fH=16, fW=44. See `extract_feat` and `BEVDet` changes: [projects/mmdet3d_plugin/models/detectors/bevdet.py](projects/mmdet3d_plugin/models/detectors/bevdet.py#L1-L30).
  - Depth logits: (B*N, D, fH, fW) where D = number of depth bins (example: 88 bins used by default). Expected depth is computed from softmax over D.

**Distillation: overview and exact steps**
- Entry point: `BEVDetOCC.__init__` configures `distillation_loss` (built via `build_loss(...)`), `distill_layer` (default `layer2`), `interpolate_student_to_teacher` (bool), and `normalize_in_alignment` (bool). See: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L80-L130).
- Two distillation paths:
  - DINOv2 precomputed features path (loss key `loss_distill`). Requires `LoadDINOv2Features` and `dinov2_available` meta flag.
  - ConvNeXt on-the-fly teacher path (loss key `loss_convnext_distill`). Requires `convnext_teacher` configured; no precomputed features.

Distillation alignment pipeline (implemented in `align_features_for_distillation` / `_align_stacked_for_distillation`):
 1. Stack or gather teacher features for all cameras -> `teacher_stacked` shape (B*N, C_t, H_t, W_t).
 2. Interpolation: two modes
    - `interpolate_student_to_teacher=True`: student is bilinearly interpolated to teacher resolution (student -> teacher).
    - default (recommended): teacher is interpolated to student resolution (teacher -> student).
    - Implemented with `torch.nn.functional.interpolate(..., mode='bilinear', align_corners=False)`.
 3. Normalization (optional): `F.normalize(tensor, p=2, dim=1)` applied channel-wise (L2 norm across channel dimension) AFTER interpolation when `normalize_in_alignment=True`.
 4. Channel alignment/projection:
    - If C_s != C_t, a 1x1 conv `nn.Conv2d(C_s, C_t, 1, bias=False)` is created `self.channel_proj` (DINOv2 path) or `self.channel_proj_convnext` / `self.channel_proj_convnext_teacher` (ConvNeXt path).
    - Projections are Xavier-initialized and live in the optimizer from step 1 (pre-registered when possible).
 5. Output: `student_aligned` and `teacher_aligned` at the same spatial dims and channel dims ready for the configured `distillation_loss`.

Channel & stage mapping (ConvNeXt):
- `ConvNextTeacher.STAGE_CHANNELS` maps stage index to expected channels: {0:96, 1:192, 2:384, 3:768}. Default `extract_stage=2` -> ~384ch teacher feature maps. See [projects/mmdet3d_plugin/models/utils/convnext_teacher.py](projects/mmdet3d_plugin/models/utils/convnext_teacher.py#L1-L40).
- Student (ResNet) typical intermediate channel count is 1024 for stage2/3 - project registers `convnext_student_channels` and `convnext_teacher_channels` so the correct 1x1 proj is created at init.

**Loss calculations (what is computed & where)**
- `loss_distill` (DINOv2 path): computed as `self.distillation_loss(student_aligned, teacher_aligned)` where `distillation_loss` is created via `build_loss(...)` in config. Typical choices: cosine-based loss, MSE, PKD-style L2; logs show `loss_distill` extracted by plotting scripts (see `tools/plot_text_log.py`). See call site: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L720-L760](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L720-L760).
- `loss_convnext_distill` (ConvNeXt on-the-fly path): same `self.distillation_loss` applied after `_align_stacked_for_distillation` alignment. Computed per-batch and added to `losses` dict.
- `loss_ufm_depth`: UFM depth supervision; computed by calling `self.ufm_depth_loss(depth_logits, depth_gt, depth_valid)` where
  - `depth_logits` shape: (B*N, D, fH, fW)
  - `depth_gt` shape: (B*N, fH, fW) (meters)
  - `depth_valid` shape: (B*N, fH, fW) (bool mask)
  - The UFM depth loss function is provided via config (built with `build_loss`) - examples: bin cross-entropy, KL, or per-pixel regression after softmax -> expected depth.
- `loss_lidar_depth`: sparse LiDAR-projected supervision handled similarly after pooling to feature resolution.

How metrics (mIoU) are logged and flattened
- `OccupancyLoggerHook` post-processes runner log buffer keys containing 'mIoU' or 'IoU' and converts lists/arrays/tensors to scalar mean before TensorBoard logging. See: [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L1-L40).

**Hooks and visualizations - what they show and shapes**
- `FeatureMapVisHook` logs per-epoch visualizations (student top / teacher bottom):
  - L2-norm or mean-channel magnitude heatmaps: it reduces features via `feat.norm(dim=1)` or `feat.mean(dim=1)` -> shape (N,H,W). It then normalizes to [0,1] per-sample and converts to RGB with an internal viridis LUT.
  - Cosine-similarity maps: picks query pixel (qy,qx) in teacher resolution and computes normalized dot-product across channels -> (N,H,W) in [-1,1] -> mapped to [0,1] for color.
  - PCA-RGB: per-image top-3 PCA across channels -> 3 channels visualized as RGB.
  - Metadata text contains `student_shape` and `teacher_shape` so you can cite exact shapes in TB: see the hook text entry `distill/vis_info`.
  - For ConvNeXt path, the hook can re-run teacher on a frozen reference scene each epoch; teacher stage can be overridden for TB visualization.
- `DepthBEVVisHook` logs:
  - BEV ray activation maps (projected depth probs) - from `depth_logits` softmax over D bins -> `depth_probs` -> scatter into BEV grid (see `_depth_probs_to_bev`).
  - Expected depth maps per camera (weighted mean over depth bins) and depth entropy maps per pixel (Shannon H = -SUM p log p).
  - UFM GT projected into BEV for apple-to-apple comparisons (sparse dots and one-hot ray variant).

**Precise numeric/shape checklist you can quote in defense**
- Input image per-camera: (3, H_img, W_img) typically (3,256,704) after transforms.
- Student backbone intermediate feature (example): `intermediate_feats` = (B*N, 1024, 16, 44) for ResNet-50 stage used here.
- Teacher (DINOv2) encoder layer: commonly (1024, H_t, W_t) - layer index controlled by `use_encoder_layer` in `LoadDINOv2Features`.
- ConvNeXt teacher stage2 default: `extract_stage=2` -> ~384 channels and spatial (16,44) for input 256x704 (see `ConvNextTeacher.STAGE_CHANNELS`).
- Depth logits: (B*N, D=88, 16, 44) -> softmax -> expected depth per pixel and BEV projection.

**Where to find experiment results & which files to cite**
- Full results directory (many experiment subfolders): `work_dirs_full/allepochs_4_BS_LATEST` (inspect subfolders `full_24`, `full_25`, ...). Example: `work_dirs_full/allepochs_4_BS_LATEST/full_24/epoch_18.pth` and log: `work_dirs_full/allepochs_4_BS_LATEST/full_24/20260608_182702.log.json`.
- Your `my_results` JSON summaries also reference configs and checkpoints; see `my_results/*.json` for quick run metadata.

**Repro steps (short)**
1. Choose config in `projects/configs/flashocc/full/` (e.g. the variant for convnext or dinov2); examples live there.
2. Ensure DINOv2 precomputed features root and UFM depth root are accessible and paths set in dataset config.
3. Train with `tools/train.py CONFIG` (the script prints registered HEADS and logs whether `ImageDepthHead` is present). Use `--cfg-options` to override `convnext_teacher` or loss configs.
4. Visualize TB outputs (feature maps, depth BEV) - hooks generate `distill_mag`, `distill_cosine`, `depth_bev/*`.

**Notes & defense talking points (one-liners you can say on slides)**
- The distillation alignment normalizes feature vectors after spatial resizing, thereby focusing the loss on angular similarity rather than magnitude; channel projection is 1x1 conv, preserving spatial structure.
- UFM depth supervision is applied on the model's depth-logit distribution (softmax bins), letting the loss compare predicted probability mass to continuous depth GT via a binning-aware loss.
- ConvNeXt on-the-fly teacher avoids precomputing per-scene features; it reproduces exact image->feature mapping each step and allows higher-res teacher stages for visualization without changing training loss.
- `OccupancyLoggerHook` ensures array-valued IoU metrics are reduced to scalar mIoU before being written to TensorBoard - this reduces logging inconsistency for defense claims.

If you want, I can now:
- fill the Results table with exact numbers taken from `work_dirs_full/allepochs_4_BS_LATEST` runs, or
- add a short appendix with exact config snippets that set `distillation_loss`, `ufm_depth_loss`, `convnext_teacher` and example `build_loss` entries.

---
Generated: automated extraction from your repo (June 23, 2026). Ask me which section you want expanded first (numbers, configs, or TB screenshots).

--

## Expanded: step-by-step technical details (full defense)

This section drills into every step so you can explain it in a defense. Each subsection includes exact code citations you can open during the talk.

### 1) Data loading: exact keys, timestamps, flip handling
- DINOv2 features loader: implementation in [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L680-L740).
  - Timestamp format: UFM timestamps are converted to a microsecond string with six decimals by `_format_timestamp()` — example output: `1535489296547795.000000`.
  - Files: per-scene `.npz` files named like `{src}_to_{tgt}.npz` or flip-aware `{src}_to_{tgt}_flipped.npz` when `use_flip_features=True` (see `_find_matching_npz`).
  - Keys inside `.npz`: per-camera keys such as `{cam_name}/source_encoder_{L}` or `{cam_name}/target_encoder_{L}` (where `L` is `use_encoder_layer`). Loader returns `results['dinov2_features'] = {cam_name: feat}` and sets `results['dinov2_available']`.

- UFM depth loader: `LoadUFMDepth` in [projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1250-L1290).
  - Input files: `{timestamp_str}_{cam_name}_depth.npz` where `timestamp_str` is the formatted microsecond timestamp.
  - Preprocessing steps (code):
    1. Clip depth to [depth_min, depth_max] and mark invalid pixels.
    2. Resize nearest from raw (450×800) to model input (256×704).
    3. Downsample (nearest) to feature resolution: fH = input_H / downsample_factor, fW = input_W / downsample_factor. Default: downsample_factor=16 → fH=16, fW=44.
  - Return shapes: `depth_gt` stacked per camera → (N_cams, fH, fW) per sample; pipeline sets `results['ufm_depth_gt']`, `results['ufm_depth_valid']`, `results['ufm_depth_available']`.

Notes for flip augmentation: the loader supports swapping to `_flipped.npz` files and horizontally flipping the downsampled depth grid when camera flip is active — this explains why `use_flip_features` matters for DINOv2 and UFM paths.

### 2) Feature extraction: what the model returns and shapes you must memorize
- The student backbone and view transformer produce these items (see `extract_feat` usages in [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L520-L560)):
  - `img_feats`: list of BEV tensors; occupancy head uses `img_feats[0]` (shape `(B, C_bev, Dy, Dx)`).
  - `intermediate_feats`: ResNet intermediate used for distillation. Typical shape: `(B*N, C_s, fH, fW)`; example: `C_s=1024`, `fH=16`, `fW=44` for ResNet-50 and input 256×704.
  - `depth_logits`: `(B*N, D, fH, fW)` where `D` is depth-bin count (example `D=88`). Softmax over `D` → per-bin probabilities.
  - `depth` / `depth_feats`: format varies by view-transformer implementation; verify `img_view_transformer` attr for exact semantics.

Memorize these canonical shapes for talking points: input image per-camera `(3,256,704)`, student intermediate `(B*N,1024,16,44)`, depth logits `(B*N,88,16,44)`.

### 3) Distillation: exact alignment math (with code links)
All alignment and distillation logic lives in `BEVDetOCC`:
- `align_features_for_distillation(...)`: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L260-L360)
- `_align_stacked_for_distillation(...)` (ConvNeXt stacked path): [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L360-L460)

Step-by-step math (quoted lines mirror code):
1) Let student features S ∈ R^{B*N × C_s × H_s × W_s} and teacher features T ∈ R^{B*N × C_t × H_t × W_t} (after stacking per-camera).
2) Spatial interpolation (two modes):
   - If interpolate_student_to_teacher = True: S_resized = Interp(S, size=(H_t,W_t)), T_resized = T.
   - Else (default): T_resized = Interp(T, size=(H_s,W_s)), S_resized = S.
   - Implementation: F.interpolate(..., mode='bilinear', align_corners=False) (see code).

3) Channel-wise L2-normalization (optional): when normalize_in_alignment=True the code applies

$$
	ilde{T} = \frac{T_{resized}}{\|T_{resized}\|_2},\qquad
	ilde{S} = \frac{S_{resized}}{\|S_{resized}\|_2}
$$

where the norm is computed across channels for each spatial position: for a pixel at (n,y,x),

$$\|V\|_2 = \sqrt{\sum_{c} V_{c,y,x}^2 + \epsilon}$$

(See use of `F.normalize(..., p=2, dim=1)` in the code.)

4) Channel projection (if C_s != C_t): a 1×1 conv is used to map student channels → teacher channels (or vice versa for ConvNeXt teacher-to-student mode). In code this is `nn.Conv2d(C_s, C_t, 1, bias=False)` and is Xavier-initialized. (See channel project creation in `__init__` and lazy creation in `align_features_for_distillation`.)

5) Final aligned tensors: S_aligned, T_aligned ∈ R^{B*N × C_align × H_target × W_target}.

Loss call (DINOv2 path):
  - `loss_distill = self.distillation_loss(S_aligned, T_aligned)` — `distillation_loss` is built by `build_loss(...)` from config (see `BEVDetOCC.__init__`).
  - Common practical choice: cosine-loss computed as

$$
L_{cos} = 1 - \frac{1}{M}\sum_{i=1}^M \langle s_i, t_i\rangle
$$

where $s_i,t_i$ are unit-normalized channel vectors at each spatial location across the batch and $M$ is number of considered spatial elements (see typical `loss_distill` implementations in your `configs`). The code is agnostic — it delegates to `build_loss`.

ConvNeXt path differences:
- Teacher is run on flattened images (B*N,3,H,W) via `ConvNextTeacher` ([projects/mmdet3d_plugin/models/utils/convnext_teacher.py](projects/mmdet3d_plugin/models/utils/convnext_teacher.py#L1-L40)).
- `_align_stacked_for_distillation` handles separate channel-projection variables for convnext (student-side vs teacher-side) and renormalizes after projection to keep dot-products bounded.

### 4) UFM depth distillation: exact input, expected-depth math and loss call
- Input:
  - `depth_logits` ∈ R^{B*N × D × fH × fW} (model output)
  - `depth_gt` ∈ R^{B*N × fH × fW} (meters from `LoadUFMDepth`)
  - `depth_valid` ∈ {0,1}^{B*N × fH × fW}

- Expected depth per pixel computed by the model (for visualization or regression) is:

$$
p_{k}(y,x) = \mathrm{softmax}(depth\, logits)_{k,y,x}
$$
$$
E[d]_{y,x} = \sum_{k=1}^{D} p_k(y,x) \cdot c_k
$$

where $c_k$ are depth bin centers. The code computes `depth_probs = softmax(depth_logits, dim=1)` and `exp_d` as a weighted sum of `bin_centers` (see `DepthBEVVisHook` for expected-depth computation).

- Loss call in code: `loss_ufm_depth = self.ufm_depth_loss(depth_logits, depth_gt, depth_valid)` (see `forward_train` in [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L720-L820)).
  - Typical UFM depth loss implementations are either cross-entropy over bins (one-hot target bin at GT depth) or a bin-aware regression/KL; the exact formula depends on config (the model delegates to `build_loss(...)`).

Masking: the loss receives `depth_valid` so implementations should apply mask: only valid pixels contribute. In the code the mask is passed directly to the loss builder.

### 5) Hooks: what each TensorBoard image encodes and how it's computed
- `FeatureMapVisHook` — file: [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L120-L240)
  - L2-magnitude heatmap: reduce channels with `feat.norm(dim=1)` → (N,H,W); normalized to [0,1].
  - Cosine-similarity maps: compute L2-normalized features then dot product with query pixel feature across channels → (N,H,W) in [-1,1] → (N,H,W) in [0,1]. This visualizes semantic attention.
  - PCA-RGB: per-image top-3 PCA of channel vectors → three-channel RGB image. The teacher PCA is cached to keep colors stable across epochs.
  - The hook also logs `distill/vis_info` text containing `student_shape` and `teacher_shape` so you can cite the exact tensor shapes.

- `DepthBEVVisHook` — file: [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L520-L700)
  - BEV ray activation: project `depth_probs` into BEV grid using ego-space coordinates returned by `img_view_transformer.get_ego_coor(...)` and `scatter_add_` to create a top-down heatmap.
  - Expected depth per-camera: compute `exp_d` (see formula above), normalize, overlay on raw images.
  - Depth entropy: compute $H = -\sum_k p_k \log p_k$ per pixel and show as a confidence/uncertainty map.

### 6) Layers, channels and exact code links to where they are chosen
- Student ResNet stage feature used for distillation: `intermediate_feats` created in `BEVDet.extract_feat` and returned to `forward_train` (see [projects/mmdet3d_plugin/models/detectors/bevdet.py](projects/mmdet3d_plugin/models/detectors/bevdet.py#L1-L30) and the unpacking in `BEVDetOCC.forward_train` at [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L520-L560)).
- ConvNeXt teacher channels & stages: `ConvNextTeacher.STAGE_CHANNELS = {0:96,1:192,2:384,3:768}` at [projects/mmdet3d_plugin/models/utils/convnext_teacher.py](projects/mmdet3d_plugin/models/utils/convnext_teacher.py#L1-L40). `extract_stage` selects which stage's features to use.
- Channel alignment convs are created in `BEVDetOCC.__init__` and optionally lazily in `_align` code paths; see creation and prints at [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L100-L150) and lazy creation in `[...#L320-L360]`.

### 7) Loss table (call-site + masked reductions) — quick formulas you can recite
- `loss_distill` (DINOv2 path): call-site: `loss_distill = self.distillation_loss(student_aligned, teacher_aligned)` — code: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L720-L760).
  - If configured as cosine loss: $L = 1 - \mathrm{mean}(\langle s, t\rangle)$ where $s,t$ L2-normalized.
- `loss_convnext_distill` (ConvNeXt on-the-fly path): call-site: `loss_convnext = self.distillation_loss(student_aligned_c, teacher_aligned_c)` — code: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L780-L860).
- `loss_ufm_depth`: call-site: `loss_ufm_depth = self.ufm_depth_loss(depth_logits, depth_gt, depth_valid)` — code: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L820-L900).
  - Example CE-bin formula (if used):

$$
L_{ufm} = -\frac{1}{\sum m}\sum_{y,x} m(y,x) \sum_{k} [y_{k}(y,x) \log p_k(y,x)]
$$

where $m(y,x)$ is the valid-mask and $y_k$ is the one-hot target bin index for the GT depth. Replace with KL/regression if your `ufm_depth_loss` config uses a different loss.

### 8) Repro commands and config snippets (minimal)
1. Run training (example):

```bash
python tools/train.py projects/configs/flashocc/full/24-flashocc-r50-full-distill-convnext-base.py \
  --work-dir work_dirs_full/full_24 --cfg-options seed=0
```

2. Example config flags to enable ConvNeXt on-the-fly teacher (add/override in config):

```python
model = dict(
  type='BEVDetOCC',
  convnext_teacher=dict(model_name='facebook/dinov3-convnext-small-pretrain-lvd1689m', extract_stage=2),
  convnext_student_channels=1024,
  convnext_teacher_channels=384,
  distillation_loss=dict(type='CosineSimilarityLoss', loss_weight=1.0),
  ufm_depth_loss=None,
)
```

3. Example flags for UFM depth distillation only:

```python
model['ufm_depth_loss'] = dict(type='UFMDepthCELoss', loss_weight=1.0)
model['distillation_loss'] = None
```

4. Visualize TB: run tensorboard pointing to `work_dirs_full/.../tf_logs` and inspect tags `distill_mag`, `distill_cosine`, `depth_bev`.

---

Progress update: I expanded `doc/experiment_report.md` with full step-by-step technical detail, math, and exact code links. Next I'll extract numeric experiment results from `work_dirs_full/allepochs_4_BS_LATEST` and populate a results table (todo id 8). Proceed? 
