# Hooks Internals: Visualization & Logging

Defense-ready explanation of how FlashOcc's custom hooks capture and visualize distillation and depth during training. Two main hooks covered: `FeatureMapVisHook` and `DepthBEVVisHook`.

---

## A. `FeatureMapVisHook` — Feature Map Visualization

### Purpose
Logs per-epoch TensorBoard images showing student vs teacher aligned features in three modes:
1. **L2-norm magnitude heatmaps** — "where is the network excited?"
2. **Cosine-similarity maps** — "semantic attention for query pixels"
3. **PCA-RGB** — "preserved structure decomposition"

Plus raw camera images for reference.

Code: [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L120-L620).

### Initialization Config
```python
dict(
    type='FeatureMapVisHook',
    reduction='l2',              # 'l2' or 'mean' for magnitude heatmap
    interval_epochs=1,           # log every N epochs
    max_cams=6,                  # number of cameras to visualize
    query_points=[               # relative (y, x) in [0,1] for cosine queries
        (0.5, 0.5),  # center
        (0.3, 0.3),
        (0.7, 0.7),
        (0.3, 0.7),
        (0.7, 0.3),
    ],
    zoom_factor=8,               # optional zoom (e.g. 2× or 8×) for details
)
```

### Feature Capture Mechanism

**When are features captured?**
- During first training batch of epoch 0, the hook sets `model._capture_vis = True`
- `align_features_for_distillation` sees this flag and stores aligned features in `model._vis_cache`
- After that epoch, the hook freezes this scene (frozen reference) and reuses it every subsequent epoch

**Why freeze a reference?**
- Ensures you're watching the same scene evolve across epochs, not different batches
- Shows training progress clearly without batch-to-batch visual noise

Code (capture): [custom_hooks.py#L453-L480], (freeze): [custom_hooks.py#L507-L545].

### Data in `_vis_cache`

After `align_features_for_distillation` populates it:
```python
model._vis_cache = {
    'student': tensor(N, C, H, W),           # (6, 1024, 16, 44) e.g.
    'teacher': tensor(N, C, H, W),           # (6, 1024, 16, 44) e.g.
    'cams': ['cam0', 'cam1', ..., 'cam5'],  # camera names for labeling
    'raw_imgs': tensor(N, 3, H_img, W_img),  # denormalized image inputs
    'interpolate_student_to_teacher': bool,  # config flag
    'normalize_in_alignment': bool,          # config flag
    'dinov2_feats_cpu': {...},               # DINOv2 dict (frozen)
    'img_inputs_cpu': [...],                 # raw images (frozen)
    'cam_names_list': [...]                  # camera list (frozen)
}
```

All on CPU (float32) for storage efficiency.

### Visualization Mode 1: L2-Norm Magnitude Heatmap

**Computation per feature tensor**:
1. Reduce channels via L2 norm: `feat.norm(dim=1)` → shape `(N, H, W)`
   - For each spatial position (n, y, x), compute: $\|f\|_2 = \sqrt{\sum_c f_{c,y,x}^2}$
   - Result: per-pixel scalar magnitude

2. Normalize per-sample to [0, 1]:
   ```python
   for n in range(N):
       mag_n = mag[n]
       min_v, max_v = mag_n.min(), mag_n.max()
       mag_n = (mag_n - min_v) / (max_v - min_v + 1e-6)
   ```

3. Apply viridis colormap (dark blue = low, yellow = high) → `(N, 3, H, W)` RGB

4. Tile horizontally (side-by-side cameras with white padding) → `(3, H, N*W + gaps)`

5. Stack student (top) and teacher (bottom) with vertical padding → final grid

**Interpretation**:
- Bright yellow regions: high magnitude features (confident activations)
- Dark blue regions: low magnitude (weak or suppressed features)
- Consistency between student and teacher → good distillation

Code: [custom_hooks.py#L573-L597].

### Visualization Mode 2: Cosine-Similarity Maps

**Query point selection**:
- Pre-defined relative coordinates: `[(0.5, 0.5), (0.3, 0.3), ..., (0.7, 0.3)]`
- Converted to pixel indices: `qy = int(ry * (H-1))`, `qx = int(rx * (W-1))`

**Computation for one query pixel**:
1. L2-normalize feature tensor: `f_norm = F.normalize(f, p=2, dim=1)` → unit-norm per channel
2. Extract query feature vector: `q = f_norm[:, :, qy, qx]` → shape `(N, C)` (one per camera)
3. Compute dot product across channels at all spatial positions:
   ```python
   sim = (f_norm * q.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # (N, H, W) in [-1, 1]
   ```
   - This gives cosine similarity (since vectors are unit-norm)
   - High similarity (yellow) = pixels semantically similar to query
   - Low similarity (blue) = dissimilar pixels

4. Map [-1, 1] → [0, 1], apply viridis, mark query with red crosshair

5. Tile, stack student/teacher, output to TB

**Interpretation**:
- This is the DINOv2-style "semantic matching" view
- Yellow blobs around query pixel show pixels the model thinks are semantically related
- Consistent patterns in student and teacher → good semantic alignment

Code: [custom_hooks.py#L606-L644].

### Visualization Mode 3: PCA-RGB

**Purpose**: preserve 3D structure (channel correlations) rather than reducing to a scalar magnitude

**Computation per feature tensor**:
1. Per-image (across all channels):
   - Center the feature matrix: subtract mean across all channels
   - Run PCA via `torch.pca_lowrank(feat_flat.T, q=3)` to get top-3 principal components
   - Project flattened channels onto top-3 PCs: `proj = feat_flat.T @ V` → shape `(H*W, 3)`
   - Reshape back: `(3, H, W)`

2. Normalize each of the 3 components to [0, 1] independently

3. Treat as RGB image → `(3, H, W)` ∈ [0,1]

**Interpretation**:
- Each RGB pixel encodes the projection onto the 3 most-varying channel directions
- Preserves channel structure better than L2-norm
- Smooth color transitions = correlated channels; sharp boundaries = uncorrelated
- Student and teacher PCA should show similar structure if distillation is working

**Teacher PCA caching**:
- After first epoch, teacher PCA is cached in `_frozen_ref`
- Subsequent epochs reuse cached teacher PCA
- Ensures colors stay consistent across epochs (pca_lowrank is randomized)

Code: [custom_hooks.py#L227-L263], (caching) [custom_hooks.py#L656-L660].

### Output to TensorBoard

For each epoch (when `runner.epoch % interval_epochs == 0`):
- `distill_mag/all_cams_student_top__teacher_bottom` — magnitude grid
- `distill_cosine/query_{idx}_y{qy}_x{qx}__student_top__teacher_bottom` — per query point
- `distill_pca/all_cams_student_top__teacher_bottom` — PCA grid
- `distill_raw/all_cams_raw_input` — denormalized camera images
- `distill_mag/raw_student_teacher_rows` — combined raw | student | teacher grid
- `distill/vis_info` (text) — metadata: shapes, config flags, query points

Example text log:
```
cams=['cam0', ..., 'cam5'] | student_shape=(6, 1024, 16, 44) | 
teacher_shape=(6, 1024, 16, 44) | interp_student_to_teacher=False | 
normalize_in_alignment=True | convnext_vis_stage_for_tb=NA | reduction=l2
```

Code (logging): [custom_hooks.py#L680-L714].

---

## B. `DepthBEVVisHook` — BEV Depth Visualization

### Purpose
Projects the model's depth predictions and UFM ground-truth into a top-down BEV (bird's-eye view) grid. Visualizes three types of maps:
1. **BEV ray activation** — depth probability mass scattered into BEV space
2. **Expected depth per camera** — weighted mean depth (meters) as a colormap
3. **Depth entropy per camera** — uncertainty/confidence as a colormap

Code: [projects/mmdet3d_plugin/models/utils/custom_hooks.py](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L810-L1300).

### Initialization Config
```python
dict(
    type='DepthBEVVisHook',
    interval_epochs=1,
    grid_config=dict(
        x=[-40.0, 40.0, 0.4],      # [min, max, step] in meters
        y=[-40.0, 40.0, 0.4],
        depth=[1.0, 45.0, 0.5],
    ),
    bev_size=200,                  # BEV grid resolution (cells per axis)
)
```

### Geometric Transformation: Depth Logits → BEV

**Input shapes at visualization time**:
- `depth_logits`: `(B*N, D, fH, fW)` — e.g., `(6, 88, 16, 44)` (raw logits over 88 depth bins)
- `depth_probs`: softmax of logits → `(B*N, D, fH, fW)` (probabilities per bin per pixel)
- `ego_coor`: `(B*N, D, fH, fW, 3)` — ego-space (X, Y, Z) for each frustum point
  - Generated by `img_view_transformer.get_ego_coor(...)`
  - For each pixel (y, x) and each depth bin d, stores the 3D point in ego frame

**BEV projection via `_depth_probs_to_bev`**:
1. For each frustum point, map ego (X, Y) → BEV cell index:
   ```python
   bev_x = floor((ego_X - grid_x_min) / grid_x_res)  # e.g., floor((5.2 - (-40)) / 0.4) = 113
   bev_y = floor((ego_Y - grid_y_min) / grid_y_res)
   ```

2. Scatter depth probability mass: for valid BEV cells, accumulate probabilities:
   ```python
   bev_map[bev_x, bev_y] += depth_probs[b_idx, d, y, x]
   ```
   - Result: `(B, bev_size, bev_size)` tensor

3. Normalize per-sample to [0, 1] by max

**Interpretation**:
- Bright regions (yellow) = model concentrates depth probability there (confident prediction)
- Dark regions (blue) = model is uncertain
- Compact dots near real surfaces (after training) = good depth prediction
- Diffuse smears (early training) = uncertain depth

Code: [custom_hooks.py#L924-L950].

### Expected Depth Computation

For each camera, compute weighted mean depth at each pixel:
$$E[d]_{y,x} = \sum_{k=0}^{D-1} p_k(y,x) \cdot c_k$$

where:
- $p_k(y,x)$ is softmax probability of bin k at pixel (y,x)
- $c_k$ is bin center depth (e.g., 1.25m for bin 0, 1.75m for bin 1, etc.)

**Computation**:
```python
bin_centers = torch.linspace(depth_min, depth_max, num_bins)  # (D,)
exp_depth = (depth_probs * bin_centers.view(1,D,1,1)).sum(dim=1)  # (B, fH, fW)
```

Result: `(B, fH, fW)` tensor with per-pixel expected depth in meters.

**Visualization**:
- Normalize to [0, 1]: `exp_d_norm = (exp_d - depth_min) / (depth_max - depth_min)`
- Apply viridis: dark-blue (near 1m) → yellow (far 45m)
- Overlay on camera image (resized to match feature resolution)

Code: [custom_hooks.py#L952-L980].

### Depth Entropy (Uncertainty) Computation

Shannon entropy per pixel:
$$H_{y,x} = -\sum_{k=0}^{D-1} p_k(y,x) \log p_k(y,x)$$

**Interpretation**:
- High entropy (yellow) = uncertain (many bins have non-negligible probability)
- Low entropy (blue) = confident (one bin dominates)

**Computation**:
```python
entropy = -(depth_probs * torch.log(depth_probs + 1e-8)).sum(dim=1)  # (B, fH, fW)
```

Code: [custom_hooks.py#L982-L1000].

### UFM Ground-Truth Projection

If UFM depth GT is available:
1. Convert UFM GT depth (meters) → bin index: `bin_idx = floor((d_gt - d_min) / bin_size)`
2. Get ego-space 3D point from `ego_coor[..., bin_idx, y, x]`
3. Project to BEV cell: `bev_x = floor((ego_X - x_min) / x_res)`, etc.
4. Place GT as sparse points (one per valid pixel) in BEV map
5. Optionally dilate with max-pool (5×5 kernel) so sparse points are visible as small dots

**Interpretation**:
- Sparse blue dots = where UFM has valid triangulated depth
- Comparing predicted BEV ray activation (dense) vs UFM GT (sparse) shows quality

Code: [custom_hooks.py#L1008-L1050].

### Frozen Reference Scene

Like `FeatureMapVisHook`, the first batch is frozen and reused every epoch:
1. Capture raw images and depth_logits at epoch 0
2. Store in `_frozen_ref` dict (on CPU)
3. Every subsequent epoch, reload from `_frozen_ref` and run forward pass
4. Ensures same scene is visualized throughout training

Code: [custom_hooks.py#L1127-L1200].

### Output to TensorBoard

For each epoch:
- `depth_bev/ray_activation_student_with_ufm_gt` — density heatmap (predicted vs GT)
- `depth_bev/expected_depth_per_camera_{cam}` — expected depth colormaps per camera
- `depth_bev/entropy_per_camera_{cam}` — entropy colormaps per camera
- `depth_bev/raw_depth_overlay_{cam}` — expected depth overlaid on raw images

Example combined grid:
```
[Raw image row] [Expected depth] [Entropy map]
[BEV ray activation] [BEV GT dots]
```

Code: [custom_hooks.py#L1228-L1300].

---

## C. Data Flow Summary

**FeatureMapVisHook**:
```
align_features_for_distillation (forward_train)
  ↓ sets model._capture_vis = True
  ↓ stores in model._vis_cache
FeatureMapVisHook.after_train_iter()
  ↓ reads model._vis_cache
  ↓ reduces features (L2-norm, cosine-sim, PCA)
  ↓ colorizes and tiles
  ↓ writes to TensorBoard
```

**DepthBEVVisHook**:
```
extract_feat (forward_train) → depth_logits, ego_coor
DepthBEVVisHook.before_train_epoch() or after_train_iter()
  ↓ runs forward on frozen scene
  ↓ gets depth_logits, ego_coor
  ↓ computes depth_probs (softmax)
  ↓ projects to BEV (scatter)
  ↓ computes expected depth, entropy
  ↓ writes to TensorBoard
```

---

## D. Key Tensor Shapes to Cite

- Student after alignment: `(N, C_s, target_h, target_w)` e.g. `(6, 1024, 16, 44)`
- Teacher after alignment: `(N, C_t, target_h, target_w)` e.g. `(6, 1024, 16, 44)` (or 384ch if ConvNeXt)
- Depth logits: `(B*N, D, fH, fW)` e.g. `(6, 88, 16, 44)`
- Depth probs (softmax): `(B*N, D, fH, fW)` e.g. `(6, 88, 16, 44)`
- Expected depth: `(B*N, fH, fW)` e.g. `(6, 16, 44)` — in meters
- Entropy map: `(B*N, fH, fW)` e.g. `(6, 16, 44)` — in bits (nats)
- BEV ray activation: `(B, bev_size, bev_size)` e.g. `(1, 200, 200)`

---

## E. Summary for Defense

When asked "what do your visualizations show?":

1. **L2-norm heatmap**: Magnitude of feature activations per pixel; bright = excited, dark = suppressed.
2. **Cosine-similarity map**: Semantic matching per query pixel; yellow pixels are semantically similar to query.
3. **PCA-RGB**: Preserves channel structure; helps verify that student and teacher decompose features similarly.
4. **BEV ray activation**: Depth probability mass projected top-down; compact dots = confident, diffuse = uncertain.
5. **Expected depth**: Weighted mean depth per pixel in meters, colorized.
6. **Entropy**: Shannon entropy per pixel; low = confident, high = uncertain.

All logged to TensorBoard at configurable intervals (default: every epoch).

Code to cite:
- FeatureMapVisHook: [custom_hooks.py#L120-L620]
- DepthBEVVisHook: [custom_hooks.py#L810-L1300]
- Magnitude heatmap: [custom_hooks.py#L573-L597]
- Cosine-similarity: [custom_hooks.py#L606-L644]
- PCA-RGB: [custom_hooks.py#L227-L263]
- BEV projection: [custom_hooks.py#L924-L950]
- Expected depth: [custom_hooks.py#L952-L980]
- Entropy: [custom_hooks.py#L982-L1000]

---

*Generated: automated extraction from repo (June 23, 2026).*
