# UFM Depth Pipeline — Raw NPZ → Model → Loss (Detailed)

This file documents the exact UFM depth processing chain used by FlashOcc, suitable for a thesis defense. It mirrors the code and cites exact locations.

## A. NPZ file format
- Path pattern: `{ufm_depth_root}/{scene_name}/{timestamp_str}_{cam_name}_depth.npz`
- Keys inside `.npz`:
  - `depth`: (450, 800) float32 — per-pixel depth in meters.
  - `valid`: (450, 800) bool/uint8 — True where triangulation produced a depth.
- Code reference: `data = np.load(depth_file); depth = data['depth']; valid = data['valid']` ([projects/mmdet3d_plugin/datasets/pipelines/loading.py](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1126-L1130)).

## B. Preprocessing (`LoadUFMDepth._preprocess_depth`)
Steps applied per camera (exact code in loading.py):
1. Clip out-of-range depths and invalidate them:
   - `valid = valid & (depth >= depth_min) & (depth <= depth_max)`
   - `depth = np.clip(depth, depth_min, depth_max)`
2. Resize nearest: (450,800) -> input size (256,704) with `cv2.resize(..., INTER_NEAREST)` → `depth_resized` (256,704), `valid_resized` (256,704).
3. Downsample nearest: (256,704) -> (16,44) using `cv2.resize(..., INTER_NEAREST)` → `depth_down` (16,44), `valid_down` (16,44).
4. Horizontal flip (if camera flip): `depth_down = depth_down[:, ::-1]`.

Reference: [projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1002-L1036].

## C. Pipeline outputs (what dataset pipeline returns)
- `results['ufm_depth_gt']` = `depth_gt` with shape (N_cams, 16, 44) (numpy array).
- `results['ufm_depth_valid']` = `valid_gt` with shape (N_cams, 16, 44) (numpy bool array).
- `results['ufm_depth_available']` = boolean flag if any camera had a file.

Reference: stacking code in `LoadUFMDepth` ([loading.py#L1168-L1176]).

## D. Model ingestion (BEVDetOCC.forward_train)
- The model fetches `depth_gt` and `depth_valid` from `kwargs`:
  - `depth_gt = kwargs.get('ufm_depth_gt')`
  - `depth_valid = kwargs.get('ufm_depth_valid')`
- Possible shapes on entry:
  - `(B, 6, 16, 44)` (per-batch stack)
  - `(B*6, 16, 44)` (already flattened)
- The model converts numpy arrays to tensors and moves them to `device`, then reshapes to `(B*6, 16, 44)` when needed.

Reference: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L744-L800].

## E. Model predictions consumed by the loss
- FlashOcc depth prediction: `depth_logits` with shape `(B*6, D, 16, 44)` where typical `D=88`.
- These logits are raw (not softmaxed) and feed the UFM loss.

Reference: comment and usage in `bevdet_occ.py` around the UFM loss call.

## F. UFMDepthDistillationLoss: exact algorithm
See: [projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py](projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py#L1-L220).

Algorithm steps (literal):
1. Move `depth_gt_meters` and `valid_mask` to device, cast to float/bool.
2. Count valid pixels: `num_valid = valid_mask.sum().item()`; if `num_valid < min_valid_pixels` return zero loss.
3. Convert meters -> bin index:
   - `bin_size = (depth_max - depth_min) / num_bins` (default = 0.5m)
   - `bin_indices = ((depth_gt_meters - depth_min) / bin_size).long()`
   - `bin_indices = bin_indices.clamp(0, num_bins-1)`
4. If `use_kl_gaussian`:
   - Build soft Gaussian target per pixel centered on `bin_indices` with std `kl_sigma_bins` and compute KL(target || pred) using `log_softmax(depth_logits)`.
   - Average over valid pixels.
5. Else (default hard CE):
   - Set `bin_indices[~valid_mask] = -1` and call:

```py
loss = F.cross_entropy(
    depth_logits,     # (B*6, D, 16, 44)
    bin_indices,      # (B*6, 16, 44) with -1 for invalid
    ignore_index=-1,
    reduction='mean'
)
```

6. Return `loss_weight * loss`.

## G. Masking and aggregation semantics (for exam questions)
- `ignore_index=-1` ensures invalid UFM pixels do not contribute to the mean in CE mode.
- KL mode explicitly multiplies by `valid_mask.float()` and divides by `valid_mask.sum()` giving numerically identical semantics.
- The loss is skipped if too few valid pixels are present (guard against noisy UFM data).

## H. Example numeric trace (speak this aloud)
- NPZ: `depth[450,800]` has 3.2 at image pixel (200,100).
- After resize→downsample, that supports feature pixel (8,20) with value 3.2.
- Binning: `(3.2-1.0)/0.5 = 4.4` → floor → target bin 4.
- `depth_logits[:,4,8,20]` should be high; else CE loss punishes it.

---

Files cited for proof during Q&A:
- Loader: [projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1108-L1144]
- Forward: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L744-L800]
- Loss: [projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py#L1-L220]


*Generated: automated extraction from repo (June 23, 2026).*