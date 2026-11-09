# Distillation Alignment Pipeline — Feature Stack → Interpolate → Normalize → Project → Loss

Defense-ready walkthrough of how FlashOcc aligns student and teacher features before computing distillation loss. Two paths covered: DINOv2 (precomputed) and ConvNeXt (on-the-fly).

---

## A. DINOv2 Precomputed Path

### Step 1: Input features arrive at `align_features_for_distillation`
- **Student input**: `student_feat` shape `(B*N, C_s, H_s, W_s)` 
  - Example: `(6, 1024, 16, 44)` — ResNet-50 backbone stage2 output.
  - From `BEVDetOCC.extract_feat()` → `intermediate_feats`.
- **Teacher input**: `teacher_feat_dict` = dict mapping camera names to feature tensors
  - Example: `{'cam0': tensor(C_t, H_t, W_t), 'cam1': tensor(...), ...}`
  - From `LoadDINOv2Features` pipeline stage.
- **Camera list**: `cam_names` = list of camera name strings (used to iterate dict and determine batch structure).

Code reference: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L263-L280).

### Step 2: Stack teacher features per-camera into a single tensor
For each camera name in `cam_names`:
- Fetch `cam_feat = teacher_feat_dict[cam_name]` 
- Move to same device as student: `cam_feat = cam_feat.to(device)`
- Stack all cameras: `teacher_stacked = torch.stack(teacher_feats, dim=0)` → shape `(N, C_t, H_t, W_t)`
- Replicate for batch if `B > 1`: unsqueeze and repeat, then reshape to `(B*N, C_t, H_t, W_t)`.

Example: 6 cameras × (1024, 28, 44) each → stacked to (6, 1024, 28, 44) → replicated if B=2 → (12, 1024, 28, 44).

Code: [bevdet_occ.py#L283-L309].

### Step 3: Choose spatial alignment mode

Two mutually exclusive options (controlled by `self.interpolate_student_to_teacher`):

**Option A (RARE): Interpolate Student → Teacher resolution**
- `target_h, target_w = H_t, W_t` (teacher's resolution)
- `student_resized = F.interpolate(student_feat, size=(H_t, W_t), mode='bilinear', align_corners=False)`
- `teacher_resized = teacher_stacked` (no resize)
- Result: both are now `(B*N, C_s/C_t, H_t, W_t)`

**Option B (DEFAULT): Interpolate Teacher → Student resolution**
- `target_h, target_w = H_s, W_s` (student's resolution)
- `teacher_resized = F.interpolate(teacher_stacked, size=(H_s, W_s), mode='bilinear', align_corners=False)`
- `student_resized = student_feat` (no resize)
- Result: both are now `(B*N, C_s/C_t, H_s, W_s)`

Code: [bevdet_occ.py#L314-L329].

**Why B is default**: Teacher (DINOv2) is often smaller spatial res (~28×44) than student (~16×44 after ResNet spatial reduction). Interpolating teacher to student is cheaper and avoids upsampling CNN features.

### Step 4: L2-normalization (optional, per-channel)

When `self.normalize_in_alignment=True`:
- For each tensor (resized student & teacher), compute `F.normalize(tensor, p=2, dim=1)`
- This normalizes across channels at each spatial position: each pixel's feature vector becomes unit-norm
- Formula (per pixel at n,y,x):

$$\tilde{v}_{c,y,x} = \frac{v_{c,y,x}}{\sqrt{\sum_{c} v_{c,y,x}^2 + \epsilon}}$$

Result: student and teacher features now have bounded L2 norm (~1.0 each).

Code: [bevdet_occ.py#L334-L339].

**Why normalize**: Focuses distillation loss on angular/cosine similarity instead of magnitude. Prevents training from being dominated by students/teachers with extreme feature scales.

### Step 5: Channel projection (if C_s ≠ C_t)

If student and teacher have different channel counts:
- Create 1×1 conv: `nn.Conv2d(C_s, C_t, 1, bias=False)` and Xavier-initialize
- Apply to student: `student_aligned = self.channel_proj(student_normalized)`
- Teacher remains unchanged: `teacher_aligned = teacher_normalized`

Example: student=1024ch, teacher=1024ch → no projection needed.
Example: student=1024ch, teacher=512ch → project student to 512ch.

Code: [bevdet_occ.py#L344-L356].

**Why 1×1 conv**: Preserves spatial structure (each pixel's channels map independently). Bias=False keeps parameters minimal.

### Step 6: Output shapes and ready for loss

Final shapes after alignment:
- `student_aligned`: `(B*N, C_aligned, target_h, target_w)`
- `teacher_aligned`: `(B*N, C_aligned, target_h, target_w)` (same spatial and channel dims)

Example: both `(6, 1024, 16, 44)`.

Passed directly to loss builder:
```python
loss_distill = self.distillation_loss(student_aligned, teacher_aligned)
```

Code: [bevdet_occ.py#L682-L698].

---

## B. ConvNeXt On-The-Fly Path

### Overview
Unlike DINOv2 (precomputed dict), ConvNeXt runs in real-time. Different method signature: `_align_stacked_for_distillation(student_feat, teacher_feat_stacked)`.

Code reference: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L357-L460).

### Step 1: Inputs
- **Student**: `(B*N, C_s, H_s, W_s)` — same as DINOv2 path
- **Teacher**: `(B*N, C_t, H_t, W_t)` — output of `ConvNextTeacher.forward_stage(imgs_flat)`
- Both already on same device and batch-stacked (no per-camera dict)

### Step 2: Spatial alignment (identical to DINOv2)
- If `interpolate_student_to_teacher=True`: interpolate student to teacher's spatial res
- Else (default): interpolate teacher to student's spatial res
- Both use `F.interpolate(..., mode='bilinear', align_corners=False)`

Code: [bevdet_occ.py#L427-L439].

### Step 3: L2-normalization (identical to DINOv2)
- If `normalize_in_alignment=True`: apply `F.normalize(..., p=2, dim=1)` to both
- Normalizes across channels per spatial position

Code: [bevdet_occ.py#L441-L447].

### Step 4: Channel projection (ConvNeXt-specific logic)

Unlike DINOv2, ConvNeXt has a config flag `self.convnext_channel_align` with two modes:

**Mode 1: `teacher_to_student` (less common)**
- Project teacher channels C_t → C_s (student channels)
- Use `self.channel_proj_convnext_teacher` (1×1 conv)
- After projection, re-normalize to keep dot-products bounded
- Result: `teacher_aligned` (after proj & renorm), `student_aligned` (unchanged)

**Mode 2: `student_to_teacher` (default)**
- Project student channels C_s → C_t (teacher channels)
- Use `self.channel_proj_convnext` (1×1 conv)
- After projection, re-normalize
- Result: `student_aligned` (after proj & renorm), `teacher_aligned` (unchanged)

Code: [bevdet_occ.py#L449-L491].

**Critical detail**: After any linear transformation (1×1 conv), re-normalize if `normalize_in_alignment=True`. This ensures the projected feature vectors stay unit-norm, keeping the dot product in the loss bounded (e.g. cosine loss stays in [-1,1]).

### Step 5: Output shapes
- `student_aligned`: `(B*N, C_t, target_h, target_w)` (same C after projection)
- `teacher_aligned`: `(B*N, C_t, target_h, target_w)`

Passed to loss:
```python
loss_convnext_distill = self.distillation_loss(student_aligned, teacher_aligned)
```

Code: [bevdet_occ.py#L717-L789].

---

## C. Exact Tensor Shape Example (Concrete Numbers)

Suppose:
- Batch size B=2, num cameras N=6 → B*N=12
- Student ResNet intermediate: C_s=1024, H_s=16, W_s=44
- Teacher DINOv2: C_t=1024, H_t=28, W_t=44
- Config: `interpolate_student_to_teacher=False` (default), `normalize_in_alignment=True`

**After Step 2 (stacking teacher per-camera and batching)**
- `teacher_stacked`: (12, 1024, 28, 44)

**After Step 3 (spatial interpolation, teacher → student)**
- `student_resized`: (12, 1024, 16, 44) — unchanged
- `teacher_resized`: (12, 1024, 16, 44) — interpolated from (28, 44)

**After Step 4 (L2 normalization)**
- `student_normalized`: (12, 1024, 16, 44) — each pixel now unit-norm
- `teacher_normalized`: (12, 1024, 16, 44) — each pixel now unit-norm

**After Step 5 (channel projection, C_s=C_t so skipped)**
- `student_aligned`: (12, 1024, 16, 44) — no projection needed
- `teacher_aligned`: (12, 1024, 16, 44) — no projection needed

**Ready for loss**:
```python
loss_distill = self.distillation_loss(student_aligned, teacher_aligned)
# Both (12, 1024, 16, 44), cosine loss computed element-wise and reduced to scalar
```

---

## D. Distillation Loss Call Sites

### DINOv2 path
- Forward code: [bevdet_occ.py#L682-L698]
- Loss instantiation: `self.distillation_loss` built in `__init__` via `build_loss(...)` from config

Example config:
```python
model = dict(
    distillation_loss=dict(
        type='CosineSimilarityLoss',  # or 'MSELoss', 'KLDivergence', etc.
        loss_weight=1.0
    )
)
```

### ConvNeXt path
- Forward code: [bevdet_occ.py#L717-L789]
- Uses same `self.distillation_loss` builder (can mix both paths)
- Example config:
```python
model = dict(
    convnext_teacher=dict(model_name='facebook/...', extract_stage=2),
    distillation_loss=dict(type='CosineSimilarityLoss', loss_weight=1.0),
    convnext_student_channels=1024,   # must match student intermediate
    convnext_teacher_channels=384,     # must match teacher stage output
)
```

---

## E. Key Configuration Parameters

- `interpolate_student_to_teacher` (bool): If True, interpolate student to teacher spatial res; else interpolate teacher to student (default).
- `normalize_in_alignment` (bool): If True, apply L2 normalization after spatial resizing (and after channel projection if applicable).
- `convnext_channel_align` (str): For ConvNeXt only; 'teacher_to_student' or 'student_to_teacher' (default).
- `convnext_student_channels` (int): Expected student intermediate channel count (e.g. 1024 for ResNet-50 stage2).
- `convnext_teacher_channels` (int): Expected ConvNeXt stage output channels (e.g. 384 for stage2).

---

## F. Summary for Defense

When asked "how do you align student and teacher?":
1. Stack teacher features per-camera into a tensor.
2. Choose which one to interpolate (student or teacher) to achieve common spatial resolution.
3. (Optional) L2-normalize each spatial position independently to focus on angular similarity.
4. (If needed) Project student or teacher channels to match via 1×1 conv, re-normalize after projection.
5. Compute loss (cosine similarity, MSE, etc.) and backprop.

Cite these code ranges for evidence:
- DINOv2 path: [bevdet_occ.py#L263-L370]
- ConvNeXt path: [bevdet_occ.py#L372-L491]
- Loss call (both): [bevdet_occ.py#L682-L789]

---

*Generated: automated extraction from repo (June 23, 2026).*
