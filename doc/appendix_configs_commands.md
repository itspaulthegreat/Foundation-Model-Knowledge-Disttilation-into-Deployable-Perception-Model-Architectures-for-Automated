# Appendix: Config Snippets & Reproduction Commands

Defense reference document with complete configurations and step-by-step commands to reproduce FlashOcc distillation experiments.

---

## A. Complete Training Config Example (e1: DINOv2 Distillation)

### Config file: `projects/configs/flashocc/full/1-flashocc-r50-full-ufm-baseline-distill.py`

```python
# Base config
_base_ = ['./0-flashocc-r50-full-ufm-resize-baseline.py']

# Model: Add distillation loss
model = dict(
    # Backbone & encoder remain same
    # OCC head remains same
    
    # NEW: Distillation loss for DINOv2
    distillation_loss=dict(
        type='CosineSimilarityLoss',
        loss_weight=1.0,
        reduction='mean',
    ),
    
    # NEW: UFM depth loss (enabled)
    ufm_depth_loss=dict(
        type='UFMDepthDistillationLoss',
        depth_min=1.0,
        depth_max=45.0,
        num_bins=88,
        use_kl_gaussian=False,
        kl_sigma_bins=2.0,
        loss_weight=1.0,
        min_valid_pixels=10,
    ),
    
    # Alignment config (used in align_features_for_distillation)
    interpolate_student_to_teacher=False,  # Teacher→Student spatial
    normalize_in_alignment=True,           # L2-normalize per-position
)

# Data: Load DINOv2 precomputed features
train_pipeline = [
    dict(type='LoadImageFromFileBEVDepth', to_float32=True),
    dict(type='PrepareImageInputs'),
    
    # NEW: Load DINOv2 features
    dict(
        type='LoadDINOv2Features',
        dinov2_root='../ufm_nuscenes/features/DINOv2Mini',
        use_encoder_layer=12,
        use_flip_features=True,
        debug=False,
    ),
    
    # NEW: Load UFM depth GT
    dict(
        type='LoadUFMDepth',
        ufm_depth_root='../ufm_nuscenes/jobs/ufm_depth/Mini',
        depth_min=1.0,
        depth_max=45.0,
        downsample_factor=16,
        use_flip=True,
    ),
    
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='LoadPointsFromFile', coord_type='lidar', load_dim=5),
    dict(type='NormalizePointsInRange', point_cloud_range=point_cloud_range),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='GlobalRotScaleTrans', ...),
    dict(type='RandomFlip3D'),
    dict(type='PointShuffle'),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d', 'dinov2_features', 'ufm_depth']),
]

# Hooks
custom_hooks = [
    dict(
        type='FeatureMapVisHook',
        reduction='l2',
        interval_epochs=1,
        max_cams=6,
        query_points=[(0.5, 0.5), (0.3, 0.3), (0.7, 0.7), (0.3, 0.7), (0.7, 0.3)],
    ),
    dict(
        type='DepthBEVVisHook',
        interval_epochs=1,
        grid_config=dict(x=[-40.0, 40.0, 0.4], y=[-40.0, 40.0, 0.4], depth=[1.0, 45.0, 0.5]),
    ),
]

# Training params
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(policy='cosine', warmup='linear', warmup_iters=500, warmup_ratio=0.333, min_lr_ratio=0.01)

total_epochs = 24
batch_size = 8
num_gpus = 1
data_workers = 4

# Logging
log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ]
)
```

Code reference: configs typically stored in [projects/configs/flashocc/full/](projects/configs/flashocc/full/).

---

## B. ConvNeXt Dual-Teacher Config Example (e2)

### Extends e1 with ConvNeXt

```python
_base_ = ['./1-flashocc-r50-full-ufm-baseline-distill.py']

model = dict(
    # Keep distillation_loss from e1
    # Keep ufm_depth_loss from e1
    
    # NEW: Add ConvNeXt teacher
    convnext_teacher=dict(
        type='ConvNextTeacher',
        model_name='facebook/convnext_base',  # or 'facebook/convnext_large'
        extract_stage=2,                      # stage2: 384-channel features
        extract_pretrained_weights=True,      # Use ImageNet-21k weights
    ),
    
    # Channel projection for ConvNeXt (if needed)
    convnext_student_channels=1024,  # ResNet-50 intermediate
    convnext_teacher_channels=384,   # ConvNeXt stage2
    convnext_channel_align='student_to_teacher',  # project student→384
    
    # ConvNeXt-specific loss weight
    convnext_loss_weight=0.5,  # Reduced since dual-teacher
    
    # Alignment settings also apply to ConvNeXt path
    interpolate_student_to_teacher=False,
    normalize_in_alignment=True,
)

# No new data pipeline steps needed (ConvNeXt runs on-the-fly)
```

---

## C. Step-by-Step Reproduction Commands

### 1. Setup environment (first time only)

```bash
# Create conda environment
conda create -n flashocc python=3.8 -y
conda activate flashocc

# Install PyTorch (CUDA 11.1)
conda install pytorch::pytorch pytorch::torchvision pytorch::torchaudio -c pytorch -y

# Clone & install repo
cd ~/workspace/FlashOcc
pip install -r requirements.txt

# Install MMDetection3D from source
cd mmdetection3d
pip install -e .
cd ../mmcv
pip install -e .
cd ..

# Download pretrained backbones
mkdir -p ckpts
wget -P ckpts https://download.openmmlab.com/mmdetection/v2.0/resnet/resnet50_b16x8_cifar100.pth  # or ResNet backbone from MMDet

echo "Setup complete!"
```

### 2. Prepare data (one-time, requires UFM depth and DINOv2 features)

```bash
# Assume UFM depth features already precomputed and stored in:
# ../ufm_nuscenes/jobs/ufm_depth/Mini/{timestamp}_{cam}_depth.npz

# Assume DINOv2 features already extracted and stored in:
# ../ufm_nuscenes/features/DINOv2Mini/{src_ts}_to_{tgt_ts}.npz

# Check data integrity
python3 << 'EOF'
import numpy as np
from pathlib import Path

ufm_root = Path("../ufm_nuscenes/jobs/ufm_depth/Mini")
dinov2_root = Path("../ufm_nuscenes/features/DINOv2Mini")

ufm_files = list(ufm_root.glob("*.npz"))
dinov2_files = list(dinov2_root.glob("*.npz"))

print(f"UFM depth files: {len(ufm_files)}")
print(f"DINOv2 feature files: {len(dinov2_files)}")

# Check one UFM file
if ufm_files:
    data = np.load(ufm_files[0])
    print(f"\nUFM keys (sample): {list(data.keys())[:3]}")
    for key in list(data.keys())[:1]:
        print(f"  {key}: shape {data[key].shape}, dtype {data[key].dtype}")

# Check one DINOv2 file
if dinov2_files:
    data = np.load(dinov2_files[0])
    print(f"\nDINOv2 keys (sample): {list(data.keys())[:3]}")
    for key in list(data.keys())[:1]:
        print(f"  {key}: shape {data[key].shape}, dtype {data[key].dtype}")
EOF
```

### 3. Train baseline (e0: UFM only, no distillation)

```bash
# Config
CONFIG="projects/configs/flashocc/full/0-flashocc-r50-full-ufm-resize-baseline.py"

# Train
python tools/train.py \
  ${CONFIG} \
  --work-dir work_dirs_full/allepochs_corrected/full_e0 \
  --gpu-ids 0 \
  --seed 42 \
  --deterministic

# Expected output: work_dirs_full/allepochs_corrected/full_e0/
#   ├── 20260416_182447.log.json  (training logs)
#   ├── full_e0_20260416_182453.json  (config summary)
#   ├── latest.pth  (latest checkpoint)
#   └── best.pth    (best mIoU checkpoint)

# Tail logs to monitor
tail -f work_dirs_full/allepochs_corrected/full_e0/20260416_182447.log.json | \
  python3 -c "import sys, json; [print(json.loads(l)) for l in sys.stdin]"
```

### 4. Train with DINOv2 distillation (e1: main experiment)

```bash
CONFIG="projects/configs/flashocc/full/1-flashocc-r50-full-ufm-baseline-distill.py"

python tools/train.py \
  ${CONFIG} \
  --work-dir work_dirs_full/allepochs_corrected/full_e1 \
  --gpu-ids 0 \
  --seed 42 \
  --deterministic

# Training should run 24 epochs
# Expected time: 4-6 hours on A100
```

### 5. Train with dual-teacher (e2: DINOv2 + ConvNeXt)

```bash
CONFIG="projects/configs/flashocc/full/2-flashocc-r50-full-ufm-distill-convnext.py"

python tools/train.py \
  ${CONFIG} \
  --work-dir work_dirs_full/allepochs_corrected/full_e2 \
  --gpu-ids 0,1 \
  --seed 42

# Note: Multi-GPU distributed training (2 A100s for faster convergence)
```

### 6. Evaluation on test set

```bash
# Checkpoint
CKPT="work_dirs_full/allepochs_corrected/full_e1/best.pth"
CONFIG="projects/configs/flashocc/full/1-flashocc-r50-full-ufm-baseline-distill.py"

python tools/test.py \
  ${CONFIG} \
  ${CKPT} \
  --out results/full_e1_eval.pkl \
  --eval mIoU \
  --gpu-ids 0

# Outputs: results/full_e1_eval.pkl
#   Contains predictions on test set with mIoU, per-class accuracy, etc.
```

### 7. TensorBoard monitoring

```bash
# Start TensorBoard
tensorboard --logdir=work_dirs_full/allepochs_corrected/full_e1 \
  --port 6006 \
  --bind_all

# In browser: http://localhost:6006
# View: Training loss, distill magnitude heatmaps, BEV depth visualizations, etc.
```

---

## D. Key Files for Defense Preparation

### Essential docs to cite
- **UFM Depth Pipeline**: [doc/ufm_depth_pipeline.md](doc/ufm_depth_pipeline.md)
- **Distillation Alignment**: [doc/distillation_alignment_pipeline.md](doc/distillation_alignment_pipeline.md)
- **DINOv2 Loading**: [doc/dinov2_loading_pipeline.md](doc/dinov2_loading_pipeline.md)
- **Hooks Internals**: [doc/hooks_internals.md](doc/hooks_internals.md)
- **Numeric Results**: [doc/numeric_results.md](doc/numeric_results.md) ← this appendix

### Code references (one-liner pointers)
- Main detector: [projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L80-L900](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py#L80-L900)
- UFM depth loss: [projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py#L1-L220](projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py#L1-L220)
- DINOv2 loader: [projects/mmdet3d_plugin/datasets/pipelines/loading.py#L680-L960](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L680-L960)
- UFM depth loader: [projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1012-L1176](projects/mmdet3d_plugin/datasets/pipelines/loading.py#L1012-L1176)
- Custom hooks: [projects/mmdet3d_plugin/models/utils/custom_hooks.py#L120-L1300](projects/mmdet3d_plugin/models/utils/custom_hooks.py#L120-L1300)

---

## E. Debug & Troubleshooting

### Common issues during training

**Issue 1: "CUDA out of memory"**
- Solution: Reduce batch size (line in config) or enable gradient checkpointing
  ```python
  model = dict(img_backbone=dict(with_cp=True))  # checkpoint gradients
  ```

**Issue 2: "LoadDINOv2Features: file not found"**
- Check: NPZ file naming matches timestamp format (microseconds + `.000000`)
  ```bash
  ls -la ../ufm_nuscenes/features/DINOv2Mini/ | head
  ```
- Ensure camera names in data match keys in NPZ (e.g., `'cam0'` vs `'CAM0'`)

**Issue 3: "UFM depth outside bounds [1.0, 45.0]"**
- Expected for some samples; check `min_valid_pixels=10` in config
- If too many invalid samples, verify UFM preprocessing pipeline

**Issue 4: "Loss is NaN"**
- Common with aggressive LR: try reducing `lr` or adding `gradient_clip`
- Check for zero-sized batches or empty depth masks

**Issue 5: Loss not decreasing (plateau early)**
- Verify `normalize_in_alignment=True` (prevents magnitude blow-up)
- Check that channel counts match: `convnext_student_channels`, `convnext_teacher_channels`
- Try reducing `loss_weight` for distillation terms

### Monitoring during training

```bash
# Extract & plot training loss curve
python3 << 'EOF'
import json
from pathlib import Path
import matplotlib.pyplot as plt

log_path = Path("work_dirs_full/allepochs_corrected/full_e1/20260416_182447.log.json")
epochs = {i: [] for i in range(1, 25)}

with open(log_path) as f:
    for line in f:
        try:
            entry = json.loads(line)
            if entry.get('mode') == 'train':
                epoch = entry.get('epoch', 0)
                loss = entry.get('loss', 0)
                if 1 <= epoch <= 24:
                    epochs[epoch].append(loss)
        except:
            pass

# Plot per-epoch average
avg_losses = [sum(losses) / len(losses) for losses in epochs.values()]

plt.figure(figsize=(10, 5))
plt.plot(range(1, 25), avg_losses, 'o-', label='Avg Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Progression (full_e1)')
plt.grid()
plt.legend()
plt.savefig('lossPlots/training_curve_e1.png')
plt.show()
EOF
```

---

## F. Defense Talking Points

When examiner asks specific technical questions:

**Q: "How do you load DINOv2 features at training time?"**
A: "Via `LoadDINOv2Features` pipeline stage. Per-scene NPZ files keyed by `{cam_name}/source_encoder_{layer}` are loaded from disk, stacked per-camera, and passed to the model as a dict. See [dinov2_loading_pipeline.md#B](doc/dinov2_loading_pipeline.md#B)."

**Q: "How are student and teacher features aligned spatially?"**
A: "Two modes: (A) interpolate teacher to student resolution (default, cheaper), or (B) interpolate student to teacher. Both use bilinear interpolation. Then L2-normalize per-position and optionally project channels via 1×1 conv. See [distillation_alignment_pipeline.md#C](doc/distillation_alignment_pipeline.md#C) for concrete shapes."

**Q: "What's your UFM depth loss exactly?"**
A: "Cross-entropy over 88 depth bins. Raw depth (meters) is quantized: `bin_idx = (depth_m - 1.0) / 0.5`, then clamped to [0, 87]. Logits and binned GT passed to `F.cross_entropy(..., ignore_index=-1)`. See [ufm_depth_pipeline.md#F](doc/ufm_depth_pipeline.md#F)."

**Q: "Why use two teachers (DINOv2 + ConvNeXt)?"**
A: "Experiment to test if combining complementary feature spaces improves alignment. e2 shows higher loss but potentially richer supervision. ConvNeXt gives stage-wise features on-the-fly vs DINOv2's precomputed approach."

**Q: "Show me your best loss curve."**
A: "e1 converges to 0.0888 after 24 epochs (78% reduction from 0.4135). e0 baseline achieves 0.0873. Both smooth monotonic decrease. See [numeric_results.md#A](doc/numeric_results.md#A)."

---

## G. Minimal Reproducible Example

### Quick test on mini dataset (5 minutes)

```bash
# Use mini dataset for fast debugging
CONFIG="projects/configs/flashocc/mini/distill_test.py"

# Train for just 1 epoch
python tools/train.py ${CONFIG} \
  --work-dir /tmp/flashocc_test \
  --gpu-ids 0 \
  --max-epochs 1

# Expected: ~2-3 min per epoch on A100
# Check output: /tmp/flashocc_test/latest.pth created
```

---

*Generated: compilation of configs and commands (June 23, 2026).*
