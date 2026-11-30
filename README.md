# FlashOcc with UFM Depth and Foundation Model Distillation

**Arindam Paul · MSc thesis · University of Freiburg**

*Foundation Model Knowledge Distillation into Deployable Perception Model Architectures for Automated Driving*

This project improves **camera-only 3D semantic occupancy prediction** by teaching FlashOcc two things during training: how far away visible surfaces are, and which visual features are useful for recognizing them. The model takes six surround-view camera images and predicts the semantic class of each voxel, including whether that voxel is free space.

The best fully augmented model reached **30.81 mIoU** on Occ3D-nuScenes, a **+1.04-point** gain over its matched baseline. The largest gain was **+3.43 points** when occupancy fine-tuning used 20% of the labeled training scenes. At inference, FlashOcc predicts occupancy from the six camera images and their calibration using its own learned depth estimates.

## Architecture

```mermaid
flowchart TD
    A["Six surround-view images"] --> B["ResNet-50 image backbone"]
    B --> C["Feature Pyramid Network"]
    C --> D["LSS depth and context head"]
    D --> E["Raw depth logits: 88 bins"]
    D --> F["Image context features"]
    E --> G["Softmax: depth probabilities"]
    G --> H["Lift and Splat into bird's-eye view"]
    F --> H
    H --> I["2D BEV encoder and channel-to-height occupancy head"]
    I --> J["3D semantic occupancy"]

    K["Offline UFM correspondences"] -.-> L["Triangulated depth and validity mask"]
    L -.-> M["Masked depth loss"]
    E -.-> M
    N["Frozen teacher features"] -.-> P["Feature distillation loss"]
    B -.-> P
```

Solid arrows show the prediction path. Dashed arrows show the two auxiliary training losses.

| Training signal | How the target is produced | Where it supervises FlashOcc |
| --- | --- | --- |
| **UFM-derived metric depth** | UFM matches pixels between consecutive frames. The preprocessing pipeline triangulates the matches using known vehicle motion and camera calibration, then filters them using covisibility and reprojection error. | The view transformer's **raw depth logits**, before softmax and Lift. Valid depths are mapped to 88 bins spanning 1–45 m in 0.5 m steps. Lift uses FlashOcc's own predicted probabilities to place image features into 3D. |
| **Cached UFM/DINOv2 or DINOv3 ViT features** | Teacher feature maps are extracted offline and loaded from disk during training. | The ResNet-50 `layer3` feature map, after aligning the teacher and student feature grids and channels as needed. |
| **Online DINOv3 ConvNeXt features** | A frozen teacher extracts features from the same augmented images seen by the student. | The same ResNet-50 `layer3` feature map, using the configured loss, such as cosine similarity or Pearson Knowledge Distillation (PKD). |

For the thesis ResNet-50 configuration, each image is **256 × 704** pixels. The image backbone's `layer3` feature map is **1,024 × 16 × 44** per camera. The depth head produces **88 × 16 × 44** logits per camera. The occupancy head predicts **18 labels** over a **200 × 200 × 16** voxel grid.

The main engineering work was aligning offline depth and feature targets with the student's image geometry, loading DINOv3 ConvNeXt weights inside the legacy PyTorch/OpenMMLab training stack, and supporting two-stage training with consistent scene splits and checkpoint evaluation.

## Results

Results are on the **Occ3D-nuScenes validation split** using epoch-24 exponential moving average (EMA) checkpoints. mIoU averages the class IoUs over the 17 occupied classes on camera-visible voxels. Gains are in mIoU points relative to the baseline with the same augmentation and occupancy-label budget.

| Training setting | Best recipe in this setting | Baseline | mIoU | Gain |
| --- | --- | ---: | ---: | ---: |
| 100% labeled scenes, no augmentation | ConvNeXt-Small cosine distillation + UFM depth | 28.14 | **29.77** | **+1.63** |
| 100% labeled scenes, full augmentation | ConvNeXt-Base with PKD | 29.77 | **30.81** | **+1.04** |
| 20% labeled scenes, no augmentation | ConvNeXt-Large pretraining + continued distillation during fine-tuning | 17.81 | **21.24** | **+3.43** |
| 70% labeled scenes, no augmentation | ConvNeXt-Large pretraining + continued distillation during fine-tuning | 24.31 | **27.47** | **+3.16** |

In the two-stage runs, Stage 1 uses camera data from all training scenes for auxiliary supervision. The percentages refer to the scenes with occupancy supervision in Stage 2. Cached UFM/DINOv2 feature distillation reduced mIoU against its matched baselines. At the 20% label budget, the relative ranking of depth-only and ConvNeXt-only pretraining changed when a different scene subset was selected.

## Setup and data

Run the commands below from the repository root in a Linux CUDA environment. The thesis code uses the legacy stack with Python 3.8.5, PyTorch 1.10, MMCV 1.5.3, MMDetection 2.25.1, and MMDetection3D `v1.0.0rc4`. Follow the [environment setup guide](doc/install.md) for the dependencies and the custom CUDA operators under `projects/`.

Prepare the nuScenes train/validation data, the Occ3D occupancy labels, and the BEVDet metadata files:

```text
data/nuscenes/
├── samples/
├── sweeps/
├── v1.0-trainval/
├── gts/
│   └── <scene_name>/<sample_token>/labels.npz
├── bevdetv2-nuscenes_infos_train.pkl
└── bevdetv2-nuscenes_infos_val.pkl
```

Use [`tools/create_data_bevdet.py`](tools/create_data_bevdet.py) to generate the metadata. The script uses `.data/nuscenes_dataset` as its input root and `.data/cache` as its output directory by default. Set those paths for your machine and place the resulting `.pkl` files in the directory expected by your configs.

Teacher weights, UFM preprocessing outputs, and experiment checkpoints are external inputs. Update the following paths for the recipe you run:

| Input | Config field | Expected format |
| --- | --- | --- |
| UFM depth cache | `ufm_depth_root` in the `LoadUFMDepth` pipeline step | `<scene_name>/<timestamp>_<camera>_depth.npz` with `depth` and `valid` arrays |
| DINOv3 ConvNeXt weights | `model.convnext_teacher.local_model_path` | Local model snapshot containing `config.json` and `model.safetensors` |
| Stage-1 EMA weights | `load_from` in the Stage-2 config | `epoch_30_ema.pth` from the matching pretraining run |

## Training and evaluation

### Train the full-data baseline

```bash
export PYTHONPATH="$PWD:$PWD/projects${PYTHONPATH:+:$PYTHONPATH}"
CFG=projects/configs/flashocc/full

python tools/train.py "$CFG/1-flashocc-r50-full-ufm-resize-baseline.py" \
  --work-dir work_dirs/baseline --seed 0

python tools/test.py "$CFG/1-flashocc-r50-full-ufm-resize-baseline.py" \
  work_dirs/baseline/epoch_24_ema.pth --eval mIoU
```

Config `1` uses UFM-compatible image resizing and trains with occupancy supervision alone.

### Run the 20%-labeled-scene experiment

Stage 1 trains with ConvNeXt-Large feature supervision across the training scenes. Stage 2 initializes from the Stage-1 EMA checkpoint, trains on the fixed 20% labeled subset, and keeps the teacher active during fine-tuning. This is the **F4** recipe.

```bash
TEACHER=/absolute/path/to/dinov3_convnext_large_snapshot

python tools/train.py "$CFG/48-flashocc-r50-full-pretrain-convnext-large-cosine.py" \
  --work-dir work_dirs/stage1_convnext_large --seed 0 \
  --cfg-options "model.convnext_teacher.local_model_path=$TEACHER"

python tools/train.py "$CFG/55-flashocc-r50-full-finetune-convnext-f4-distill.py" \
  --work-dir work_dirs/f4_20pct --seed 0 \
  --cfg-options \
    load_from=work_dirs/stage1_convnext_large/epoch_30_ema.pth \
    "model.convnext_teacher.local_model_path=$TEACHER"

python tools/test.py "$CFG/55-flashocc-r50-full-finetune-convnext-f4-distill.py" \
  work_dirs/f4_20pct/epoch_24_ema.pth --eval mIoU \
  --cfg-options "model.convnext_teacher.local_model_path=$TEACHER"
```

The evaluation command uses the training config, which constructs the teacher during model initialization. For student-only evaluation, set `model.convnext_teacher` to `None` in a copy of the config and load the same student checkpoint.

### Key experiment configs

| Experiment | Config |
| --- | --- |
| Full-data, fully augmented baseline | [`flashocc-r50-full.py`](projects/configs/flashocc/flashocc-r50-full.py) |
| Full-data UFM depth only | [`15`](projects/configs/flashocc/full/15-flashocc-r50-full-distill-ufm-depth-weight-0p01.py) |
| Full-data ConvNeXt-Small + UFM depth | [`30`](projects/configs/flashocc/full/30-flashocc-r50-full-convnext-and-depth.py) |
| Fully augmented ConvNeXt-Base + PKD | [`44`](projects/configs/flashocc/full/44-flashocc-r50-full-distill-convnext-base-pkd-augmented.py) |
| UFM-depth Stage-1 pretraining | [`50`](projects/configs/flashocc/full/50-flashocc-r50-full-pretrain-ufm-depth.py) |
| Matched 20% and 70% occupancy baselines | [`28`](projects/configs/flashocc/full/28-flashocc-r50-full-baseline-scene-low-regime.py), [`87`](projects/configs/flashocc/full/87-flashocc-r50-full-baseline-scene-low-regime-70pct.py) |
| ConvNeXt-Large F4 at 70% | [`92`](projects/configs/flashocc/full/92-flashocc-r50-full-finetune-convnext-f4-distill-70pct.py) |

## Implementation

| Component | Source |
| --- | --- |
| Image encoder and LSS view transformer | [`bevdet.py`](projects/mmdet3d_plugin/models/detectors/bevdet.py), [`view_transformer.py`](projects/mmdet3d_plugin/models/necks/view_transformer.py) |
| Occupancy detector and auxiliary-loss integration | [`bevdet_occ.py`](projects/mmdet3d_plugin/models/detectors/bevdet_occ.py) |
| UFM and cached feature loaders | [`loading.py`](projects/mmdet3d_plugin/datasets/pipelines/loading.py) |
| Masked depth losses and teacher feature alignment | [`ufm_depth_loss.py`](projects/mmdet3d_plugin/models/losses/ufm_depth_loss.py), [alignment notes](doc/distillation_alignment_pipeline.md) |
| Online DINOv3 ConvNeXt teacher | [`convnext_teacher.py`](projects/mmdet3d_plugin/models/utils/convnext_teacher.py) |
| UFM depth preprocessing and supervision | [UFM depth pipeline](doc/ufm_depth_pipeline.md) |

## Credits and license

This thesis implementation builds on [FlashOcc by Yu et al.](https://arxiv.org/abs/2311.12058). It uses [UFM by Zhang et al.](https://arxiv.org/abs/2506.09278) for image correspondence and [DINOv3 by Siméoni et al.](https://arxiv.org/abs/2508.10104) for feature guidance. Evaluation uses the [Occ3D-nuScenes benchmark](https://github.com/Tsinghua-MARS-Lab/Occ3D).

The repository includes the [Apache 2.0 license](LICENSE). Datasets and pretrained weights are subject to their respective licenses and terms.
