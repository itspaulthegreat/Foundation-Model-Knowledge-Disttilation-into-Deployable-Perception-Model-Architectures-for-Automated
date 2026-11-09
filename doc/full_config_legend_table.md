# FlashOcc Full Config Comparison Legend

Purpose: one-page comparison for supervisor discussion.
Scope: attached full configs, with config 1 treated as baseline.

## Focused Comparison (23, 24, 24B, 25, 26, 27, 28, 29, 30, 31, 32, 35)

| Config | Main idea | Distillation source | Supervision regime | Key difference vs nearby configs |
|---|---|---|---|---|
| `23` | ConvNeXt on-the-fly distill | ConvNeXt-Small (stage2) | full (all scenes labeled for occ) | First ConvNeXt on-the-fly setup; no UFM depth loss |
| `24` | ConvNeXt on-the-fly distill (same core as 23) | ConvNeXt-Small (stage2) | full | Filename says `base`, but config actually uses `small` snapshot and 384ch teacher |
| `24B` | Memory-safe variant of 24 | inherits 24 | full | `samples_per_gpu=2` + grad accumulation (`cumulative_iters=2`) for effective BS=4 |
| `25` | DINOv2 distill full training | precomputed DINOv2 features | full | Different teacher family and pipeline (`LoadDINOv2Features`) |
| `26` depth-frozen | UFM depth distill with frozen backbone | UFM depth | full | `training_stage='finetune'` freezes backbone+neck |
| `26` convnext-aug | ConvNeXt distill under full augmentation | ConvNeXt-Small (stage2) | full | Enables image/BDA flips and resize jitter |
| `27` | Lower backbone LR template | none | full | Paramwise LR multiplier for `img_backbone` |
| `28` | Scene low-regime baseline | none | keep only 20% scenes | `scene_fraction=0.2` discards 80% scenes entirely |
| `29` | Scene semi-supervised + both losses | ConvNeXt-Small + UFM depth | 20% scene occ labels, 80% scene distill-only | Uses full scene set but sparse occ supervision |
| `30` | Full-data both-loss setup | ConvNeXt-Small + UFM depth | full | No scene low-regime split |
| `31` | Scene semi-supervised depth-only | UFM depth only | 20% scene occ labels, 80% scene depth-only | No ConvNeXt branch |
| `32` | Scene semi-supervised ConvNeXt-only | ConvNeXt-Small only | 20% scene occ labels, 80% scene convnext-only | No UFM depth loss |
| `35` | ConvNeXt-Base distill under full augmentation | ConvNeXt-Base (stage2) | full | Base-teacher counterpart of config 26 convnext-aug; uses 512ch teacher and full aug |

## ConvNeXt Distillation Dimensions

Student in all ConvNeXt configs:
- Backbone feature used for distill: ResNet-50 `x[0]` (layer3 from `out_indices=(2,3)`)
- Student feature map at 256x704 input: `1024 x 16 x 44`

Teacher stage mapping (from local snapshot `hidden_sizes`):

| Teacher size | hidden_sizes | stage0 | stage1 | stage2 (distill stage) | stage3 |
|---|---|---:|---:|---:|---:|
| ConvNeXt-Small | `[96, 192, 384, 768]` | 96 | 192 | 384 | 768 |
| ConvNeXt-Base | `[128, 256, 512, 1024]` | 128 | 256 | 512 | 1024 |

Default in your configs is `extract_stage=2`, so channel align should be:
- Small: `convnext_student_channels=1024`, `convnext_teacher_channels=384`
- Base: `convnext_student_channels=1024`, `convnext_teacher_channels=512`

Spatial resolution used in practice for stage2 at 256x704 is `16 x 44`.

## Fairness Note: Why 28 Can Beat 29/31/32

- `28` trains occupancy on a clean 20% scene subset only, with no distillation objectives.
- `29/31/32` use all scenes in the loader, but occupancy supervision is only on the same 20% scene subset; the remaining 80% scenes optimize only distillation losses.
- So this is not a pure "more data always wins" setting: the objective differs, not only data volume.
- For ideological apples-to-apples low-regime comparison, the strongest baseline is exactly your `28` scene-fraction baseline vs scene-semi distill variants (`29/31/32` and new small/base scene-semi configs).

## Column Legend
- E No: experiment identifier from filename.
- Ckpnt: initialization checkpoint (`load_from`).
- Input Res: `data_config['input_size']`.
- UFM Loss wt: `model.ufm_depth_loss.loss_weight`.
- Min valid px: `model.ufm_depth_loss.min_valid_pixels`.
- Gaussian/KL sigma bins: special Gaussian/KL distillation settings (if present).
- Distill Loss Type: DINO/ConvNeXt feature-distillation loss setup.
- Training Type: `model.training_stage` and any label-fraction/data-fraction regime.
- Augmentation: image flip + BDA flip + whether UFM-resize path is used.
- Epochs: `runner.max_epochs`.
- mIoU: result score placeholder (not stored in config files).

## Table

| E No | Config | Ckpnt | Input Res | UFM Loss wt | Min valid px | Gaussian/KL sigma bins | Distill Loss Type | Training Type | Augmentation | Epochs | mIoU |
|---|---|---|---|---:|---:|---|---|---|---|---:|---|
| 1 (baseline) | `1-flashocc-r50-full-ufm-resize-baseline.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | None | default full training (no `training_stage` override) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 1E | `1E-flashocc-r50-full-distill-ufm-resize-match.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (w=0.5) | full | UFM-resize ON, img flip ON, BDA flips 0/0 | 24 | TBD |
| 2 | `2-flashocc-r50-full-distill-ufm-resize-match.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CombinedDistillationLoss` (PKD+Attention) | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 4 | `4-flashocc-r50-full-distill-ufm-resize-match.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (w=0.5) | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 10 | `10-flashocc-r50-full-distill-ufm-depth-only.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.05 | 20 | depth bins=88 (non-Gaussian/KL) | None | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 11 | `11-flashocc-r50-full-distill-ufm-depth-only.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | None | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 15 | `15-flashocc-r50-full-distill-ufm-depth-weight-0p01.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 16 | `16-flashocc-r50-full-distill-ufm-depth-low-regime-20pct.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | None | full + low-data (`data_fraction=0.2`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 17 (flip) | `17-flashocc-r50-full-distill-ufm-depth-flip.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | full | UFM-resize ON, img flip ON, BDA flips 0/0 | 30 | TBD |
| 17 (weight file) | `17-flashocc-r50-full-distill-ufm-depth-weight-0p01.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.03 | 50 | depth bins=88 (non-Gaussian/KL) | None | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 18 | `18-flashocc-r50-full-distill-ufm-depth-semi-supervised.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | full + semi-supervised (`labeled_fraction=0.2`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 18B | `18B-flashocc-r50-full-semi-supervised-occ-only-20pct.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | None (`ufm_depth_loss=None`) | N/A | N/A | None | full + semi-supervised (`labeled_fraction=0.2`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 19 | `19-flashocc-r50-full-distill-ufm-depth-batch-mix.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | full + mixed supervision (`labeled_fraction=0.5`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 20A | `20A-flashocc-r50-full-distill-ufm-depth-pretrain.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | backbone_only (pretrain stage) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 15 | TBD |
| 20B | `20B-flashocc-r50-full-distill-ufm-depth-finetune.py` | `./work_dirs_full/allepochs_4_BS_LATEST/full_e20A/epoch_15_ema.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | None | full (finetune stage) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 21 | `21-flashocc-r50-full-distill-dinov2-and-depth.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.01 | 50 | depth bins=88 (non-Gaussian/KL) | `CosineSimilarityLoss` (DINOv2, w=0.5) + depth distill | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 22 | `22-flashocc-r50-full-distill-dinov2-only-pretrain.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (DINOv2, w=0.5) | backbone_only | UFM-resize ON, img flip OFF, BDA flips 0/0 | 15 | TBD |
| 23 | `23-flashocc-r50-full-distill-convnext.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 24B | `24B-flashocc-r50-full-distill-convnext-base-effbs4.py` | inherited from 24: `ckpts/bevdet-r50-cbgs.pth` | 256x704 (inherited) | N/A | N/A | N/A | inherited from 24: `CosineSimilarityLoss` (ConvNeXt-Small, w=0.1) | full (inherited) + grad accumulation (`cumulative_iters=2`) | UFM-resize ON, img flip OFF, BDA flips 0/0 (inherited) | 24 (inherited) | TBD |
| 25 | `25-flashocc-r50-full-distill-dinov2-full-training.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (DINOv2, w=0.5) | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 26 (depth, frozen backbone) | `26-flashocc-r50-full-depth-distill-frozen-backbone.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | None | finetune (backbone+neck frozen) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 26 (ConvNeXt augmented) | `26-flashocc-r50-full-distill-convnext-small-augmented.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) | full | full aug: img flip ON, BDA flips 0.5/0.5, no UFM-resize flag | 24 | TBD |
| 27 | `27-flashocc-r50-full-lower-backbone-lr.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | None | default full + lower backbone LR (`BACKBONE_LR_MULT=0.1`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 24 | TBD |
| 28 | `28-flashocc-r50-full-baseline-scene-low-regime.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | None | full + scene-low-regime baseline (`scene_fraction=0.2`, `scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 29 | `29-flashocc-r50-full-convnext-depth-scene-semi-supervised.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) + depth distill | full + scene-semi-supervised (`labeled_scene_fraction=0.2`, `labeled_scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 30 | `30-flashocc-r50-full-convnext-and-depth.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) + depth distill | full | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 31 | `31-flashocc-r50-full-depth-scene-semi-supervised.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | 0.02 | 50 | depth bins=88 (non-Gaussian/KL) | None | full + scene-semi-supervised (`labeled_scene_fraction=0.2`, `labeled_scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 32 | `32-flashocc-r50-full-convnext-scene-semi-supervised.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) | full + scene-semi-supervised (`labeled_scene_fraction=0.2`, `labeled_scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 33 | `33-flashocc-r50-full-convnext-small-scene-semi-supervised-v2.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Small on-the-fly, w=0.1) | full + scene-semi-supervised (`labeled_scene_fraction=0.2`, `labeled_scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 34 | `34-flashocc-r50-full-convnext-base-scene-semi-supervised.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Base on-the-fly, w=0.1) | full + scene-semi-supervised (`labeled_scene_fraction=0.2`, `labeled_scene_fraction_seed=42`) | UFM-resize ON, img flip OFF, BDA flips 0/0 | 30 | TBD |
| 35 | `35-flashocc-r50-full-distill-convnext-base-augmented.py` | `ckpts/bevdet-r50-cbgs.pth` | 256x704 | N/A | N/A | N/A | `CosineSimilarityLoss` (ConvNeXt-Base on-the-fly, w=0.1) | full | full aug: img flip ON, BDA flips 0.5/0.5, no UFM-resize flag | 24 | TBD |

## Notes
- Config-level files do not contain final mIoU score values; they only define evaluation metric setup. Fill the mIoU column from run logs/work_dirs after training.
- Duplicate experiment number 17 exists with different files/settings:
  - `17-flashocc-r50-full-distill-ufm-depth-flip.py` uses `loss_weight=0.01`, flip ON.
  - `17-flashocc-r50-full-distill-ufm-depth-weight-0p01.py` currently contains `loss_weight=0.03` and shares `work_dir` naming with config 15.
- 24B is an override file; many fields are inherited from `24-flashocc-r50-full-distill-convnext-base.py`.
- Naming mismatch to keep in mind:
  - `24-flashocc-r50-full-distill-convnext-base.py` currently points to ConvNeXt-Small snapshot/channels.
  - Therefore `24B` is also Small unless 24 is updated.
- Clarification on `35` vs `35B` vs `36` naming:
  - `35` already implements ConvNeXt-Base + full augmentation, so it already satisfies the requested base-teacher augmented setup.
  - `35B` would be the natural name for a `35`-derived memory/throughput variant, i.e. the same experiment with `samples_per_gpu=2` + `GradientCumulativeOptimizerHook(cumulative_iters=2)`.
  - `36` should be reserved for a genuinely new experiment idea, not merely a batch-size/accumulation wrapper around `35`.
- Split behavior clarification:
  - Existing `data_fraction` and `labeled_fraction` are sample-level random subsets.
  - New scene-level controls are available in dataset code: `scene_fraction` and `labeled_scene_fraction` (with corresponding seeds).
  - Config 16 still uses sample-level `data_fraction=0.2`.
  - Config 28 uses scene-level discard (`scene_fraction=0.2`) for true low-regime baseline.
  - Configs 31/32 use scene-level labeled split (`labeled_scene_fraction=0.2`) for 20/80 semi-supervised low-regime experiments.
  - Using the same fraction+seed aligns the 20% labeled scene set in 31/32 with the 20% kept scene set from 28.
