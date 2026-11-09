# FlashOcc Distillation Defense Guide — Complete Documentation Index

**Your defense preparation package for 3D occupancy prediction with distillation and UFM depth supervision.**

This document serves as the master index to all defense-ready detailed materials. Print/bookmark this page for exam day.

---

## Quick Navigation by Topic

### 🔴 **Distillation Pathways** (Two approaches)

| Topic | Document | Key Sections | Time to Read |
|-------|----------|--------------|--------------|
| **DINOv2 Precomputed Distillation** | [dinov2_loading_pipeline.md](doc/dinov2_loading_pipeline.md) | A-H (file format → model ingestion) | 15 min |
| **Feature Alignment (Generic)** | [distillation_alignment_pipeline.md](doc/distillation_alignment_pipeline.md) | A-F (stack → interpolate → normalize → project) | 12 min |
| **ConvNeXt On-The-Fly Distillation** | [distillation_alignment_pipeline.md#B](doc/distillation_alignment_pipeline.md#B) | Step-by-step, channel projection modes | 8 min |

### 🟢 **Depth Supervision**

| Topic | Document | Key Sections |
|-------|----------|--------------|
| **UFM Depth Raw→Loss Pipeline** | [ufm_depth_pipeline.md](doc/ufm_depth_pipeline.md) | A-H (NPZ format, preprocessing, binning, loss) |
| **Concrete Numeric Example** | [ufm_depth_pipeline.md#F](doc/ufm_depth_pipeline.md#F) | 3.2m depth → bin 4 walkthrough |

### 🔵 **Visualization & Monitoring**

| Topic | Document | Key Sections |
|-------|----------|--------------|
| **Feature Map Vis (L2-norm, Cosine, PCA)** | [hooks_internals.md#A](doc/hooks_internals.md#A) | Heatmaps, attention maps, channel decomposition |
| **BEV Depth Projection** | [hooks_internals.md#B](doc/hooks_internals.md#B) | Ray activation, expected depth, entropy |

### 📊 **Quantitative Results**

| Topic | Document | Key Sections |
|-------|----------|--------------|
| **Training Loss Progressions (All Experiments)** | [numeric_results.md#A](doc/numeric_results.md#A) | Loss tables, best/worst convergence |
| **Loss Component Breakdown** | [numeric_results.md#B](doc/numeric_results.md#B) | occ + distill + depth + convnext sum |
| **Experiment Config Matrix** | [numeric_results.md#C](doc/numeric_results.md#C) | e0-e6 differences, what each tests |

### 🛠️ **How to Reproduce**

| Topic | Document | Key Sections |
|-------|----------|--------------|
| **Setup & Environment** | [appendix_configs_commands.md#C-1](doc/appendix_configs_commands.md#C-1) | conda, pip, dependencies |
| **Data Preparation** | [appendix_configs_commands.md#C-2](doc/appendix_configs_commands.md#C-2) | UFM & DINOv2 data validation |
| **Training Commands** | [appendix_configs_commands.md#C-3-6](doc/appendix_configs_commands.md#C-3-6) | e0, e1, e2, evaluation |
| **Config Examples** | [appendix_configs_commands.md#A-B](doc/appendix_configs_commands.md#A-B) | Full YAML for e1 (main) & e2 (dual-teacher) |

---

## Defense Preparation Roadmap (60-90 minutes)

### Phase 1: High-Level Story (10 min)
1. Read [distillation_alignment_pipeline.md#A-B](doc/distillation_alignment_pipeline.md#A-B) — understand how features are stacked & aligned
2. Read [ufm_depth_pipeline.md#A-C](doc/ufm_depth_pipeline.md#A-C) — understand UFM file format & preprocessing

### Phase 2: Technical Depth (30 min)
3. Read [distillation_alignment_pipeline.md#C-E](doc/distillation_alignment_pipeline.md#C-E) — concrete shapes & loss calls
4. Read [ufm_depth_pipeline.md#D-F](doc/ufm_depth_pipeline.md#D-F) — model ingestion & loss computation
5. Read [hooks_internals.md#A-B](doc/hooks_internals.md#A-B) — what visualizations show

### Phase 3: Results & Configuration (20 min)
6. Read [numeric_results.md#A](doc/numeric_results.md#A) — training curves & convergence
7. Read [numeric_results.md#C-E](doc/numeric_results.md#C-E) — experiment configs & loss components
8. Skim [appendix_configs_commands.md#A-B](doc/appendix_configs_commands.md#A-B) — config structure

### Phase 4: Edge Cases & Defense Points (10 min)
9. Read [appendix_configs_commands.md#F](doc/appendix_configs_commands.md#F) — common issues & solutions
10. Review [appendix_configs_commands.md#F](doc/appendix_configs_commands.md#F) — talking points

---

## Common Exam Questions & Where to Find Answers

### Q1: "Explain your distillation approach step-by-step."
**Answer location**: [distillation_alignment_pipeline.md#A](doc/distillation_alignment_pipeline.md#A) (6 steps with code lines)
- Cite code: bevdet_occ.py#L283-L370

### Q2: "How do you handle spatial mismatch between student and teacher?"
**Answer location**: [distillation_alignment_pipeline.md#A-3](doc/distillation_alignment_pipeline.md#A-3)
- Two modes: interpolate teacher→student (default) or student→teacher
- Why: Teacher (DINOv2) often smaller spatial res, interpolating to student is cheaper

### Q3: "What are your UFM depth features? Where do they come from?"
**Answer location**: [ufm_depth_pipeline.md#A](doc/ufm_depth_pipeline.md#A)
- Pre-triangulated depth from external UFM (Unified Field Mapping) system
- NPZ files with keys: `depth` (450×800), `valid` (450×800)
- Preprocessed: clip [1, 45m] → resize (256, 704) → downsample (16, 44)

### Q4: "Show me the exact loss function."
**Answer location**: [ufm_depth_pipeline.md#F](doc/ufm_depth_pipeline.md#F)
- UFM: `F.cross_entropy(logits, bin_idx, ignore_index=-1)` over 88 depth bins
- Distill: `CosineSimilarityLoss = mean(1 - dot_product)` after L2-norm

### Q5: "Why two teachers (DINOv2 + ConvNeXt) in e2?"
**Answer location**: [numeric_results.md#C](doc/numeric_results.md#C)
- Experiment to test complementary feature spaces
- e2 uses both simultaneously: DINOv2 (precomputed) + ConvNeXt (on-the-fly)
- Result: higher loss (0.24 vs 0.09) but potentially richer supervision

### Q6: "What are your best quantitative results?"
**Answer location**: [numeric_results.md#A](doc/numeric_results.md#A)
- Baseline (e0): 0.4045 → 0.0873 loss (78% reduction, 24 epochs)
- DINOv2 distill (e1): 0.4135 → 0.0888 loss (79% reduction) ← primary result
- Dual-teacher (e2): 0.5752 → 0.2397 loss (higher due to competing signals)

### Q7: "How do you visualize feature alignment?"
**Answer location**: [hooks_internals.md#A](doc/hooks_internals.md#A)
- L2-norm heatmap: magnitude of features (bright = excited)
- Cosine-similarity map: semantic matching per query pixel
- PCA-RGB: preserve channel structure (smooth colors = correlated channels)

### Q8: "Walk me through one training iteration."
**Answer location**: [appendix_configs_commands.md#C-4](doc/appendix_configs_commands.md#C-4)
- Data loader: LoadDINOv2Features + LoadUFMDepth run in parallel
- Forward: extract_feat (student) + align_features → loss computation
- Backward: gradients on occupancy + distill + depth losses aggregated

### Q9: "Show me your code citations."
**Answer location**: [appendix_configs_commands.md#D](doc/appendix_configs_commands.md#D)
- Main detector: bevdet_occ.py#L80-L900
- UFM loss: ufm_depth_loss.py#L1-L220
- DINOv2 loader: loading.py#L680-L960
- Custom hooks: custom_hooks.py#L120-L1300

### Q10: "How would I reproduce your results?"
**Answer location**: [appendix_configs_commands.md#C](doc/appendix_configs_commands.md#C)
- Step 1: Setup environment (conda + pip)
- Step 2: Prepare data (UFM & DINOv2 files)
- Step 3: Run training command with config file
- Expected time: ~4-6 hours per experiment on A100

---

## Key Metrics to Memorize

### Training Loss (Final Epoch)
- **Baseline (e0)**: 0.0873
- **DINOv2 distill (e1)**: 0.0888 ← Primary
- **Dual-teacher (e2)**: 0.2397
- **ConvNeXt-only (e3)**: 0.2452

### Loss Reduction Rate (Early phase)
- **e0, e1**: 0.024 loss per epoch (fast convergence)
- **e2, e3**: 0.017 loss per epoch (slower, plateau earlier)

### Tensor Shapes to Know
- Student intermediate: `(B*N, 1024, 16, 44)` where B=2, N=6 cameras
- Teacher (DINOv2): `(N, 1024, 28, 44)` pre-interpolation
- Teacher (ConvNeXt stage2): `(B*N, 384, fH, fW)` on-the-fly
- Depth logits: `(B*N, 88, 16, 44)` (88 depth bins)
- UFM depth GT: `(N, 16, 44)` in meters

### Config Parameters to Know
- `interpolate_student_to_teacher`: False (default, teacher→student)
- `normalize_in_alignment`: True (L2-normalize per-pixel)
- `convnext_channel_align`: 'student_to_teacher' (project 1024→384ch)
- `use_kl_gaussian`: False (hard cross-entropy for UFM loss)

---

## Cheat Sheet for Quick Reference

### DINOv2 Path Summary
```
1. Load precomputed NPZ: {cam_name}/source_encoder_{layer}
2. Stack per-camera: (N, C, H, W)
3. Interpolate to common spatial res (teacher→student)
4. L2-normalize per-position
5. (Optional) Project channels 1×1 conv
6. Cosine similarity loss
```

### UFM Depth Path Summary
```
1. Load NPZ: depth (450, 800), valid (450, 800)
2. Clip [1.0, 45.0m]
3. Resize (256, 704) nearest
4. Downsample (16, 44) nearest
5. Quantize to bin: bin = floor((depth - 1) / 0.5), clamp [0, 87]
6. Cross-entropy loss with ignore_index=-1
```

### ConvNeXt Path Summary
```
1. Run forward on-the-fly: ConvNextTeacher.forward_stage(imgs)
2. Output: (B*N, 384, fH, fW)
3. Project student if needed: 1×1 conv (1024→384)
4. L2-normalize both
5. Cosine similarity loss (same as DINOv2)
```

---

## Files at a Glance

| File | Purpose | Pages | Reading Time |
|------|---------|-------|--------------|
| [distillation_alignment_pipeline.md](doc/distillation_alignment_pipeline.md) | Feature stacking & alignment detailed walkthrough | 8 | 12 min |
| [dinov2_loading_pipeline.md](doc/dinov2_loading_pipeline.md) | DINOv2 feature loading (file format to model consumption) | 10 | 15 min |
| [ufm_depth_pipeline.md](doc/ufm_depth_pipeline.md) | UFM depth raw→loss complete pipeline | 9 | 14 min |
| [hooks_internals.md](doc/hooks_internals.md) | Visualization hooks (TensorBoard logging logic) | 12 | 18 min |
| [numeric_results.md](doc/numeric_results.md) | Training curves, loss breakdowns, experiment configs | 10 | 16 min |
| [appendix_configs_commands.md](doc/appendix_configs_commands.md) | Full configs (YAML), training commands, troubleshooting | 14 | 20 min |
| **TOTAL** | **Comprehensive defense documentation** | **63 pages** | **95 min** |

---

## Pro Tips for Defense

1. **Print a hardcopy** of this index (1 page) — keep on you during exam
2. **Have code open**: bevdet_occ.py, loading.py, ufm_depth_loss.py on your laptop for live code walkthrough
3. **Memorize Figure 1**: Distillation block diagram (stack → interp → norm → proj → loss)
4. **Know your loss values**: e0=0.0873, e1=0.0888 (can quote off-the-cuff)
5. **Practice talking through** Section C of distillation_alignment_pipeline.md (concrete 6,1024,16,44 example) — examiners love concrete numbers
6. **Have TensorBoard screenshots ready** (hooks_internals.md figures) showing feature magnitude heatmaps over epochs
7. **Cite code line ranges** when explaining: e.g., "Line 283-309 in bevdet_occ.py does the stacking"

---

## Last-Minute Checklist (Before Defense)

- [ ] Can you explain the 6 steps of feature alignment (distillation_alignment_pipeline.md#A)?
- [ ] Can you draw the UFM depth preprocessing pipeline (5 boxes, arrows)?
- [ ] Can you cite the loss formulas exactly (numeric_results.md#B)?
- [ ] Do you know the tensor shapes at each pipeline step?
- [ ] Can you explain why e1 converges faster than e2?
- [ ] Can you reproduce training in 5 lines of bash?
- [ ] Do you know what negative loss in e0C means?
- [ ] Can you explain L2-normalization's role in alignment?

---

## Contact & Updates

- **Docs location**: `/home/paa5rng/workspace/FlashOcc/doc/`
- **Config location**: `/home/paa5rng/workspace/FlashOcc/projects/configs/flashocc/full/`
- **Training logs**: `/home/paa5rng/workspace/FlashOcc/work_dirs_full/allepochs_corrected/`
- **Last updated**: June 23, 2026

---

## Full Document List

### Core Pipeline Docs (Read First)
1. [distillation_alignment_pipeline.md](doc/distillation_alignment_pipeline.md) — feature alignment step-by-step
2. [ufm_depth_pipeline.md](doc/ufm_depth_pipeline.md) — UFM depth raw→loss
3. [dinov2_loading_pipeline.md](doc/dinov2_loading_pipeline.md) — DINOv2 feature loading

### Supporting Docs
4. [hooks_internals.md](doc/hooks_internals.md) — visualization & TensorBoard logging
5. [numeric_results.md](doc/numeric_results.md) — quantitative results & configs

### Reference & Reproduction
6. [appendix_configs_commands.md](doc/appendix_configs_commands.md) — configs, commands, troubleshooting
7. **THIS FILE**: [INDEX & DEFENSE GUIDE](doc/DEFENSE_INDEX.md) ← You are here

---

**Good luck with your defense! You have comprehensive, detailed, code-cited documentation for every aspect of the distillation pipeline. ✨**

*Generated: June 23, 2026. Tailored for thesis examination & defense.*
