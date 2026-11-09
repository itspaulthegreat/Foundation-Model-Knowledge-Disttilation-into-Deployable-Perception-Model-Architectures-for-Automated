# projects/configs/flashocc/mini/0B-flashocc-r50-mini-finetune.py

_base_ = ['./0A-flashocc-r50-mini-distill-ufm-resize-match.py']

# ✅ OVERRIDE: Change training stage
model = dict(
    training_stage='finetune',  # ← Freeze backbone, train BEV+Occ
    distillation_loss=None,      # ← Turn OFF distillation
)

# ✅ OVERRIDE: Load pre-trained backbone
load_from = './work_dirs_mini/allepochs/Resize_like_ufm_noaug_test_val/mini_e0A/pretrain/epoch_12_ema.pth'

# ✅ OVERRIDE: Adjust learning rate (fine-tuning uses smaller LR)
optimizer = dict(
    type='AdamW', 
    lr=1e-4,  # ← Standard FlashOcc LR
    weight_decay=1e-2
)

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=100,
    warmup_ratio=0.001,
    step=[10],  # ← Decay later
)

# ✅ OVERRIDE: Checkpoint config
checkpoint_config = dict(
    interval=1, 
    max_keep_ckpts=3,
)

# ✅ OVERRIDE: Evaluation
evaluation = dict(
    interval=1, 
    start=10,  # ← Start evaluation from epoch 10
    pipeline=None,
)

# ✅ OVERRIDE: Work directory
work_dir = './work_dirs/mini_finetune'