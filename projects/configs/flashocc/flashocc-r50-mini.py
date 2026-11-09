# projects/configs/flashocc/flashocc-r50-mini.py

_base_ = ['./flashocc-r50.py']

# Override dataset paths to use mini
data_root = '.data/cache/'

# Point to mini dataset annotations
train_ann_file = data_root + 'bevdetv2-nuscenes_infos_mini_train.pkl'
val_ann_file = data_root + 'bevdetv2-nuscenes_infos_mini_val.pkl'

# Override data config without using _base_ attributes
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=train_ann_file,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR',
    ),
    val=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=val_ann_file,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=True,
        box_type_3d='LiDAR',
    ),
    test=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=val_ann_file,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=True,
        box_type_3d='LiDAR',
    )
)

# Reduce epochs for mini dataset
runner = dict(type='EpochBasedRunner', max_epochs=6)

# Adjust learning rate schedule for mini
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=100,
    warmup_ratio=0.001,
    step=[4, ])

# Adjust evaluation
evaluation = dict(interval=1, start=1)

# ============================================================================
# ✅ DISTILLATION CONFIGURATION
# ============================================================================

# Override model to add distillation parameters
model = dict(
    type='BEVDetOCC',
    
    # Distillation loss configuration
    distillation_loss=dict(
        type='DistillationLoss',
        loss_type='cosine',  # 'pkd', 'attention', or 'combined'
        loss_weight=0.7,       # λ (lambda) weight
        alpha=0.5,             # PKD weight (if combined)
        beta=0.5,              # Attention weight (if combined)
    ),
    
    # Which ResNet layer to use as student features
    distill_layer='layer2',  # layer2 = 1024 channels (matches DINOv2)
)