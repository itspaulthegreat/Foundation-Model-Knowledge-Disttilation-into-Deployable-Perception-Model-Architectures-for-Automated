# projects/configs/flashocc/flashocc-r50-stage1-backbone.py
_base_ = ['./flashocc-r50.py']

# ============================================================================
# STAGE 1: PRE-TRAIN BACKBONE ONLY WITH DISTILLATION
# ============================================================================

# Optional scene filtering
max_scene = None  # Set to 'scene-0588' to limit, or None for all

# Data paths
data_root = 'data/nuscenes/'

# ✅ NO IMAGE AUGMENTATION (matches precomputed DINOv2)
data_config = {
    'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
    'Ncams': 6,
    'input_size': (256, 704),
    'src_size': (900, 1600),
    
    'resize': (0.0, 0.0),      # ❌ NO random resize
    'rot': (0.0, 0.0),         # ❌ NO rotation
    'flip': False,             # ❌ NO horizontal flip
    'crop_h': (0.0, 0.0),      # ❌ NO vertical crop
    'resize_test': 0.00,
}

# ✅ NO BEV AUGMENTATION
bda_aug_conf = dict(
    rot_lim=(0., 0.),          # ❌ NO rotation
    scale_lim=(1., 1.),        # ❌ NO scaling
    flip_dx_ratio=0.0,         # ❌ NO horizontal flip
    flip_dy_ratio=0.0          # ❌ NO vertical flip
)

# Override train pipeline (WITH DINOv2)
train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config,
        sequential=False),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        is_train=True),
    dict(type='LoadOccGTFromFile'),
    
    # ✅ Load precomputed DINOv2 features
    dict(
        type='LoadDINOv2Features',
        dinov2_root='../ufm_nuscenes/jobs/dinov2_features',
        use_encoder_layer=1,
        debug=True
    ),
    
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(type='PointToMultiViewDepth', downsample=1, 
         grid_config=dict(
             x=[-40, 40, 0.4],
             y=[-40, 40, 0.4],
             z=[-1, 5.4, 6.4],
             depth=[1.0, 45.0, 0.5],
         )),
    
    # ✅ Format DINOv2 features
    dict(type='FormatDINOv2Features', stack_layers=True),
    
    dict(type='DefaultFormatBundle3D', 
         class_names=[
             'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
             'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
         ]),
    dict(
        type='Collect3D', 
        keys=['img_inputs', 'gt_depth', 'voxel_semantics',
              'mask_lidar', 'mask_camera', 'dinov2_encoder_features']
    )
]

# Override data config
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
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
        stereo=False,
        filter_empty_gt=False,
        img_info_prototype='bevdet',
        max_scene=max_scene,
    ),
    val=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
    ),
)

# ✅ STAGE 1 MODEL CONFIG
model = dict(
    type='BEVDetOCC',
    training_stage='backbone_only',  # ✅ KEY: Only train backbone
    distillation_loss=dict(
        type='DistillationLoss',
        loss_type='cosine',
        loss_weight=1.0,  # Higher weight since this is the only loss
        temperature=1.0,
        normalize_features=True,
    ),
    distill_layer='layer2',
)

# ✅ STAGE 1 TRAINING CONFIG
# Shorter training for stage 1 (just align backbone)
runner = dict(type='EpochBasedRunner', max_epochs=24)

# Higher learning rate for backbone (since it's the only trainable part)
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)

optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[4, ],  # Drop LR at epoch 4
)

# Save checkpoint for stage 2
checkpoint_config = dict(interval=1, max_keep_ckpts=3)

# Disable evaluation during stage 1 (occ loss is just for monitoring)
evaluation = None

# Work dir
work_dir = './work_dirs/flashocc-r50-stage1-backbone'

# Load pretrained weights
load_from = "ckpts/bevdet-r50-cbgs.pth"

# Logging
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
    ])