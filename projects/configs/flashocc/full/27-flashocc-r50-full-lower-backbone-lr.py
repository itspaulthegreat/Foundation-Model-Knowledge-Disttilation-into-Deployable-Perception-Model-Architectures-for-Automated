# projects/configs/flashocc/full/27-flashocc-r50-full-lower-backbone-lr.py
#
# Template: full training with a LOWER learning rate for the backbone only.
# Everything else (neck, LSS, BEV encoder, head) uses the base lr = 1e-4.
# Backbone (img_backbone) uses base_lr * BACKBONE_LR_MULT.
#
# ── HOW TO CREATE EXPERIMENT VARIANTS ───────────────────────────────────────
# This file is a template. Copy it and change the two values below:
#
#   BACKBONE_LR_MULT  — ratio of backbone LR to base LR
#   work_dir          — unique output directory for this run
#
# Suggested variants to run in parallel:
#
#   Variant A (this file): BACKBONE_LR_MULT = 0.1  → backbone lr = 1e-5
#     work_dir: ./work_dirs_full/27A_lower_backbone_lr_0p1
#
#   Variant B (new file):  change BACKBONE_LR_MULT = 0.01 → backbone lr = 1e-6
#     work_dir: ./work_dirs_full/27B_lower_backbone_lr_0p01
#
#   Variant C (new file):  change BACKBONE_LR_MULT = 0.0  → backbone frozen (no grad update)
#     Note: lr_mult=0.0 prevents optimizer updates but NOT gradient computation.
#           Use training_stage='finetune' (config 26) for a true hard freeze.
#
# ── WHY LOWER BACKBONE LR? ───────────────────────────────────────────────────
# The backbone starts from a pretrained checkpoint (bevdet-r50-cbgs.pth).
# A large LR risks catastrophic forgetting of ImageNet features early in
# training.  A smaller backbone LR lets BEV/head adapt faster while the
# backbone slowly fine-tunes.  This is a common trick in transfer learning.
#
# ── COMPARISON MATRIX ────────────────────────────────────────────────────────
#   config 1  — baseline: all components at lr=1e-4
#   config 26 — backbone hard-frozen (lr=0 effectively), BEV at 1e-4
#   config 27 — backbone at lr=1e-5, BEV at 1e-4  ← this file (Variant A)
#   (copy 27)  — backbone at lr=1e-6, BEV at 1e-4  ← Variant B

_base_ = ['../flashocc-r50.py']

# ─── CHANGE THIS to create new experiments ───────────────────────────────────
BACKBONE_LR_MULT = 0.1   # backbone gets 1/10 of the base LR  →  1e-5
# ─────────────────────────────────────────────────────────────────────────────

data_root = 'data/nuscenes/'

data_config = {
    'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
    'Ncams': 6,
    'input_size': (256, 704),
    'src_size': (900, 1600),
    'resize': (0.0, 0.0),
    'rot': (0.0, 0.0),
    'flip': False,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

bda_aug_conf = dict(
    rot_lim=(0., 0.),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.0,
    flip_dy_ratio=0.0
)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config,
        sequential=False,
        use_ufm_resize=True,
    ),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        is_train=True),
    dict(type='LoadOccGTFromFile'),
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
    dict(type='DefaultFormatBundle3D',
         class_names=[
             'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
             'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
         ]),
    dict(
        type='Collect3D',
        keys=['img_inputs', 'gt_depth', 'voxel_semantics',
              'mask_lidar', 'mask_camera']
    )
]

test_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=False,
        data_config=data_config,
        sequential=False,
        use_ufm_resize=True,
    ),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        is_train=False),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
                ],
                with_label=False),
            dict(type='Collect3D', keys=['points', 'img_inputs'])
        ])
]

data = dict(
    samples_per_gpu=4,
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
    ),
    val=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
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
        stereo=False,
        filter_empty_gt=False,
        img_info_prototype='bevdet',
    ),
    test=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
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
        stereo=False,
        filter_empty_gt=False,
        img_info_prototype='bevdet',
    ),
)

model = dict(
    type='BEVDetOCC',
    img_view_transformer=dict(
        type='LSSViewTransformer',
        grid_config=dict(
            x=[-40, 40, 0.4],
            y=[-40, 40, 0.4],
            z=[-1, 5.4, 6.4],
            depth=[1.0, 45.0, 0.5]
        ),
        input_size=(256, 704),
        in_channels=256,
        out_channels=64,
        sid=False,
        collapse_z=True,
        downsample=16,
    )
)

runner = dict(type='EpochBasedRunner', max_epochs=24)

# ── KEY: paramwise_cfg gives backbone a different LR ─────────────────────────
# mmcv matches parameter names by substring — any param whose name contains
# 'img_backbone' gets lr multiplied by BACKBONE_LR_MULT.
# The neck, LSS transformer, BEV encoder, and head all use the base lr=1e-4.
#
# To create a variant:
#   1. Copy this file
#   2. Change BACKBONE_LR_MULT at the top (e.g. 0.01 for 1e-6)
#   3. Change work_dir below (e.g. 27B_lower_backbone_lr_0p01)
#   4. Submit as a new BSub job
optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=1e-2,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=BACKBONE_LR_MULT),
        }
    )
)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[20],
)

checkpoint_config = dict(interval=1, max_keep_ckpts=-1)
evaluation = dict(
    interval=1,
    metric='mIoU',
    by_epoch=True,
)

# ── CHANGE work_dir when creating a new variant ──────────────────────────────
work_dir = './work_dirs_full/27A_full_lower_backbone_lr_0p1'
load_from = None

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
        dict(type='TensorboardLoggerHook', log_dir=None),
    ]
)

custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
    dict(type='EMASwapHook', priority='BELOW_NORMAL'),
    dict(
        type='DepthBEVVisHook',
        interval_epochs=1,
        grid_config=dict(
            x=[-40.0, 40.0, 0.4],
            y=[-40.0, 40.0, 0.4],
            z=[-1.0, 5.4, 6.4],
            depth=[1.0, 45.0, 0.5],
        ),
        bev_size=200,
    ),
]

test_data_config = None
