# flashocc-r50-full.py
_base_ = ['./flashocc-r50.py']

# ============================================================================
# SCENE FILTERING (Optional - can be overridden via CLI)
# ============================================================================
max_scene = None  # None = use all scenes, or set like 'scene-0588'

# Data paths
data_root = 'data/nuscenes/'

# Override train pipeline (NO DINOv2)
train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=dict(
            cams=['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 
                  'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
            Ncams=6,
            input_size=(256, 704),
            src_size=(900, 1600),
            resize=(-0.06, 0.11),
            rot=(-5.4, 5.4),
            flip=True,
            crop_h=(0.0, 0.0),
            resize_test=0.00,
        ),
        sequential=False),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=dict(
            rot_lim=(-0., 0.),
            scale_lim=(1., 1.),
            flip_dx_ratio=0.5,
            flip_dy_ratio=0.5
        ),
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
        data_config=dict(
            cams=['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                  'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
            Ncams=6,
            input_size=(256, 704),
            src_size=(900, 1600),
            resize=(-0.06, 0.11),
            rot=(-5.4, 5.4),
            flip=True,
            crop_h=(0.0, 0.0),
            resize_test=0.00,
        ),
        sequential=False),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=dict(
            rot_lim=(-0., 0.),
            scale_lim=(1., 1.),
            flip_dx_ratio=0.5,
            flip_dy_ratio=0.5
        ),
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

# Override data config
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
        max_scene=max_scene,  # ✅ NEW parameter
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
)

# Model config (NO distillation)
model = dict(
    type='BEVDetOCC',
)

# Optional full-flashocc checkpoint path.
# Set this only in flashocc-r50-full.py to avoid affecting other configs.
load_from = "ckpts/bevdet-r50-cbgs.pth"
resume_from = None

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
        dict(type='TensorboardLoggerHook', log_dir=None),
    ]
)