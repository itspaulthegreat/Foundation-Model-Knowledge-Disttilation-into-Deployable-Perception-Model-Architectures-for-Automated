# projects/configs/flashocc/flashocc-r50-filtered-val.py

_base_ = ['./flashocc-r50.py']

# ============================================================================
# FILTERED VALIDATION - Match Training Scene Range
# ============================================================================

# Data paths
data_root = 'data/nuscenes/'

# Import test pipeline from base config
# We can't reference _base_.test_pipeline directly, so we redefine it
test_pipeline = [
    dict(type='PrepareImageInputs', 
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

# Override data config with scene filtering
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    
    # Val dataset with scene filter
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
        use_valid_flag=True,
        box_type_3d='LiDAR',
        
        # ✅ KEY: Filter to training scenes
        max_scene='scene-0588',
    ),
    
    # Test dataset (same as val)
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
        
        # ✅ KEY: Filter to training scenes
        max_scene='scene-0588',
    ),
)