_base_ = ['../flashocc-r50.py']
data_root = 'data/nuscenes/'

# ✅ ORIGINAL FLASHOCC AUGMENTATION (flip + crop + resize)
data_config = {
    'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
    'Ncams': 6,
    'input_size': (256, 704),
    'src_size': (900, 1600),
    'resize': (-0.06, 0.11),  # ✅ RANDOM RESIZE
    'rot': (-5.4, 5.4),        # ✅ RANDOM ROTATION
    'flip': True,              # ✅ RANDOM FLIP
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

bda_aug_conf = dict(
    rot_lim=(-0., 0.),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5
)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config,
        sequential=False,
        use_ufm_resize=False,  # ✅ TEST ORIGINAL BEHAVIOR
    ),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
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
         class_names=['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                      'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(
        type='Collect3D', 
        keys=['img_inputs', 'gt_depth', 'voxel_semantics', 'mask_lidar', 'mask_camera']
    )
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,  # ✅ SINGLE WORKER FOR DEBUGGING
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_train.pkl',
        pipeline=train_pipeline,
        classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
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
)
log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),  # No log_dir parameter
    ]
)
model = dict(type='BEVDetOCC')
runner = dict(type='EpochBasedRunner', max_epochs=1)
work_dir = './work_dirs/test_original_flip'
load_from = None