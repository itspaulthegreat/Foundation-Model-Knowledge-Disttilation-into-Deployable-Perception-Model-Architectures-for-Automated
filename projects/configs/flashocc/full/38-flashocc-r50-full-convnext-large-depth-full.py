# projects/configs/flashocc/full/38-flashocc-r50-full-convnext-base-depth-full.py
#
# FULL-DATASET training with ConvNeXt-Large + UFM Depth
# - All training data, all occupancy labels
# - Teachers: ConvNeXt-Large stage2 (768ch, PKD) + UFM depth (loss_weight=0.5)
#   NOTE: depth supervision stays CE-over-bins (UFMDepthDistillationLoss);
#   cosine loss is not applicable to a categorical depth-bin distribution.

_base_ = ['../flashocc-r50.py']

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
        type='LoadUFMDepth',
        ufm_depth_root='../ufm_nuscenes/jobs/ufm_depth/Full',
        downsample_factor=16,
        depth_min=1.0,
        depth_max=45.0,
        debug=False,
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
    dict(type='DefaultFormatBundle3D',
         class_names=[
             'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
             'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
         ]),
    dict(
        type='Collect3D',
        keys=['img_inputs', 'gt_depth', 'voxel_semantics',
              'mask_lidar', 'mask_camera', 'ufm_depth_gt', 'ufm_depth_valid']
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
            use_lidar=False, use_camera=True, use_radar=False,
            use_map=False, use_external=False),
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
            use_lidar=False, use_camera=True, use_radar=False,
            use_map=False, use_external=False),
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
    ),

    convnext_teacher=dict(
        model_name='facebook/dinov3-convnext-large-pretrain-lvd1689m',
        extract_stage=2,
        local_model_path='/home/paa5rng/workspace/FlashOcc/dinov3_convnext_large_snapshot',
    ),

    distillation_loss=dict(
        type='PKDLoss',
        loss_weight=0.1,
    ),

    ufm_depth_loss=dict(
        type='UFMDepthDistillationLoss',
        depth_min=1.0,
        depth_max=45.0,
        num_bins=88,
        loss_weight=0.5,
        min_valid_pixels=50,
    ),

    distill_layer='layer2',
    training_stage='full',
    normalize_in_alignment=True,
    interpolate_student_to_teacher=False,
    convnext_channel_align='student_to_teacher',
    convnext_student_channels=1024,
    convnext_teacher_channels=768,
    convnext_vis_stage_for_tb=2,
    convnext_debug_print_steps=50,
)

custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
    dict(type='EMASwapHook', priority='BELOW_NORMAL'),
    dict(
        type='FeatureMapVisHook',
        reduction='l2',
        interval_epochs=1,
        max_cams=6,
        zoom_factor=8,
    ),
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

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
        dict(type='TensorboardLoggerHook', log_dir=None),
    ]
)

runner = dict(type='EpochBasedRunner', max_epochs=30)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[20, 27],
)

checkpoint_config = dict(interval=1, max_keep_ckpts=5)
evaluation = dict(interval=1, pipeline=None)

work_dir = './work_dirs_full/38_full_convnext_large_pkd_depth_full'
load_from = None

custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
    dict(type='EMASwapHook', priority='BELOW_NORMAL'),
    # FeatureMapVisHook now supports ConvNeXt frozen-reference (mode='convnext'):
    # - epoch 0: captures the first training batch (augmented)
    # - epoch 1+: re-runs student + ConvNeXt teacher on that SAME frozen scene,
    #   so you see cosine-similarity and magnitude maps evolve over epochs on a
    #   consistent reference rather than a random new batch each time.
    dict(
        type='FeatureMapVisHook',
        reduction='l2',
        interval_epochs=1,
        max_cams=6,
        zoom_factor=8,
    ),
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
