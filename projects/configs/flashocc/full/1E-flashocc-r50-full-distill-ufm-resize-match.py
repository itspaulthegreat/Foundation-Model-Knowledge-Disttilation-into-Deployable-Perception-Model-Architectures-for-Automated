# projects/configs/flashocc/flashocc-r50-full-distill-ufm-resize-match.py

_base_ = ['../flashocc-r50.py'] 

data_root = 'data/nuscenes/'

# ✅ UFM-STYLE RESIZE (NO CROP)
data_config = {
    'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
    'Ncams': 6,
    'input_size': (256, 704),  # ✅ Matches UFM target (30×40 @ stride 16)
    'src_size': (900, 1600),
    
    # ✅ NO AUGMENTATION (for clean distillation)
    'resize': (0.0, 0.0),
    'rot': (0.0, 0.0),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

# ✅ NO BEV AUGMENTATION    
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
        use_ufm_resize=True,  # ✅ ENABLE UFM MODE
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
    
    # ✅ Load DINOv2 features
    dict(
        type='LoadDINOv2Features',
        dinov2_root='../ufm_nuscenes/jobs/dinov2_features/Full_Flip',
        use_encoder_layer=1,
        use_flip_features=True,
        debug=False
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

# ✅ TEST PIPELINE - MUST MATCH TRAINING CONFIG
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

# ✅ FULL DATASET (not mini)
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',  # ✅ FULL DATASET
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
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',  # ✅ FULL DATASET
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
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',  # ✅ FULL DATASET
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

# ✅ DISTILLATION SETTINGS (same as mini)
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
    
    distillation_loss=dict(
        type='CosineSimilarityLoss', #CosineSimilarityLoss/PKDLoss/AttentionLoss/CombinedDistillationLoss
        # use_cosine=False,
        # use_pkd=True,
        # use_attention=True,
        loss_weight=0.5,
        # cosine_weight=0.5,
        # pkd_weight=1,
        # attention_weight=0.5,
        normalize_features=False,
    ),
    
    # ✅ Model-level distillation parameters
    distill_layer='layer2',
    training_stage='full',
    normalize_in_alignment=True,
    interpolate_student_to_teacher=False,
)

# ✅ FULL DATASET TRAINING SETTINGS (24 epochs like baseline)
runner = dict(type='EpochBasedRunner', max_epochs=24)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[20, ],  # ✅ Step at epoch 20 (like baseline)
)

checkpoint_config = dict(interval=1, max_keep_ckpts=-1)
evaluation = dict(
    interval=1,        # Evaluate every epoch
    metric='mIoU',     # ← ADD THIS: tells it to compute mIoU
    # save_best='mIoU',  # ← AUTO-SAVE best checkpoint by mIoU
    # rule='greater',    # ← Higher mIoU is better
    by_epoch=True,
)

work_dir = './work_dirs/mini_ufm_resize_baseline'
load_from = None

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
            dict(
            type='TensorboardLoggerHook',
            log_dir=None  # ← train.py will set this to work_dir/tf_logs
        ),
         # ✅ ADD THIS LINE
    ]
)
custom_hooks = [
    dict(type='FeatureMapVisHook', reduction='l2', interval_epochs=1, max_cams=6),
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
]
test_data_config = None 