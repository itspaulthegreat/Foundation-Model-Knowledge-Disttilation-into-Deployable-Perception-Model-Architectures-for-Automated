# projects/configs/flashocc/mini/flashocc-r50-mini-e6.py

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
    'flip': False,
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
        dinov2_root='../ufm_nuscenes/jobs/dinov2_features/Mini_Flip',
        use_encoder_layer=1,
        use_flip_features=True,
        debug=False
    ),
     dict(
        type='LoadUFMDepth',
        ufm_depth_root='../ufm_nuscenes/jobs/ufm_depth/Mini',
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
              'mask_lidar', 'mask_camera', 'dinov2_encoder_features','ufm_depth_gt', 'ufm_depth_valid']
    )
]

# ✅ TEST PIPELINE - MUST MATCH TRAINING CONFIG
test_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=False,  # ← Changed from True
        data_config=data_config,  # ← Uses SAME config as training
        sequential=False,
        use_ufm_resize=True,
    ),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,  # ← Uses SAME BDA config
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
            'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        is_train=False),  # ← Changed from True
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
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_train.pkl',
        pipeline=train_pipeline,  # ← Uses train_pipeline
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
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_val.pkl',
        pipeline=test_pipeline,  # ✅ ADDED: Use test_pipeline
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
        test_mode=True,  # ✅ ADDED
        box_type_3d='LiDAR',
        stereo=False,
        filter_empty_gt=False,
        img_info_prototype='bevdet',
    ),
    test=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_val.pkl',
        pipeline=test_pipeline,  # ✅ ADDED: Use test_pipeline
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
        test_mode=True,  # ✅ ADDED
        box_type_3d='LiDAR',
        stereo=False,
        filter_empty_gt=False,
        img_info_prototype='bevdet',
    ),
)

# ✅ DISTILLATION SETTINGS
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
    ufm_depth_loss=dict(
        type='UFMDepthDistillationLoss',
        depth_min=1.0,       # must match grid_config depth[0]
        depth_max=45.0,      # must match grid_config depth[1]
        num_bins=88,         # must match self.D in LSSViewTransformer
        loss_weight=0.5,     # start small, tune later
        min_valid_pixels=50, # skip if UFM depth too sparse
    ),
    # ✅ Loss configuration (only loss-related params)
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
    
    # ✅ Model-level distillation parameters (moved outside distillation_loss)
    distill_layer='layer2',
    training_stage='full',
    normalize_in_alignment=True,
    interpolate_student_to_teacher=False,
    
)


custom_hooks = [
    dict(type='FeatureMapVisHook', reduction='l2', interval_epochs=1, max_cams=6),
    # ── BEV depth ray visualization ──────────────────────────────────────────
    # Logs 3 TensorBoard panels every epoch from a fixed reference scene:
    #   depth_bev/b0_pred_left__gt_right  – BEV ray activation vs UFM GT
    #   depth_bev/expected_depth_per_cam  – weighted-mean depth image per cam
    #   depth_bev/entropy_per_cam__low_is_confident – Shannon entropy (↓ = better)
    #   depth_bev/mean_entropy            – scalar for plotting over epochs
    dict(
        type='DepthBEVVisHook',
        interval_epochs=1,
        grid_config=dict(
            x=[-40.0, 40.0, 0.4],
            y=[-40.0, 40.0, 0.4],
            depth=[1.0, 45.0, 0.5],
        ),
        bev_size=200,
    ),
]

runner = dict(type='EpochBasedRunner', max_epochs=12)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=100,
    warmup_ratio=0.001,
    step=[10, ],
)

checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(interval=1, start=10, pipeline=None)

work_dir = './work_dirs/mini_e6_ufm_resize'
load_from = "ckpts/bevdet-r50-cbgs.pth"

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
        dict(
            type='TensorboardLoggerHook',
            log_dir=None  # ← train.py will set this to work_dir/tf_logs
        ),
    ]
)

