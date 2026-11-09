# projects/configs/flashocc/mini/flashocc-r50-mini-e6.py

_base_ = ['../flashocc-r50.py']
custom_imports = dict(
    imports=[
        'projects.mmdet3d_plugin.models',  # ← This triggers all __init__.py imports
    ],
    allow_failed_imports=False
)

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
        dinov2_root='../ufm_nuscenes/jobs/dinov2_features/Mini',
        use_encoder_layer=1,
        debug=False
    ),
    dict(
        type='LoadUFMDepth',
        ufm_depth_root='../ufm_nuscenes/jobs/ufm_depth/Mini',
        downsample_factor=16,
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
              'mask_lidar', 'mask_camera', 'dinov2_encoder_features']
    )
]

# ... (rest of config)

# ✅ Use MINI PKL files
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_train.pkl',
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
        max_scene=None,
    ),
    val=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_val.pkl',
    ),
    test=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_mini_val.pkl',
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
    use_depth_recon=True,
        img_depth_head=dict(
        type='ImageDepthHead',
        in_channels=1024,  # layer2 output
        mid_channels=256,
        depth_min=1.0,
        depth_max=45.0,
        use_sigmoid=True,
        loss_depth=dict(
            type='SmoothL1Loss',
            reduction='none',
            loss_weight=3.0,  # ← CONFIGURABLE WEIGHT
            beta=1.0,
        ),
    ),
    
    # (Optional) BEV depth head
    bev_depth_head=None,  # Not implemented yet
)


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
    hooks=[dict(type='TextLoggerHook')]
)