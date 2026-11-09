# projects/configs/flashocc/flashocc-r50-full-distill.py

_base_ = ['./flashocc-r50.py']

# ============================================================================
# FULL DATASET WITH DISTILLATION
# ============================================================================

# Optional scene filtering
max_scene = None  # Set to 'scene-0588' to limit, or None for all

# Data paths
data_root = 'data/nuscenes/'

# ✅ INCLUDE DINOv2 in train pipeline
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
    
    # ✅ FIXED: Correct path to DINOv2 features
    dict(
        type='LoadDINOv2Features',
        dinov2_root='../ufm_nuscenes/jobs/dinov2_features',  # ✅ CORRECTED
        use_encoder_layer=1,
        debug=True  # ✅ Enable debug to see what's happening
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
        max_scene=max_scene,  # ✅ Scene filtering
    ),
    val=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
    ),
)

# ✅ Enable distillation
model = dict(
    type='BEVDetOCC',
    distillation_loss=dict(
        type='DistillationLoss',
        loss_type='cosine',
        loss_weight=0.7,
    ),
    distill_layer='layer2',
)