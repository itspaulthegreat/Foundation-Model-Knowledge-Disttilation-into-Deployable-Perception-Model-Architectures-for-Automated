# projects/configs/flashocc/full/23-flashocc-r50-full-distill-convnext.py
#
# ─── ConvNeXt On-the-fly Distillation ────────────────────────────────────────
# Distills knowledge from a frozen DINOv3 ConvNeXt-Small teacher into the
# FlashOcc ResNet-50 backbone — computed live each training step, no pre-saved
# feature files required.
#
# Teacher: facebook/dinov3-convnext-small-pretrain-lvd1689m
#   → ConvNeXt-Small, 50M params, distilled from ViT-7B via DINOv3 (arXiv 2508.10104)
#   → Stage 2 output: 16×44 @ 384ch (for 256×704 input, matches student resolution)
#
# Student: ResNet-50 x[0] (layer3 output, out_indices=(2,3))
#   → 16×44 @ 1024ch  (same spatial resolution as teacher stage 2!)
#   → Channel aligned via lazy 1×1 conv: 1024 → 384
#
# Loss:  CosineSimilarityLoss(loss_weight=0.5)  →  key: 'loss_convnext_distill'
# Stage: 'full' (all components trainable, distillation acts as auxiliary loss)
#
# ─── BEFORE RUNNING ──────────────────────────────────────────────────────────
# The teacher model is GATED on HuggingFace. Download it once:
#   pip install transformers huggingface_hub
#   huggingface-cli login
#   # Accept terms at: https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m
# Or set local_model_path= to a pre-downloaded snapshot directory.
#
# ─── KEY DIFFERENCES vs config 21 (DINOv2) ───────────────────────────────────
# 1. No LoadDINOv2Features / FormatDINOv2Features in pipeline
#    (no pre-saved .npz files needed, no dinov2_root path dependency)
# 2. convnext_teacher=dict(...) in model → triggers on-the-fly teacher inference
# 3. Loss key is 'loss_convnext_distill' instead of 'loss_distill'
# 4. No UFM depth (add ufm_depth_loss + LoadUFMDepth if desired)

_base_ = ['../flashocc-r50.py']

data_root = 'data/nuscenes/'

# ── No augmentation (cleaner distillation signal) ─────────────────────────────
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

# ── Train pipeline — NO DINOv2 steps needed ───────────────────────────────────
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
            use_lidar=False, use_camera=True, use_radar=False,
            use_map=False, use_external=False),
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

# ── Model ──────────────────────────────────────────────────────────────────────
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

    # ── ConvNeXt on-the-fly teacher ───────────────────────────────────────────
    # Set convnext_teacher=None to disable and fall back to the DINOv2 pipeline.
    #
    # Stage mapping for ConvNeXt-Small (256×704 input):
    #   extract_stage=2 -> encoder/stage2 -> 384ch @ 16x44 (matches student)
    convnext_teacher=dict(
        model_name='facebook/dinov3-convnext-small-pretrain-lvd1689m',
        extract_stage=2,
        local_model_path='/home/paa5rng/workspace/FlashOcc/dinov3_convnext_small_snapshot',
    ),

    # ── Distillation loss (shared function; acts on ConvNeXt teacher here) ────
    # Loss key in training log: 'loss_convnext_distill'
    # weight=0.1: lower than DINOv2 path (0.5) because ConvNeXt on-the-fly
    # starts with a random channel projection; too-high weight causes grad_norm
    # to hit the clip (5) every step.  Tune upward once loss is < 0.3.
    distillation_loss=dict(
        type='CosineSimilarityLoss',
        loss_weight=0.1,
        normalize_features=False,
    ),

    distill_layer='layer2',          # stored for reference; code always uses x[0]
    training_stage='full',           # train all components end-to-end
    normalize_in_alignment=True,     # L2-normalise before cosine loss
    interpolate_student_to_teacher=False,  # default: resize teacher -> student res
    convnext_channel_align='student_to_teacher',  # or 'teacher_to_student'
    # Must match actual backbone/teacher channel counts so the 1x1 projection is
    # registered at __init__ time and included in the optimizer from step 1.
    convnext_student_channels=1024,  # ResNet-50 out_indices=(2,3), x[0] = 1024ch
    convnext_teacher_channels=384,   # ConvNeXt-S stage2 = 384ch
    convnext_vis_stage_for_tb=2,  # TB-only stage: keep same as distillation stage (16x44)
    convnext_debug_print_steps=50,   # log first 50 steps + every 100 steps thereafter
)

# ── Training schedule ─────────────────────────────────────────────────────────
runner = dict(type='EpochBasedRunner', max_epochs=24)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[20],
)

checkpoint_config = dict(interval=1, max_keep_ckpts=5)
evaluation = dict(interval=1, pipeline=None)

work_dir = './work_dirs_full/23_full_convnext_distill'
load_from = None

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='OccupancyLoggerHook'),
        dict(
            type='TensorboardLoggerHook',
            log_dir=None,
        ),
    ]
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

test_data_config = None
