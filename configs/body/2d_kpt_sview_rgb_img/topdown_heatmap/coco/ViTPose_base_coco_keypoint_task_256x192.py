"""Stage 1: freeze the COCO backbone and adapt heads to egocentric data."""
_base_ = ['./ViTPose_base_coco_256x192.py']

load_from = 'work_dirs/ViTPose_base_coco_256x192/epoch_210.pth'
optimizer = dict(
    _delete_=True, type='AdamW', lr=1e-4, weight_decay=0.01,
    paramwise_cfg=dict(custom_keys={'truncation_head': dict(lr_mult=10.)}))
lr_config = dict(warmup_iters=20, step=[20, 25])
total_epochs = 30
checkpoint_config = dict(interval=1, max_keep_ckpts=2)
log_config = dict(interval=5)
evaluation = dict(_delete_=True, interval=1,
                  metric=['EPE', 'PCK', 'TruncationAccuracy'],
                  save_best='EPE', rule='less')
model = dict(backbone_trainable_blocks=0,
             truncation_head=dict(in_channels=768, num_joints=17,
                                  joint_indices=[5, 6, 7, 8, 9, 10],
                                  loss_weight=1.0))

task_root = ('/data_hdd/xueyufei/annotation/2d_keypoints_gt_annotations/'
             'annotation_task_782_b297568de41a4d1daac93398aa2c8d0e_20261110113130')
task_data_cfg = dict(
    image_size=[192, 256], heatmap_size=[48, 64],
    num_output_channels=17, num_joints=17,
    dataset_channel=[list(range(17))], inference_channel=list(range(17)),
    soft_nms=False, nms_thr=1.0, oks_thr=0.9, vis_thr=0.2,
    use_gt_bbox=True, det_bbox_thr=0.0, bbox_file='')

# Full-frame egocentric images have no reliable body-centered crop or rotation.
# Keep every labeled limb in view; retain the base normalization and UDP targets.
task_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownRandomFlip', flip_prob=0.5),
    dict(type='TopDownAffine', use_udp=True),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225]),
    dict(type='TopDownGenerateTarget', sigma=2, encoding='UDP',
         target_type='GaussianHeatmap'),
    dict(type='Collect', keys=['img', 'target', 'target_weight'],
         meta_keys=['image_file', 'joints_3d', 'joints_3d_visible', 'center',
                    'scale', 'rotation', 'bbox_score', 'flip_pairs',
                    'truncation']),
]
task_train = dict(
    type='TopDownKeypointTaskDataset',
    ann_file=f'{task_root}/annotation.json',
    img_prefix=f'{task_root}/images/', data_cfg=task_data_cfg,
    split='train', val_ratio=0.2, split_gap=5, keep_truncated=True,
    pipeline=task_train_pipeline,
    dataset_info={{_base_.dataset_info}})

data = dict(
    samples_per_gpu=16,
    train=task_train,
    val=dict(type='TopDownKeypointTaskDataset',
             ann_file=f'{task_root}/annotation.json', split='val',
             val_ratio=0.2, split_gap=5, keep_truncated=True,
             img_prefix=f'{task_root}/images/', data_cfg=task_data_cfg),
    test=dict(type='TopDownKeypointTaskDataset',
              ann_file=f'{task_root}/annotation.json', split='val',
              val_ratio=0.2, split_gap=5, keep_truncated=True,
              img_prefix=f'{task_root}/images/', data_cfg=task_data_cfg))
