"""Stage 1: freeze the COCO-pretrained backbone and adapt all heads to the
task data (keypoint_2d arm joints + detection_2d hand boxes)."""
_base_ = ['./ViTPose_base_coco_256x192.py']

load_from = ('/home/yufei/opensource/ViTPose/work_done/'
             'ViTPose_base_coco_wholebody_hand_joint_256x192_cropfiltered/'
             'latest.pth')

optimizer = dict(
    _delete_=True, type='AdamW', lr=1e-4, weight_decay=0.01,
    paramwise_cfg=dict(custom_keys={'truncation_head': dict(lr_mult=10.)}))
lr_config = dict(warmup_iters=20, step=[20, 25])
total_epochs = 30
checkpoint_config = dict(interval=5, max_keep_ckpts=2)
log_config = dict(interval=50)
evaluation = dict(
    _delete_=True, interval=1,
    metric=['EPE', 'PCK', 'TruncationAccuracy', 'HandExistAccuracy',
            'HandBoxIoU50'],
    save_best='EPE', rule='less')

model = dict(
    backbone_trainable_blocks=0,
    truncation_head=dict(in_channels=768, num_joints=17,
                         joint_indices=[5, 6, 7, 8, 9, 10],
                         loss_weight=1.0),
    hand_detection_head=dict(
        in_channels=768, hidden_channels=256,
        loss_weight=1.0, class_loss_weight=1.0,
        box_loss_weight=1.0, truncation_loss_weight=1.0))

data_root = '/data_hdd/xueyufei/annotation/2d_annotation_train'
task_data_cfg = dict(
    image_size=[192, 256], heatmap_size=[48, 64],
    num_output_channels=17, num_joints=17,
    dataset_channel=[list(range(17))], inference_channel=list(range(17)),
    soft_nms=False, nms_thr=1.0, oks_thr=0.9, vis_thr=0.2,
    use_gt_bbox=True, det_bbox_thr=0.0, bbox_file='')

# Full-frame keypoint samples and egobody-cropped detection samples share the
# base UDP pipeline; flip also swaps hand sides, and TopDownAffine produces
# the crop-normalized hand box targets and geometric truncation targets.
task_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownRandomFlip', flip_prob=0.5),
    dict(type='TopDownAffine', use_udp=True),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225]),
    dict(type='TopDownGenerateTarget', sigma=2, encoding='UDP',
         target_type='GaussianHeatmap'),
    dict(type='Collect',
         keys=['img', 'target', 'target_weight', 'hand_box_target',
               'hand_box_valid', 'hand_label', 'hand_truncation_target'],
         meta_keys=['image_file', 'joints_3d', 'joints_3d_visible', 'center',
                    'scale', 'rotation', 'bbox_score', 'flip_pairs',
                    'truncation']),
]

task_train = dict(
    _delete_=True,
    type='TopDownTaskHandDetectionDataset',
    keypoint_dir=f'{data_root}/keypoint_2d',
    detection_dir=f'{data_root}/detection_2d',
    data_cfg=task_data_cfg, pipeline=task_train_pipeline,
    split='train', val_ratio=0.2, keep_truncated=True,
    absent_hand_as_negative=True,
    dataset_info={{_base_.dataset_info}})

# bbox_id in the meta keys keeps the dataset evaluate() aligned per sample
# even with batched validation.
task_val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownAffine', use_udp=True),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225]),
    dict(type='Collect', keys=['img'],
         meta_keys=['image_file', 'center', 'scale', 'rotation', 'bbox_score',
                    'flip_pairs', 'bbox_id']),
]

data = dict(
    samples_per_gpu=16,
    train=task_train,
    val=dict(
        _delete_=True,
        type='TopDownTaskHandDetectionDataset',
        keypoint_dir=f'{data_root}/keypoint_2d',
        detection_dir=f'{data_root}/detection_2d',
        data_cfg=task_data_cfg, pipeline=task_val_pipeline, split='val',
        val_ratio=0.2, keep_truncated=True, absent_hand_as_negative=True,
        dataset_info={{_base_.dataset_info}}),
    test=dict(
        _delete_=True,
        type='TopDownTaskHandDetectionDataset',
        keypoint_dir=f'{data_root}/keypoint_2d',
        detection_dir=f'{data_root}/detection_2d',
        data_cfg=task_data_cfg, pipeline=task_val_pipeline, split='val',
        val_ratio=0.2, keep_truncated=True, absent_hand_as_negative=True,
        dataset_info={{_base_.dataset_info}}))
