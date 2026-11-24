"""Joint COCO body-keypoint and COCO-WholeBody hand-box training."""
_base_ = ['./ViTPose_base_coco_256x192.py']

data_root = '/data_hdd/xueyufei/data/coco'
data_cfg = dict(
    image_size=[192, 256],
    heatmap_size=[48, 64],
    num_output_channels=17,
    num_joints=17,
    dataset_channel=[list(range(17))],
    inference_channel=list(range(17)),
    soft_nms=False,
    nms_thr=1.0,
    oks_thr=0.9,
    vis_thr=0.2,
    use_gt_bbox=False,
    det_bbox_thr=0.0,
    bbox_file=(f'{data_root}/person_detection_results/'
               'COCO_val2017_detections_AP_H_56_person.json'))

# Match the base COCO pose augmentation. TopDownRandomFlip and TopDownAffine
# also transform hand box targets when those fields are present.
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownRandomFlip', flip_prob=0.5),
    dict(type='TopDownHalfBodyTransform', num_joints_half_body=8,
         prob_half_body=0.3),
    dict(type='TopDownGetRandomScaleRotation', rot_factor=40,
         scale_factor=0.5),
    dict(type='TopDownAffine', use_udp=True),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225]),
    dict(type='TopDownGenerateTarget', sigma=2, encoding='UDP',
         target_type='GaussianHeatmap'),
    dict(
        type='Collect',
        keys=['img', 'target', 'target_weight',
              'hand_box_target', 'hand_box_valid', 'hand_label',
              'hand_truncation_target'],
        meta_keys=[
            'image_file', 'joints_3d', 'joints_3d_visible', 'center', 'scale',
            'rotation', 'bbox_score', 'flip_pairs'
        ])
]

model = dict(
    hand_detection_head=dict(
        in_channels=768,
        hidden_channels=256,
        loss_weight=1.0,
        class_loss_weight=1.0,
        box_loss_weight=1.0,
        truncation_loss_weight=1.0))

data = dict(
    samples_per_gpu=32,
    train=dict(
        type='TopDownCocoHandDetectionDataset',
        ann_file=f'{data_root}/annotations/coco_wholebody_train_v1.0.json',
        img_prefix=f'{data_root}/train2017/',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dataset_info={{_base_.dataset_info}}),
    val=dict(
        ann_file=f'{data_root}/annotations/coco_wholebody_val_v1.0.json',
        img_prefix=f'{data_root}/val2017/'),
    test=dict(
        ann_file=f'{data_root}/annotations/coco_wholebody_val_v1.0.json',
        img_prefix=f'{data_root}/val2017/'))

# Use WholeBody validation annotations so hand boxes are available for checks.
