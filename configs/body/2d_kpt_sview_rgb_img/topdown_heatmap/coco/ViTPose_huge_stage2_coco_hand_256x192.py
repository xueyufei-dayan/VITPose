"""Infer with ViTPose Huge or fine-tune its hand and egobody box heads."""
_base_ = ['./ViTPose_huge_keypoint_task_stage2_256x192.py']

load_from = ('work_dirs/ViTPose_huge_keypoint_two_stage_yolo_margin20/'
             'stage2_epoch_30_with_coco_hand.pth')
model = dict(
    hand_detection_head=dict(
        _delete_=True, in_channels=1280, hidden_channels=256),
    body_box_head=dict(in_channels=1280, hidden_channels=128),
    backbone_trainable_blocks=0,
    train_hand_only=True)

optimizer = dict(_delete_=True, type='AdamW', lr=1e-4, weight_decay=0.01)
lr_config = dict(warmup_iters=20, step=[7, 9])
total_epochs = 10
checkpoint_config = dict(interval=1, max_keep_ckpts=2, save_optimizer=True)
log_config = dict(interval=20)
evaluation = dict(
    interval=1,
    metric=['BodyBoxMeanIoU', 'BodyBoxIoU50', 'ProposalBoxMeanIoU',
            'HandBoxIoU50', 'HandExistAccuracy'],
    save_best='BodyBoxMeanIoU', rule='greater')

detection_root = '/data_hdd/xueyufei/annotation/2d_annotation_train/detection_2d'
person_box_cache = dict(
    yolo_weights='/data_hdd/models/_DATA/yolodet_person/yolo11n.pt',
    batch_size=8, person_score_threshold=0.5, yolo_iou_threshold=0.7,
    yolo_imgsz=640)
person_bbox_file = 'work_dirs/ViTPose_huge_task_body_hand_box/person_boxes.json'
data = dict(
    samples_per_gpu=16,
    train=dict(
        keypoint_dir=None, detection_dir=f'{detection_root}/train', split='all',
        with_body_boxes=True, person_bbox_file=person_bbox_file,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='TopDownRandomFlip', flip_prob=0.5),
            dict(type='TopDownAffine', use_udp=True),
            dict(type='ToTensor'),
            dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225]),
            dict(type='Collect',
                 keys=['img', 'hand_box_target', 'hand_box_valid', 'hand_label',
                       'hand_truncation_target', 'body_box_target', 'body_box_valid'],
                 meta_keys=['image_file']),
        ]),
    val=dict(keypoint_dir=None, detection_dir=f'{detection_root}/eval',
             split='all', with_body_boxes=True, person_bbox_file=person_bbox_file),
    test=dict(keypoint_dir=None, detection_dir=f'{detection_root}/eval',
              split='all', with_body_boxes=True, person_bbox_file=person_bbox_file))
