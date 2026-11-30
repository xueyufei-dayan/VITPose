"""Adapt the COCO body channels of the fused ViTPose+ Huge checkpoint."""
_base_ = ['./ViTPose_base_task_hand_joint_256x192.py']

# The launcher converts the WholeBody checkpoint before supplying load_from.
load_from = None

model = dict(
    backbone=dict(embed_dim=1280, depth=32, num_heads=16),
    keypoint_head=dict(in_channels=1280, out_channels=17),
    truncation_head=dict(in_channels=1280),
    hand_detection_head=None,
    test_cfg=dict(flip_test=False))

evaluation = dict(metric=['EPE', 'PCK', 'TruncationAccuracy'])
keypoint_root = '/data_hdd/xueyufei/annotation/2d_annotation_train/keypoint_2d'
data = dict(
    samples_per_gpu=16,
    train=dict(keypoint_dir=f'{keypoint_root}/train', detection_dir=None),
    val=dict(keypoint_dir=f'{keypoint_root}/train', detection_dir=None),
    test=dict(keypoint_dir=f'{keypoint_root}/eval', detection_dir=None,
              split='all'))
