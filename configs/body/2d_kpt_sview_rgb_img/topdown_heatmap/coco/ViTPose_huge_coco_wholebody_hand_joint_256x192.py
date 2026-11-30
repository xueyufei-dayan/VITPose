"""Evaluate ViTPose Huge with COCO body keypoints and WholeBody hand boxes."""
_base_ = ['./ViTPose_base_coco_wholebody_hand_joint_256x192.py']

model = dict(
    backbone=dict(embed_dim=1280, depth=32, num_heads=16),
    backbone_trainable_blocks=0,
    keypoint_head=dict(in_channels=1280),
    hand_detection_head=dict(in_channels=1280))
