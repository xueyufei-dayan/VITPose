"""Inference config for the merged Huge body and COCO hand-box weights."""
_base_ = ['./ViTPose_huge_keypoint_task_stage2_256x192.py']

model = dict(
    hand_detection_head=dict(
        _delete_=True, in_channels=1280, hidden_channels=256))
