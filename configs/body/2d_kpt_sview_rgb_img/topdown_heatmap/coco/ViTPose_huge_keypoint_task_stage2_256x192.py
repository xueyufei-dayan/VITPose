"""Optionally adapt the last Huge block after fitting the prediction heads."""
_base_ = ['./ViTPose_huge_keypoint_task_256x192.py']

model = dict(backbone_trainable_blocks=1)
optimizer = dict(
    _delete_=True, type='AdamW', lr=5e-5, weight_decay=0.01,
    paramwise_cfg=dict(custom_keys={
        'backbone': dict(lr_mult=0.1),
        'truncation_head': dict(lr_mult=2.)}))
