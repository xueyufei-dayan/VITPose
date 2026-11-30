"""Stage 2: unfreeze the last two ViT blocks for joint task fine-tuning."""
_base_ = ['./ViTPose_base_task_hand_joint_256x192.py']

# The two-stage launcher overrides this with stage 1's best EPE checkpoint.
load_from = 'work_dirs/ViTPose_task_hand_joint/stage1/latest.pth'
model = dict(backbone_trainable_blocks=2)
optimizer = dict(
    _delete_=True, type='AdamW', lr=5e-5, weight_decay=0.01,
    paramwise_cfg=dict(custom_keys={
        'backbone': dict(lr_mult=0.1),
        'truncation_head': dict(lr_mult=2.)}))
lr_config = dict(warmup_iters=20, step=[20, 25])
total_epochs = 30
