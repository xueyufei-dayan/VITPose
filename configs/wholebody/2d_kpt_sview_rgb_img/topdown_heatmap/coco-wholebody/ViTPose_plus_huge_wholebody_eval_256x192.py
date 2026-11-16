"""Evaluate the exported, expert-fused ViTPose+ Huge wholebody checkpoint."""
_base_ = ['./ViTPose_huge_wholebody_256x192.py']
# The six-dataset ViTPose+ source configuration uses UDP targets/decoding.
model = dict(test_cfg=dict(flip_test=False, shift_heatmap=False,
                          use_udp=True, target_type='GaussianHeatmap'))
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownAffine', use_udp=True),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225]),
    dict(type='Collect', keys=['img'], meta_keys=[
        'image_file', 'center', 'scale', 'rotation', 'bbox_score', 'flip_pairs']),
]
test_pipeline = val_pipeline
data = dict(val=dict(pipeline=val_pipeline), test=dict(pipeline=test_pipeline))
