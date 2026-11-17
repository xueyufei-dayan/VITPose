"""Mini COCO-WholeBody train subset for visualizing hand predictions."""
_base_ = ['./ViTPose_base_coco_wholebody_hand_joint_256x192.py']

mini_ann = 'visualization/hand_minival.json'
mini_img_prefix = '/data_hdd/xueyufei/data/coco/train2017/'
mini_data_cfg = dict(use_gt_bbox=True, bbox_file=None)

data = dict(
    val=dict(
        type='TopDownCocoHandDetectionDataset',
        ann_file=mini_ann,
        img_prefix=mini_img_prefix,
        data_cfg=mini_data_cfg),
    test=dict(
        type='TopDownCocoHandDetectionDataset',
        ann_file=mini_ann,
        img_prefix=mini_img_prefix,
        data_cfg=mini_data_cfg))
