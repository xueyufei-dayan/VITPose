import numpy as np
import torch

from mmpose.datasets.pipelines.top_down_transform import TopDownRandomFlip
from mmpose.models.detectors.top_down import TopDown


def test_two_stage_backbone_freezing():
    from mmcv import Config
    from mmcv.runner import build_optimizer
    from mmpose.models import build_posenet

    root = 'configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
    stages = [('ViTPose_base_coco_keypoint_task_256x192.py', 0),
              ('ViTPose_base_keypoint_task_stage2_256x192.py', 2)]
    for filename, count in stages:
        cfg = Config.fromfile(root + filename)
        cfg.model.backbone.update(embed_dim=16, depth=3, num_heads=2)
        cfg.model.keypoint_head.update(in_channels=16, num_deconv_layers=0)
        cfg.model.truncation_head.in_channels = 16
        model = build_posenet(cfg.model)
        optimizer = build_optimizer(model, cfg.optimizer)
        included = {id(p) for group in optimizer.param_groups
                    for p in group['params']}
        assert {id(p) for p in model.parameters() if p.requires_grad} <= included
        for mode in (True, False, True):
            model.train(mode)
            assert not model.backbone.patch_embed.training
            assert not model.backbone.pos_embed.requires_grad
            for index, block in enumerate(model.backbone.blocks):
                trainable = count > 0 and index >= 3 - count
                assert block.training == (mode and trainable)
                assert all(p.requires_grad == trainable for p in block.parameters())


def test_truncation_loss_masks_unknown_and_learns_both_classes():
    logits = torch.zeros(2, 17, requires_grad=True)
    labels = [-1] * 17
    labels[5:7] = [1, 0]
    loss = TopDown._truncation_loss(logits, [dict(truncation=labels), {}])
    loss.backward()
    assert logits.grad[0, 5] < 0
    assert logits.grad[0, 6] > 0
    assert logits.grad[0, :5].abs().sum() == 0
    assert logits.grad[1].abs().sum() == 0
    unknown = TopDown._truncation_loss(logits, [{}, {}])
    assert unknown.item() == 0
    assert torch.isfinite(unknown)


def test_flip_swaps_truncation_with_joint_identity():
    labels = np.full(17, -1)
    labels[5:7] = [1, 0]
    sample = dict(
        img=np.zeros((10, 10, 3)), joints_3d=np.zeros((17, 3)),
        joints_3d_visible=np.ones((17, 3)), center=np.array([5., 5.]),
        ann_info=dict(flip_pairs=[[5, 6]]), truncation=labels)
    result = TopDownRandomFlip(flip_prob=1)(sample)
    assert result['truncation'][5:7].tolist() == [0, 1]
    assert (result['truncation'][:5] == -1).all()
