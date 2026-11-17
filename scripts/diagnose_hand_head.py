#!/usr/bin/env python3
"""Diagnose why the hand detection head does not learn.

1. Statistics of hand labels / box targets in the training data.
2. Gradient-flow check: do hand-head parameters receive gradients?
3. Compare predicted vs target boxes on a few training samples.
"""

import numpy as np
import torch

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmpose.datasets import build_dataset
from mmpose.models import build_posenet

CFG = ('configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
       'ViTPose_base_coco_wholebody_hand_joint_256x192.py')
CKPT = 'work_dirs/ViTPose_base_coco_wholebody_hand_joint_256x192/latest.pth'


def data_stats(cfg):
    ds = build_dataset(cfg.data.train)
    print(f'dataset size: {len(ds)}')
    labels, targets = [], []
    for i in range(0, 4000, 40):
        item = ds[i]
        labels.append(np.asarray(item['hand_label']))
        targets.append(np.asarray(item['hand_box_target']))
    lab = np.stack(labels)
    tgt = np.stack(targets)
    print('label counts: -1=%d  0=%d  1=%d'
          % ((lab == -1).sum(), (lab == 0).sum(), (lab == 1).sum()))
    pos = lab == 1
    print('positive target stats per dim (cx, cy, w, h):')
    for j, name in enumerate(('cx', 'cy', 'w', 'h')):
        v = tgt[..., j][pos]
        print('  %s mean %.3f  std %.3f  min %.3f  max %.3f'
              % (name, v.mean(), v.std(), v.min(), v.max()))
    # boxes are predicted via sigmoid -> constrained to [0, 1];
    # count GT boxes that fall outside that range
    xyxy_c = tgt[..., 0][pos] - tgt[..., 2][pos] / 2
    xyxy_x2 = tgt[..., 0][pos] + tgt[..., 2][pos] / 2
    xyxy_y1 = tgt[..., 1][pos] - tgt[..., 3][pos] / 2
    xyxy_y2 = tgt[..., 1][pos] + tgt[..., 3][pos] / 2
    inside = ((xyxy_c >= 0) & (xyxy_y1 >= 0) & (xyxy_x2 <= 1)
              & (xyxy_y2 <= 1))
    print('positive boxes fully inside crop [0,1]^2: %d/%d (%.1f%%)'
          % (inside.sum(), inside.size, 100.0 * inside.mean()))
    center_inside = ((tgt[..., 0][pos] >= 0) & (tgt[..., 0][pos] <= 1)
                     & (tgt[..., 1][pos] >= 0) & (tgt[..., 1][pos] <= 1))
    print('positive box centers inside crop: %d/%d (%.1f%%)'
          % (center_inside.sum(), center_inside.size,
             100.0 * center_inside.mean()))
    return ds


def grad_flow(cfg, ds):
    model = build_posenet(cfg.model)
    load_checkpoint(model, CKPT, map_location='cpu')
    model.train()

    # ensure the batch contains positive hand labels, otherwise all hand
    # losses are `x * 0` and every gradient is exactly zero
    items, picked = [], 0
    for i in range(0, 4000):
        it = ds[i]
        if (np.asarray(it['hand_label']) == 1).any():
            items.append(it)
            picked += 1
            if picked == 8:
                break
    print('picked %d items with positive hand labels' % picked)
    batch = {
        'img': torch.stack([torch.as_tensor(it['img']).float()
                            for it in items]),
        'target': torch.stack([torch.as_tensor(it['target']).float()
                               for it in items]),
        'target_weight': torch.stack([torch.as_tensor(it['target_weight'])
                                      .float() for it in items]),
        'hand_box_target': torch.stack([torch.as_tensor(it['hand_box_target'])
                                        .float() for it in items]),
        'hand_label': torch.stack([torch.as_tensor(it['hand_label'])
                                   for it in items]),
    }
    losses = model(return_loss=True, img_metas=[{} for _ in items], **batch)
    print('\nlosses:', {k: (float(v), 'grad_fn=%s' % (v.grad_fn is not None))
                        for k, v in losses.items()
                        if torch.is_tensor(v) and 'acc' not in k})
    total = sum(v for k, v in losses.items()
                if torch.is_tensor(v) and 'acc' not in k)
    total.backward()

    def param_list(obj):
        if isinstance(obj, torch.nn.Module):
            return list(obj.parameters())
        return [obj]

    groups = {
        'hand_lateral': model.hand_lateral,
        'hand_p3_smooth': model.hand_p3_smooth,
        'hand_p2_smooth': model.hand_p2_smooth,
        'hand_p5_downsample': model.hand_p5_downsample,
        'hand_coord_embed': model.hand_coord_embed,
        'hand_scale_embed': model.hand_scale_embed,
        'hand_queries': model.hand_queries,
        'hand_key/value/query_proj': torch.nn.ModuleList(
            [model.hand_key_proj, model.hand_value_proj,
             model.hand_query_proj]),
        'hand_box_mlp': model.hand_box_mlp,
    }
    print('\ngradient norms of hand-head parameters:')
    for name, mod in groups.items():
        params = param_list(mod)
        norms = ['%.2e' % p.grad.norm().item() for p in params
                 if p.grad is not None]
        n_none = sum(1 for p in params if p.grad is None)
        n_frozen = sum(1 for p in params if not p.requires_grad)
        print('  %-24s grad=%s  no_grad=%d frozen=%d'
              % (name, norms or 'NONE', n_none, n_frozen))

    hand_params = [p for mod in groups.values() for p in param_list(mod)]
    opt_params = sum(g['params'].__len__()
                     for g in torch.optim.AdamW(hand_params).param_groups)
    print('\nhand params accepted by a fresh default AdamW: ', opt_params)


def main():
    cfg = Config.fromfile(CFG)
    ds = data_stats(cfg)
    grad_flow(cfg, ds)


if __name__ == '__main__':
    main()
