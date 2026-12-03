# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import mmcv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.image import imwrite
from mmcv.utils.misc import deprecated_api_warning
from mmcv.visualization.image import imshow

from mmpose.core import imshow_bboxes, imshow_keypoints
from .. import builder
from ..builder import POSENETS
from .base import BasePose

try:
    from mmcv.runner import auto_fp16
except ImportError:
    warnings.warn('auto_fp16 from mmpose will be deprecated from v0.15.0'
                  'Please install mmcv>=1.1.4')
    from mmpose.core import auto_fp16


@POSENETS.register_module()
class TopDown(BasePose):
    """Top-down pose detectors.

    Args:
        backbone (dict): Backbone modules to extract feature.
        keypoint_head (dict): Keypoint head to process feature.
        train_cfg (dict): Config for training. Default: None.
        test_cfg (dict): Config for testing. Default: None.
        pretrained (str): Path to the pretrained models.
        loss_pose (None): Deprecated arguments. Please use
            `loss_keypoint` for heads instead.
        truncation_head (dict | None): Optional per-joint truncation classifier.
        backbone_trainable_blocks (int | None): Train only this many trailing
            ViT blocks and the final norm. Zero freezes the entire backbone;
            None preserves the backbone's default training behavior.
        hand_detection_head (dict | None): Optional left/right hand box head
            sharing backbone features with the body keypoint head.
        train_hand_only (bool): Freeze body keypoint and joint truncation heads
            and train the box heads without keypoint losses.
        body_box_head (dict | None): Optional regression head for one egobody
            box per person crop.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 keypoint_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 loss_pose=None,
                 truncation_head=None,
                 backbone_trainable_blocks=None,
                 hand_detection_head=None,
                 train_hand_only=False,
                 body_box_head=None):
        super().__init__()
        self.fp16_enabled = False

        self.backbone = builder.build_backbone(backbone)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        if neck is not None:
            self.neck = builder.build_neck(neck)

        if keypoint_head is not None:
            keypoint_head['train_cfg'] = train_cfg
            keypoint_head['test_cfg'] = test_cfg

            if 'loss_keypoint' not in keypoint_head and loss_pose is not None:
                warnings.warn(
                    '`loss_pose` for TopDown is deprecated, '
                    'use `loss_keypoint` for heads instead. See '
                    'https://github.com/open-mmlab/mmpose/pull/382'
                    ' for more information.', DeprecationWarning)
                keypoint_head['loss_keypoint'] = loss_pose

            self.keypoint_head = builder.build_head(keypoint_head)

        # Predict left/right hand presence and boxes from shared pose features.
        if hand_detection_head is not None:
            in_channels = hand_detection_head['in_channels']
            feat_channels = hand_detection_head.get('hidden_channels', 256)
            self.hand_lateral = nn.Conv2d(in_channels, feat_channels, 1)
            self.hand_p3_smooth = nn.Conv2d(
                feat_channels, feat_channels, 3, padding=1)
            self.hand_p2_smooth = nn.Conv2d(
                feat_channels, feat_channels, 3, padding=1)
            self.hand_p5_downsample = nn.Conv2d(
                feat_channels, feat_channels, 3, stride=2, padding=1)
            self.hand_coord_embed = nn.Sequential(
                nn.Linear(2, feat_channels), nn.ReLU(inplace=True),
                nn.Linear(feat_channels, feat_channels))
            self.hand_scale_embed = nn.Parameter(torch.zeros(4, feat_channels))
            self.hand_queries = nn.Parameter(torch.randn(2, feat_channels) * 0.02)
            self.hand_key_proj = nn.Linear(feat_channels, feat_channels)
            self.hand_value_proj = nn.Linear(feat_channels, feat_channels)
            self.hand_query_proj = nn.Linear(feat_channels, feat_channels)
            self.hand_box_mlp = nn.Sequential(
                nn.LayerNorm(feat_channels), nn.Linear(feat_channels, feat_channels),
                nn.ReLU(inplace=True), nn.Linear(feat_channels, 5))
            self.hand_truncation_head = nn.Sequential(
                nn.LayerNorm(feat_channels), nn.Linear(feat_channels, 1))
            self.hand_detection_loss_weight = hand_detection_head.get(
                'loss_weight', 1.0)
            self.hand_detection_class_weight = hand_detection_head.get(
                'class_loss_weight', 1.0)
            self.hand_detection_box_weight = hand_detection_head.get(
                'box_loss_weight', 1.0)
            self.hand_detection_truncation_weight = hand_detection_head.get(
                'truncation_loss_weight', 1.0)
        if body_box_head is not None:
            hidden = body_box_head.get('hidden_channels', 128)
            self.body_box_head = nn.Sequential(
                nn.Conv2d(body_box_head['in_channels'], hidden, 1), nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten(),
                nn.Linear(hidden * 12, hidden), nn.GELU(), nn.Linear(hidden, 4))
            nn.init.zeros_(self.body_box_head[-1].weight)
            nn.init.zeros_(self.body_box_head[-1].bias)
            self.body_box_loss_weight = body_box_head.get('loss_weight', 1.)

        self.init_weights(pretrained=pretrained)
        self.backbone_trainable_blocks = backbone_trainable_blocks
        if backbone_trainable_blocks is not None:
            blocks = getattr(self.backbone, 'blocks', None)
            if blocks is None or not 0 <= backbone_trainable_blocks <= len(blocks):
                raise ValueError('backbone_trainable_blocks requires a valid ViT block count')
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            if backbone_trainable_blocks:
                for block in blocks[-backbone_trainable_blocks:]:
                    for parameter in block.parameters():
                        parameter.requires_grad = True
                for parameter in self.backbone.last_norm.parameters():
                    parameter.requires_grad = True
        if truncation_head is not None:
            self.truncation_head = nn.Linear(
                truncation_head['in_channels'],
                truncation_head.get('num_joints', 17))
            self.truncation_loss_weight = truncation_head.get('loss_weight', 1.)
            self.truncation_joints = truncation_head.get(
                'joint_indices', list(range(truncation_head.get('num_joints', 17))))
        self.train_hand_only = train_hand_only
        if train_hand_only:
            if hand_detection_head is None:
                raise ValueError('train_hand_only requires a hand detection head')
            for name in ('keypoint_head', 'truncation_head'):
                head = getattr(self, name, None)
                if head is not None:
                    head.requires_grad_(False)
                    head.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.train_hand_only:
            for name in ('keypoint_head', 'truncation_head'):
                head = getattr(self, name, None)
                if head is not None:
                    head.eval()
        if self.backbone_trainable_blocks is not None:
            self.backbone.eval()
            if mode and self.backbone_trainable_blocks:
                for block in self.backbone.blocks[-self.backbone_trainable_blocks:]:
                    block.train()
                self.backbone.last_norm.train()
        return self

    def _truncation_logits(self, features):
        """Classify truncation independently of heatmap confidence."""
        if isinstance(features, (list, tuple)):
            features = features[-1]
        return self.truncation_head(features.mean(dim=(-2, -1)))

    def _hand_predictions(self, features):
        if isinstance(features, (list, tuple)):
            features = features[-1]
        p4 = self.hand_lateral(features)
        p3 = self.hand_p3_smooth(F.interpolate(
            p4, scale_factor=2, mode='bilinear', align_corners=False))
        p2 = self.hand_p2_smooth(F.interpolate(
            p3, scale_factor=2, mode='bilinear', align_corners=False))
        p5 = self.hand_p5_downsample(p4)
        pyramid = [p2, p3, p4, p5]

        memories = []
        for level, feature in enumerate(pyramid):
            batch, _, height, width = feature.shape
            y = torch.linspace(-1, 1, height, device=feature.device,
                              dtype=feature.dtype)
            x = torch.linspace(-1, 1, width, device=feature.device,
                              dtype=feature.dtype)
            yy = y.view(height, 1).expand(height, width)
            xx = x.view(1, width).expand(height, width)
            coordinates = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
            position = self.hand_coord_embed(coordinates)
            tokens = feature.flatten(2).transpose(1, 2)
            memories.append(tokens + position +
                            self.hand_scale_embed[level].view(1, 1, -1))

        memory = torch.cat(memories, dim=1)
        keys = self.hand_key_proj(memory)
        values = self.hand_value_proj(memory)
        queries = self.hand_queries.unsqueeze(0).expand(features.shape[0], -1, -1)
        queries = self.hand_query_proj(queries)
        attention = (torch.matmul(queries, keys.transpose(1, 2)) /
                     (keys.shape[-1] ** 0.5))
        attended = torch.matmul(attention.softmax(dim=-1), values) + queries
        prediction = self.hand_box_mlp(attended)
        truncation_logits = self.hand_truncation_head(attended).squeeze(-1)
        return (prediction[..., 0], prediction[..., 1:].sigmoid(),
                truncation_logits)

    @staticmethod
    def _cxcywh_to_xyxy(boxes):
        half_size = boxes[..., 2:] * 0.5
        return torch.cat((boxes[..., :2] - half_size,
                          boxes[..., :2] + half_size), dim=-1)

    def _body_box_prediction(self, features):
        if isinstance(features, (list, tuple)):
            features = features[-1]
        raw = self.body_box_head(features).float()
        return torch.cat((raw[:, :2] + 0.5, F.softplus(raw[:, 2:])), dim=1)

    @staticmethod
    def _decode_crop_boxes(boxes, img_metas, image_size, use_udp=True):
        """Map normalized crop CXCYWH boxes back to image-space XYXY."""
        centers = np.asarray([meta['center'] for meta in img_metas],
                             dtype=np.float32)[:, None, :]
        crop_sizes = np.asarray([meta['scale'] for meta in img_metas],
                                dtype=np.float32)[:, None, :] * 200.0
        size = np.asarray(image_size, dtype=np.float32)
        # UDP maps the crop to [0, size - 1], while targets divide by size.
        pixel_scale = crop_sizes / (size - int(use_udp)) * size
        origin = centers - crop_sizes * 0.5
        half = boxes[..., 2:] * 0.5
        return np.concatenate(((boxes[..., :2] - half) * pixel_scale + origin,
                               (boxes[..., :2] + half) * pixel_scale + origin),
                              axis=-1)

    def _hand_detection_loss(self, logits, boxes, box_target, labels,
                             box_valid=None, truncation_logits=None,
                             truncation_target=None):
        labels = labels.to(device=logits.device, dtype=logits.dtype)
        box_target = box_target.to(device=boxes.device, dtype=boxes.dtype)
        known = labels >= 0
        positive_labels = labels == 1
        positive = positive_labels
        if box_valid is not None:
            box_valid = box_valid.to(device=boxes.device, dtype=torch.bool)
            positive = positive & box_valid
        class_loss = (F.binary_cross_entropy_with_logits(
            logits[known], labels[known]) if known.any() else logits.sum() * 0)

        truncation_loss = boxes.sum() * 0
        if truncation_logits is not None:
            # Ranks without supervised hands still reduce this head's gradients.
            truncation_loss = truncation_logits.sum() * 0
            if truncation_target is None:
                truncation_target = torch.zeros_like(labels)
            truncation_target = truncation_target.to(
                device=truncation_logits.device,
                dtype=truncation_logits.dtype)
            truncation_known = positive_labels
            if box_valid is not None:
                truncation_known = truncation_known & box_valid
            if truncation_known.any():
                truncation_loss = F.binary_cross_entropy_with_logits(
                    truncation_logits[truncation_known],
                    truncation_target[truncation_known])

        if positive.any():
            pred = self._cxcywh_to_xyxy(boxes[positive])
            target = self._cxcywh_to_xyxy(box_target[positive])
            l1_loss = F.l1_loss(boxes[positive], box_target[positive])
            tl = torch.maximum(pred[:, :2], target[:, :2])
            br = torch.minimum(pred[:, 2:], target[:, 2:])
            intersection = (br - tl).clamp(min=0).prod(dim=-1)
            pred_area = (pred[:, 2:] - pred[:, :2]).clamp(min=0).prod(dim=-1)
            target_area = (target[:, 2:] - target[:, :2]).clamp(min=0).prod(dim=-1)
            union = pred_area + target_area - intersection
            iou = intersection / union.clamp(min=1e-6)
            enc_tl = torch.minimum(pred[:, :2], target[:, :2])
            enc_br = torch.maximum(pred[:, 2:], target[:, 2:])
            enclosing = (enc_br - enc_tl).clamp(min=0).prod(dim=-1)
            giou_loss = (1 - iou + (enclosing - union) /
                         enclosing.clamp(min=1e-6)).mean()
        else:
            l1_loss = boxes.sum() * 0
            giou_loss = boxes.sum() * 0

        weight = self.hand_detection_loss_weight
        box_supervised_ratio = positive.to(boxes.dtype).mean()
        return {
            'hand_class_loss': weight * self.hand_detection_class_weight * class_loss,
            'hand_box_l1_loss': weight * self.hand_detection_box_weight * l1_loss,
            'hand_box_giou_loss': weight * self.hand_detection_box_weight * giou_loss,
            'hand_truncation_loss': (weight *
                                     self.hand_detection_truncation_weight *
                                     truncation_loss),
            'hand_box_supervised_ratio': box_supervised_ratio,
        }

    @staticmethod
    def _truncation_loss(logits, img_metas):
        labels = logits.new_tensor(np.asarray([
            meta.get('truncation', [-1] * logits.shape[1])
            for meta in img_metas]))
        known = labels >= 0
        loss = F.binary_cross_entropy_with_logits(
            logits, labels.clamp(min=0), reduction='none')
        return (loss * known).sum() / known.sum().clamp(min=1)

    @property
    def with_neck(self):
        """Check if has neck."""
        return hasattr(self, 'neck')

    @property
    def with_keypoint(self):
        """Check if has keypoint_head."""
        return hasattr(self, 'keypoint_head')

    def init_weights(self, pretrained=None):
        """Weight initialization for model."""
        self.backbone.init_weights(pretrained)
        if self.with_neck:
            self.neck.init_weights()
        if self.with_keypoint:
            self.keypoint_head.init_weights()
        if hasattr(self, 'hand_lateral'):
            hand_modules = [self.hand_lateral, self.hand_p3_smooth,
                            self.hand_p2_smooth, self.hand_p5_downsample,
                            self.hand_coord_embed, self.hand_key_proj,
                            self.hand_value_proj, self.hand_query_proj,
                            self.hand_box_mlp]
            for module in hand_modules:
                for layer in module.modules():
                    if isinstance(layer, nn.Linear):
                        nn.init.normal_(layer.weight, std=0.01)
                        nn.init.constant_(layer.bias, 0)
                    elif isinstance(layer, nn.Conv2d):
                        nn.init.kaiming_normal_(layer.weight, mode='fan_out')
                        if layer.bias is not None:
                            nn.init.constant_(layer.bias, 0)

    @auto_fp16(apply_to=('img', ))
    def forward(self,
                img,
                target=None,
                target_weight=None,
                img_metas=None,
                return_loss=True,
                return_heatmap=False,
                **kwargs):
        """Calls either forward_train or forward_test depending on whether
        return_loss=True. Note this setting will change the expected inputs.
        When `return_loss=True`, img and img_meta are single-nested (i.e.
        Tensor and List[dict]), and when `resturn_loss=False`, img and img_meta
        should be double nested (i.e.  List[Tensor], List[List[dict]]), with
        the outer list indicating test time augmentations.

        Note:
            - batch_size: N
            - num_keypoints: K
            - num_img_channel: C (Default: 3)
            - img height: imgH
            - img width: imgW
            - heatmaps height: H
            - heatmaps weight: W

        Args:
            img (torch.Tensor[NxCximgHximgW]): Input images.
            target (torch.Tensor[NxKxHxW]): Target heatmaps.
            target_weight (torch.Tensor[NxKx1]): Weights across
                different joint types.
            img_metas (list(dict)): Information about data augmentation
                By default this includes:

                - "image_file: path to the image file
                - "center": center of the bbox
                - "scale": scale of the bbox
                - "rotation": rotation of the bbox
                - "bbox_score": score of bbox
            return_loss (bool): Option to `return loss`. `return loss=True`
                for training, `return loss=False` for validation & test.
            return_heatmap (bool) : Option to return heatmap.

        Returns:
            dict|tuple: if `return loss` is true, then return losses. \
                Otherwise, return predicted poses, boxes, image paths \
                and heatmaps.
        """
        if return_loss:
            return self.forward_train(img, target, target_weight, img_metas,
                                      **kwargs)
        return self.forward_test(
            img, img_metas, return_heatmap=return_heatmap, **kwargs)

    def forward_train(self, img, target, target_weight, img_metas, **kwargs):
        """Defines the computation performed at every call when training."""
        features = self.backbone(img)
        if self.with_neck:
            features = self.neck(features)

        losses = dict()
        if not self.train_hand_only:
            if hasattr(self, 'truncation_head'):
                logits = self._truncation_logits(features)
                losses['truncation_loss'] = self.truncation_loss_weight * (
                    self._truncation_loss(logits, img_metas))
            if self.with_keypoint:
                output = self.keypoint_head(features)
                losses.update(self.keypoint_head.get_loss(
                    output, target, target_weight))
                losses.update(self.keypoint_head.get_accuracy(
                    output, target, target_weight))

        hand_box_target = kwargs.get('hand_box_target')
        hand_label = kwargs.get('hand_label')
        hand_box_valid = kwargs.get('hand_box_valid')
        hand_truncation_target = kwargs.get('hand_truncation_target')
        if (hand_box_target is None) != (hand_label is None):
            raise ValueError('hand_box_target and hand_label must be '
                             'provided together')
        if self.train_hand_only and hand_box_target is None:
            raise ValueError('train_hand_only requires hand box targets and labels')
        if hand_box_valid is not None and hand_box_target is None:
            raise ValueError('hand_box_valid requires hand_box_target and '
                             'hand_label')
        if hasattr(self, 'hand_lateral'):
            hand_logits, hand_boxes, hand_truncation_logits = (
                self._hand_predictions(features))
            if hand_box_target is not None:
                losses.update(self._hand_detection_loss(
                    hand_logits, hand_boxes, hand_box_target, hand_label,
                    hand_box_valid, hand_truncation_logits,
                    hand_truncation_target))
        if hasattr(self, 'body_box_head'):
            body_box = self._body_box_prediction(features)
            target = kwargs['body_box_target'].to(body_box)
            valid = kwargs['body_box_valid'].to(body_box)
            error = F.l1_loss(body_box, target, reduction='none').mean(dim=1)
            mean_error = (error * valid).sum() / valid.sum().clamp(min=1)
            losses['body_box_l1_loss'] = self.body_box_loss_weight * mean_error

        return losses

    def forward_test(self, img, img_metas, return_heatmap=False, **kwargs):
        """Defines the computation performed at every call when testing."""
        assert img.size(0) == len(img_metas)
        batch_size, _, img_height, img_width = img.shape
        if batch_size > 1:
            assert 'bbox_id' in img_metas[0]

        result = {}

        features = self.backbone(img)
        if self.with_neck:
            features = self.neck(features)
        truncation_prob = (self._truncation_logits(features).sigmoid()
                           if hasattr(self, 'truncation_head') else None)
        if self.with_keypoint:
            output_heatmap = self.keypoint_head.inference_model(
                features, flip_pairs=None)
        hand_predictions = (self._hand_predictions(features)
                            if hasattr(self, 'hand_lateral') else None)
        body_box = (self._body_box_prediction(features)
                    if hasattr(self, 'body_box_head') else None)

        if self.test_cfg.get('flip_test', True):
            img_flipped = img.flip(3)
            features_flipped = self.backbone(img_flipped)
            if self.with_neck:
                features_flipped = self.neck(features_flipped)
            if truncation_prob is not None:
                flipped_prob = self._truncation_logits(
                    features_flipped).sigmoid()
                order = list(range(flipped_prob.shape[1]))
                for left, right in img_metas[0]['flip_pairs']:
                    order[left], order[right] = order[right], order[left]
                truncation_prob = (truncation_prob + flipped_prob[:, order]) / 2
            if self.with_keypoint:
                output_flipped_heatmap = self.keypoint_head.inference_model(
                    features_flipped, img_metas[0]['flip_pairs'])
                output_heatmap = (output_heatmap +
                                  output_flipped_heatmap) * 0.5
            if hand_predictions is not None:
                flipped_logits, flipped_boxes, flipped_truncation_logits = (
                    self._hand_predictions(features_flipped))
                flipped_boxes = flipped_boxes[:, [1, 0]].clone()
                flipped_boxes[..., 0] = 1 - flipped_boxes[..., 0]
                hand_predictions = (
                    (hand_predictions[0] + flipped_logits[:, [1, 0]]) * 0.5,
                    (hand_predictions[1] + flipped_boxes) * 0.5,
                    (hand_predictions[2] +
                     flipped_truncation_logits[:, [1, 0]]) * 0.5)
            if body_box is not None:
                flipped_body = self._body_box_prediction(features_flipped)
                flipped_body[:, 0] = (img_width - 1) / img_width - flipped_body[:, 0]
                body_box = (body_box + flipped_body) * 0.5

        if self.with_keypoint:
            # The UDP decoder uses OpenCV, which requires float32 or float64 heatmaps.
            if output_heatmap.dtype == np.float16:
                output_heatmap = output_heatmap.astype(np.float32)
            keypoint_result = self.keypoint_head.decode(
                img_metas, output_heatmap, img_size=[img_width, img_height])
            result.update(keypoint_result)

            if not return_heatmap:
                output_heatmap = None

            result['output_heatmap'] = output_heatmap

        if truncation_prob is not None:
            result['truncation_prob'] = truncation_prob.detach().cpu().numpy()
            unknown = [i for i in range(truncation_prob.shape[1])
                       if i not in self.truncation_joints]
            result['truncation_prob'][:, unknown] = -1
            result['truncated'] = np.where(
                result['truncation_prob'] < 0, -1,
                (result['truncation_prob'] >= 0.5).astype(np.int64))

        if hand_predictions is not None:
            hand_logits, hand_boxes, hand_truncation_logits = hand_predictions
            hand_boxes = hand_boxes.detach().cpu().numpy()
            hand_scores = hand_logits.sigmoid().detach().cpu().numpy()
            hand_truncation_scores = (
                hand_truncation_logits.sigmoid().detach().cpu().numpy())
            result['hand_detections'] = {
                'boxes': self._decode_crop_boxes(
                    hand_boxes, img_metas, (img_width, img_height)),
                'scores': hand_scores,
                'truncation_scores': hand_truncation_scores,
                'truncated': (hand_truncation_scores >= 0.5).astype(np.int64),
                'labels': np.tile(np.array([0, 1]), (len(img_metas), 1))}
        if body_box is not None:
            result['body_boxes'] = self._decode_crop_boxes(
                body_box.detach().cpu().numpy()[:, None, :], img_metas,
                (img_width, img_height), self.test_cfg.get('use_udp', False))[:, 0]

        return result

    def forward_dummy(self, img):
        """Used for computing network FLOPs.

        See ``tools/get_flops.py``.

        Args:
            img (torch.Tensor): Input image.

        Returns:
            Tensor: Output heatmaps.
        """
        output = self.backbone(img)
        if self.with_neck:
            output = self.neck(output)
        features = output
        if self.with_keypoint:
            output = self.keypoint_head(output)
        if hasattr(self, 'hand_lateral'):
            return output, self._hand_predictions(features)
        return output

    @deprecated_api_warning({'pose_limb_color': 'pose_link_color'},
                            cls_name='TopDown')
    def show_result(self,
                    img,
                    result,
                    skeleton=None,
                    kpt_score_thr=0.3,
                    bbox_color='green',
                    pose_kpt_color=None,
                    pose_link_color=None,
                    text_color='white',
                    radius=4,
                    thickness=1,
                    font_scale=0.5,
                    bbox_thickness=1,
                    win_name='',
                    show=False,
                    show_keypoint_weight=False,
                    wait_time=0,
                    out_file=None):
        """Draw `result` over `img`.

        Args:
            img (str or Tensor): The image to be displayed.
            result (list[dict]): The results to draw over `img`
                (bbox_result, pose_result).
            skeleton (list[list]): The connection of keypoints.
                skeleton is 0-based indexing.
            kpt_score_thr (float, optional): Minimum score of keypoints
                to be shown. Default: 0.3.
            bbox_color (str or tuple or :obj:`Color`): Color of bbox lines.
            pose_kpt_color (np.array[Nx3]`): Color of N keypoints.
                If None, do not draw keypoints.
            pose_link_color (np.array[Mx3]): Color of M links.
                If None, do not draw links.
            text_color (str or tuple or :obj:`Color`): Color of texts.
            radius (int): Radius of circles.
            thickness (int): Thickness of lines.
            font_scale (float): Font scales of texts.
            win_name (str): The window name.
            show (bool): Whether to show the image. Default: False.
            show_keypoint_weight (bool): Whether to change the transparency
                using the predicted confidence scores of keypoints.
            wait_time (int): Value of waitKey param.
                Default: 0.
            out_file (str or None): The filename to write the image.
                Default: None.

        Returns:
            Tensor: Visualized img, only if not `show` or `out_file`.
        """
        img = mmcv.imread(img)
        img = img.copy()

        bbox_result = []
        bbox_labels = []
        pose_result = []
        for res in result:
            if 'bbox' in res:
                bbox_result.append(res['bbox'])
                bbox_labels.append(res.get('label', None))
            pose_result.append(res['keypoints'])

        if bbox_result:
            bboxes = np.vstack(bbox_result)
            # draw bounding boxes
            imshow_bboxes(
                img,
                bboxes,
                labels=bbox_labels,
                colors=bbox_color,
                text_color=text_color,
                thickness=bbox_thickness,
                font_scale=font_scale,
                show=False)

        if pose_result:
            imshow_keypoints(img, pose_result, skeleton, kpt_score_thr,
                             pose_kpt_color, pose_link_color, radius,
                             thickness)

        if show:
            imshow(img, win_name, wait_time)

        if out_file is not None:
            imwrite(img, out_file)

        return img
