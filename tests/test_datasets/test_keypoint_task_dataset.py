import json
from copy import deepcopy

import numpy as np
from mmcv import Config

from mmpose.datasets import build_dataset


def test_native_task_reader(tmp_path):
    images = tmp_path / 'images'
    images.mkdir()
    frames = []
    for i in range(12):
        name = f'frame_{i:06d}.jpg'
        (images / f'{i:06d}_{name}').touch()
        frames.append(dict(
            frame_index=i, file_name=name, width=100, height=80,
            annotated=True, instances=[
                dict(category_id='16', category='left_shoulder_16',
                     x=100, y=80,
                     attrs=dict(level_2=dict(truncation=1, occlusion=0))),
                dict(category_id='17', category='right_shoulder_17',
                     x=40, y=30,
                     attrs=dict(level_2=dict(truncation=0, occlusion=1)))]))
    annotation = tmp_path / 'annotation.json'
    annotation.write_text(json.dumps(dict(task_type='keypoint_2d', frames=frames)))
    cfg = Config.fromfile(
        'configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
        'ViTPose_base_coco_keypoint_task_256x192.py')
    spec = deepcopy(cfg.task_train)
    spec.update(ann_file=str(annotation), img_prefix=str(images),
                pipeline=[], split_gap=1)
    train = build_dataset(spec)
    spec['split'] = 'val'
    val = build_dataset(spec)
    assert (len(train), len(val)) == (8, 3)
    assert not {r['bbox_id'] for r in train.db} & {r['bbox_id'] for r in val.db}
    assert train.db[0]['joints_3d'][5, :2].tolist() == [99, 79]
    assert train.db[0]['joints_3d_visible'][5:7, 0].tolist() == [1, 1]
    assert train.db[0]['truncation'][5:7].tolist() == [1, 0]
    assert (train.db[0]['truncation'][:5] == -1).all()
    result = dict(
        bbox_ids=[r['bbox_id'] for r in val.db],
        preds=np.array([np.column_stack((r['joints_3d'][:, :2], np.ones(17)))
                        for r in val.db]),
        truncation_prob=np.array([r['truncation'] for r in val.db]))
    metrics = ['EPE', 'PCK', 'TruncationAccuracy']
    assert val.evaluate([result, result], metric=metrics) == dict(
        EPE=0, PCK=1, TruncationAccuracy=1)
    spec['keep_truncated'] = False
    dropped = build_dataset(spec)
    assert dropped.db[0]['joints_3d_visible'][5, 0] == 0
    assert dropped.db[0]['truncation'][5] == -1
    frames[0]['instances'].append(frames[0]['instances'][0])
    annotation.write_text(json.dumps(dict(task_type='keypoint_2d', frames=frames)))
    try:
        build_dataset(spec)
    except ValueError as error:
        assert 'Duplicate joint' in str(error)
    else:
        raise AssertionError('Duplicate joint should fail')
