# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from numpy.testing import assert_array_almost_equal

from mmpose.core import (affine_transform, flip_back, fliplr_joints,
                         fliplr_regression, get_affine_transform, rotate_point,
                         transform_preds)
from mmpose.core.post_processing.post_transforms import (clip_near_boundary,
                                                         filter_truncated_shoulders,
                                                         keypoints_in_frame)


def test_affine_transform():
    pt = np.array([0, 1])
    trans = np.array([[1, 0, 1], [0, 1, 0]])
    result = affine_transform(pt, trans)
    assert_array_almost_equal(result, np.array([1, 1]), decimal=4)
    assert isinstance(result, np.ndarray)


def test_clip_near_boundary_requires_each_overflow_to_be_within_tolerance():
    points = np.array([
        [19.75, -10.0, .6],
        [30.0, 40.0, .9],
        [20.0, 29.8, .3],
        [-10.1, 32.0, .8],
        [5.0, 29.9, .7],
        [20.5, np.nan, .5],
    ])
    clipped_points, clipped = clip_near_boundary(points, 20, 30, 10)

    np.testing.assert_array_equal(clipped, [True, True, True, False, False, False])
    np.testing.assert_allclose(clipped_points[:3, :2], [[19.75, 0], [19, 29], [19, 29.8]])
    np.testing.assert_array_equal(clipped_points[:, 2], points[:, 2])
    np.testing.assert_array_equal(clipped_points[3:], points[3:])
    assert points[0, 1] == -10


def test_truncated_shoulders_require_same_side_elbow_or_higher_score():
    points = np.zeros((17, 3))
    points[5:9] = [[803, 1298, .617], [1400, 1290, .60],
                   [461, 1333, .503], [1008, 803, .50]]
    truncated = np.zeros(17, dtype=bool)
    truncated[5:7] = True
    eligible = keypoints_in_frame(points, 1600, 1300)

    allowed = filter_truncated_shoulders(points, truncated, eligible, .50, .70)
    np.testing.assert_array_equal(allowed[5:9], [False, True, False, True])
    np.testing.assert_array_equal(allowed[7:], eligible[7:])

    points[5, 2] = .70
    points[8, 2] = .49
    allowed = filter_truncated_shoulders(points, truncated, eligible, .50, .70)
    np.testing.assert_array_equal(allowed[5:7], [True, False])

    truncated[6] = False
    allowed = filter_truncated_shoulders(points, truncated, eligible, .50, .70)
    np.testing.assert_array_equal(allowed[5:7], [True, True])


def test_rotate_point():
    src_point = np.array([0, 1])
    rot_rad = np.pi / 2.
    result = rotate_point(src_point, rot_rad)
    assert_array_almost_equal(result, np.array([-1, 0]), decimal=4)
    assert isinstance(result, list)


def test_fliplr_joints():
    joints = np.array([[0, 0, 0], [1, 1, 0]])
    joints_vis = np.array([[1], [1]])
    joints_flip, _ = fliplr_joints(joints, joints_vis, 5, [[0, 1]])
    res = np.array([[3, 1, 0], [4, 0, 0]])
    assert_array_almost_equal(joints_flip, res)


def test_flip_back():
    heatmaps = np.random.random([1, 2, 32, 32])
    flipped_heatmaps = flip_back(heatmaps, [[0, 1]])
    heatmaps_new = flip_back(flipped_heatmaps, [[0, 1]])
    assert_array_almost_equal(heatmaps, heatmaps_new)

    heatmaps = np.random.random([1, 2, 32, 32])
    flipped_heatmaps = flip_back(heatmaps, [[0, 1]])
    heatmaps_new = flipped_heatmaps[..., ::-1]
    assert_array_almost_equal(heatmaps[:, 0], heatmaps_new[:, 1])
    assert_array_almost_equal(heatmaps[:, 1], heatmaps_new[:, 0])

    ori_heatmaps = heatmaps.copy()
    # test in-place flip
    heatmaps = heatmaps[:, :, :, ::-1]
    assert_array_almost_equal(ori_heatmaps[:, :, :, ::-1], heatmaps)


def test_transform_preds():
    coords = np.random.random([2, 2])
    center = np.array([50, 50])
    scale = np.array([100 / 200.0, 100 / 200.0])
    size = np.array([100, 100])
    result = transform_preds(coords, center, scale, size)
    assert_array_almost_equal(coords, result)

    coords = np.random.random([2, 2])
    center = np.array([50, 50])
    scale = np.array([100 / 200.0, 100 / 200.0])
    size = np.array([101, 101])
    result = transform_preds(coords, center, scale, size, use_udp=True)
    assert_array_almost_equal(coords, result)


def test_get_affine_transform():
    center = np.array([50, 50])
    scale = np.array([100 / 200.0, 100 / 200.0])
    size = np.array([100, 100])
    result = get_affine_transform(center, scale, 0, size)
    trans = np.array([[1, 0, 0], [0, 1, 0]])
    assert_array_almost_equal(trans, result)


def test_flip_regression():
    coords = np.random.rand(3, 3)
    flip_pairs = [[1, 2]]
    root = coords[:1]
    coords_flipped = coords.copy()
    coords_flipped[1] = coords[2]
    coords_flipped[2] = coords[1]
    coords_flipped[..., 0] = 2 * root[..., 0] - coords_flipped[..., 0]

    # static mode
    res_static = fliplr_regression(
        coords, flip_pairs, center_mode='static', center_x=root[0, 0])
    assert_array_almost_equal(res_static, coords_flipped)

    # root mode
    res_root = fliplr_regression(
        coords, flip_pairs, center_mode='root', center_index=0)
    assert_array_almost_equal(res_root, coords_flipped)
