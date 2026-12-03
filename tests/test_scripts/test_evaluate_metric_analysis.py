import json

from scripts.evaluate_keypoint_task import (REPORTED_JOINTS, breakdown,
                                            load_export_samples)


def test_annotated_empty_keypoint_frame_contributes_negative_slots(tmp_path):
    images = tmp_path / 'images'
    images.mkdir()
    frame = dict(file_name='frame.jpg', frame_index=0, width=20, height=20,
                 annotated=True, instances=[])
    (images / frame['file_name']).touch()
    (tmp_path / 'annotation.json').write_text(json.dumps(
        dict(task_type='keypoint_2d', frames=[frame])), encoding='utf-8')

    samples, counts, excluded = load_export_samples(tmp_path, ['keypoint_2d'])

    assert counts['keypoint_2d_evaluated'] == 1
    assert not excluded
    _, [person] = samples[0]
    assert person['num_keypoints'] == 0
    assert person['missing_joints_are_absent']


def test_joint_ap_counts_in_frame_predictions_on_absent_joints():
    samples = [
        (1.0, -1.0, False, False),  # Absent prediction outside the frame.
        (0.9, -1.0, False, True),   # High-scoring false positive.
        (0.8, 0.85, True, True),    # True positive at OKS 0.70.
        (0.7, 1.0, True, False),    # Present joint, no in-frame prediction.
        (0.4, -1.0, False, True),   # Enters AP, below the working threshold.
    ]
    joints = {name: [] for name in REPORTED_JOINTS.values()}
    joints['left_wrist'] = samples
    row = next(row for row in breakdown({}, joints, 0.5, joint_oks_thr=0.7)
               if row['type'] == 'left_wrist')

    assert row['ap_percent'] == round(100 * 0.5 * 51 / 101, 4)
    assert row['recall_percent'] == 50
    assert row['positives'] == 2
    assert row['absent_predictions_in_ap'] == 2
    assert row['absent_fp_at_score_threshold'] == 1
    assert row['tp_at_score_threshold'] == row['fn_at_score_threshold'] == 1
    assert row['accuracy_percent'] == 60

    stricter = next(row for row in breakdown({}, joints, 0.5, joint_oks_thr=0.9)
                    if row['type'] == 'left_wrist')
    assert stricter['match_thresholds'] == '0.90'
    assert stricter['ap_percent'] == 0
    assert stricter['absent_fp_at_score_threshold'] == 1
    assert stricter['localization_fp_at_score_threshold'] == 1
    assert stricter['fn_at_score_threshold'] == 2
    assert stricter['accuracy_percent'] == 40
