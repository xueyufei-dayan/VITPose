import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('keypoint_eval', Path(__file__).resolve().parents[2] / 'scripts/evaluate_keypoint_task.py')
eval_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_module)


def point(x=0, score=1, truncation=0, probability=.1):
    return dict(category_id=20, x=x, y=0, score=score,
                truncation=truncation, truncation_prob=probability)


def frame(gt, pred, eligible=(20,)):
    return dict(gt=gt, points=pred, eligible=eligible)


def test_boundary_and_distant_fn_only():
    assert eval_module.match([point()], [point(50)])[:3] == (1, 0, 0)
    assert eval_module.match([point()], [point(50.01)])[:3] == (0, 0, 1)
    assert eval_module.match([], [point()])[:3] == (0, 1, 0)
    assert eval_module.match([point()], [])[:3] == (0, 0, 1)


def test_hungarian_not_greedy_and_excess_predictions():
    # Global optimum pairs 0->-2 and 4->1 rather than greedy 0->1.
    result = eval_module.match([point(0), point(4)], [point(1), point(-2), point(1000)])
    assert result[:3] == (2, 1, 0)
    assert {(i, j) for i, j, _ in result[3]} == {(0, 1), (1, 0)}


def test_custom_ap_and_workpoint():
    samples = [frame([point()], [point(score=.9)]),
               frame([], [point(score=.8)]),
               frame([point()], [point(120, score=.7)])]
    result, curve = eval_module.evaluate_class(samples, 20)
    assert (result['TP'], result['FP'], result['FN']) == (1, 1, 1)
    assert result['Precision'] == .5
    assert result['Recall'] == .5
    assert result['CustomAP50'] == pytest.approx(51 / 101)
    assert len(curve) == 3


def test_unknown_missing_and_empty_predictions():
    samples = [frame([], [point()], eligible=()), frame([point()], [])]
    result, _ = eval_module.evaluate_class(samples, 20)
    assert result['FP'] == 0
    assert result['FN'] == 1
    assert result['Precision'] is None
    assert result['CustomAP50'] == 0
    result, _ = eval_module.evaluate_class(samples, 19)
    assert result['CustomAP50'] is None


def test_truncation_confusion_and_localization_coverage():
    samples = [frame([point(truncation=g)], [point(probability=p)])
               for g, p in [(1, .5), (1, .4), (0, .9), (0, .1)]]
    samples.append(frame([point(truncation=1)], [point(101, probability=.9)]))
    result, _ = eval_module.evaluate_class(samples, 20)
    assert [result['truncation_' + k] for k in ('TP', 'FP', 'FN', 'TN')] == [1, 1, 1, 1]
    assert result['truncation_coverage'] == .8


def test_missing_prediction_frame_is_error(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_text('')
    with pytest.raises(ValueError, match='Missing prediction frames'):
        eval_module.read_predictions(path, [dict(task_id='a', frame_index=0)])


def test_binary_ap_ranking_and_ties():
    assert eval_module.binary_ap([1, 0, 1], [.9, .8, .7]) == pytest.approx(5 / 6)
    assert eval_module.binary_ap([1, 0], [.5, .5]) == .5
    assert eval_module.binary_ap([0], [.9]) is None
    assert eval_module.binary_ap([], []) is None
