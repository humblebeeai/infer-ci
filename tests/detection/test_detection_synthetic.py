"""Detection metrics on a tiny synthetic dataset.

These tests need no ultralytics, torch, model download or real dataset.
The detection code only reads ``result.path`` and
``result.boxes.xyxy / conf / cls`` (via ``.cpu().numpy()``) from each
prediction, so small stand-in objects are enough. The images are blank PNGs,
because ``_load_ground_truth`` only reads their size.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from infer_ci import evaluate_metric, map, map50, precision, recall
from infer_ci.detection.metrics import _compute_ap

IMAGE_WIDTH, IMAGE_HEIGHT = 100, 200
N_IMAGES = 6
BOOTSTRAP = dict(method='bootstrap_percentile', n_resamples=200, random_state=0)



class _Array:
    """Stands in for a torch tensor: supports .cpu().numpy()."""

    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _Array(np.reshape(xyxy, (-1, 4)))
        self.conf = _Array(conf)
        self.cls = _Array(cls)

    def __len__(self):
        return len(self.conf.numpy())


class _Result:
    """Stands in for ultralytics.engine.results.Results."""

    def __init__(self, path, xyxy, conf, cls):
        self.path = str(path)
        self.boxes = _Boxes(xyxy, conf, cls)


@pytest.fixture
def dataset(tmp_path):
    """Six images, one 40x60 px box each, classes alternating 0 and 1.

    Returns the dataset folder and, per image, (class, box in pixel xyxy).
    """
    root = tmp_path / 'dataset'
    (root / 'images').mkdir(parents=True)
    (root / 'labels').mkdir()
    box_w, box_h = 40, 60
    ground_truth = {}
    for i in range(N_IMAGES):
        name = f'img{i}'
        Image.new('RGB', (IMAGE_WIDTH, IMAGE_HEIGHT)).save(root / 'images' / f'{name}.png')
        cls = i % 2
        # YOLO label format: class x_center y_center width height (normalised)
        (root / 'labels' / f'{name}.txt').write_text(
            f'{cls} 0.5 0.5 {box_w / IMAGE_WIDTH} {box_h / IMAGE_HEIGHT}\n')
        cx, cy = IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2
        ground_truth[name] = (cls, [cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2])
    return root, ground_truth


def _perfect_predictions(root, ground_truth):
    return [_Result(root / 'images' / f'{name}.png', box, [0.9], [cls])
            for name, (cls, box) in ground_truth.items()]


def _imperfect_predictions(root, ground_truth):
    """img0 missed, img1 predicted with the wrong class, img2 has an extra box.

    That leaves 4 of the 6 ground-truth boxes found, so recall is 4/6.
    """
    predictions = []
    for name, (cls, box) in ground_truth.items():
        if name == 'img0':
            xyxy, conf, classes = np.zeros((0, 4)), [], []
        elif name == 'img1':
            xyxy, conf, classes = [box], [0.9], [1 - cls]
        elif name == 'img2':
            xyxy, conf, classes = [box, [0, 0, 30, 30]], [0.9, 0.8], [cls, cls]
        else:
            xyxy, conf, classes = [box], [0.9], [cls]
        predictions.append(_Result(root / 'images' / f'{name}.png', xyxy, conf, classes))
    return predictions


@pytest.mark.parametrize('metric, expected', [
    (map, 1.0),
    (map50, 1.0),
    (precision, 1.0),
    (recall, 1.0),
])
def test_perfect_predictions(dataset, metric, expected):
    root, ground_truth = dataset
    value, (lower, upper) = metric(str(root), _perfect_predictions(root, ground_truth), **BOOTSTRAP)
    assert value == pytest.approx(expected)
    assert lower == pytest.approx(expected)
    assert upper == pytest.approx(expected)


@pytest.mark.parametrize('metric', [map, map50, precision, recall])
def test_imperfect_predictions_interval(dataset, metric):
    root, ground_truth = dataset
    value, (lower, upper) = metric(str(root), _imperfect_predictions(root, ground_truth), **BOOTSTRAP)
    assert 0.0 <= lower <= value <= upper <= 1.0
    assert value < 1.0
    assert lower < upper


def test_imperfect_recall_value(dataset):
    root, ground_truth = dataset
    value = recall(str(root), _imperfect_predictions(root, ground_truth), compute_ci=False)
    assert value == pytest.approx(4 / 6)


def test_map_not_above_map50(dataset):
    # mAP@0.5:0.95 averages over stricter IoU thresholds, so it cannot exceed mAP@0.5.
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    assert map(str(root), predictions, compute_ci=False) <= map50(str(root), predictions, compute_ci=False)


@pytest.mark.parametrize('metric_name, metric', [
    ('map', map), ('map50', map50), ('precision', precision), ('recall', recall),
])
def test_unified_interface_matches_direct_call(dataset, metric_name, metric):
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    unified = evaluate_metric(str(root), predictions, task='detection', metric=metric_name, **BOOTSTRAP)
    direct = metric(str(root), predictions, **BOOTSTRAP)
    assert unified[0] == pytest.approx(direct[0])
    assert unified[1] == pytest.approx(direct[1])


def test_same_random_state_gives_same_interval(dataset):
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    first = map50(str(root), predictions, **BOOTSTRAP)
    second = map50(str(root), predictions, **BOOTSTRAP)
    assert first[1] == pytest.approx(second[1])


METRICS = [map, map50, precision, recall]


@pytest.mark.parametrize('metric', METRICS)
@pytest.mark.parametrize('extra', ['aaa', 'img2b', 'zzz'])
def test_label_file_without_image_changes_nothing(dataset, metric, extra):
    # The loader skips this label file; the images after it must keep their own labels.
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    expected = metric(str(root), predictions, **BOOTSTRAP)
    (root / 'labels' / f'{extra}.txt').write_text('0 0.1 0.1 0.05 0.05\n')
    assert metric(str(root), predictions, **BOOTSTRAP) == expected


def test_prediction_of_a_skipped_label_file_is_left_out(dataset, capsys):
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    (root / 'images' / 'img3.png').unlink()
    expected = recall(str(root), [p for p in predictions if Path(p.path).stem != 'img3'], compute_ci=False)
    assert recall(str(root), predictions, compute_ci=False) == expected
    assert 'img3: no img3.txt with a matching' in capsys.readouterr().out


@pytest.mark.parametrize('metric', METRICS)
def test_order_of_predicted_boxes_does_not_matter(dataset, metric):
    root, ground_truth = dataset
    rng = np.random.default_rng(0)
    in_order, shuffled = [], []
    for name, (cls, box) in ground_truth.items():
        conf = np.sort(rng.random(4))[::-1]
        # The right box, a second hit on it, a box in the wrong place, the other class.
        boxes = np.array([box, np.add(box, 3), [0, 0, 30, 30], box], dtype=float)
        classes = np.array([cls, cls, cls, 1 - cls])
        path = root / 'images' / f'{name}.png'
        order = rng.permutation(4)
        in_order.append(_Result(path, boxes, conf, classes))
        shuffled.append(_Result(path, boxes[order], conf[order], classes[order]))
    assert metric(str(root), shuffled, **BOOTSTRAP) == metric(str(root), in_order, **BOOTSTRAP)


def test_seed_is_random_state(dataset):
    root, ground_truth = dataset
    predictions = _imperfect_predictions(root, ground_truth)
    options = {k: v for k, v in BOOTSTRAP.items() if k != 'random_state'}
    by_seed = recall(str(root), predictions, seed=7, **options)
    assert by_seed == recall(str(root), predictions, random_state=7, **options)
    with pytest.raises(ValueError, match='not both'):
        recall(str(root), predictions, seed=7, random_state=8, **options)
    with pytest.raises(ValueError, match='pass 0.95'):
        recall(str(root), predictions, confidence_level=95, **options)


@pytest.mark.parametrize('metric', [map, map50, precision, recall])
def test_per_class_uses_random_state(dataset, metric, monkeypatch):
    import infer_ci.detection.metrics as module
    seen = {}
    monkeypatch.setattr(module, '_compute_per_class_ci', lambda **kwargs: seen.update(kwargs))
    root, ground_truth = dataset
    metric(str(root), _imperfect_predictions(root, ground_truth), plot_per_class=True, seed=7)
    assert seen['random_state'] == 7


def test_empty_predictions_raise(dataset):
    root, _ = dataset
    with pytest.raises(ValueError, match='empty'):
        map(str(root), [], compute_ci=False)


def test_missing_labels_folder_raises(tmp_path):
    (tmp_path / 'images').mkdir()
    with pytest.raises(FileNotFoundError, match='Labels directory'):
        map(str(tmp_path), [_Result(tmp_path / 'images' / 'a.png', np.zeros((0, 4)), [], [])],
            compute_ci=False)


# --- average precision as COCO defines it --------------------------------------

def test_ap_gives_nothing_for_objects_that_were_not_found():
    # 2 of 4 objects found without a false alarm. The precision is 1 at the 51
    # recall levels 0, 0.01, ..., 0.5 and 0 at the other 50. Up to 0.4.0rc1: 0.75.
    assert _compute_ap(np.array([0.25, 0.5]), np.array([1.0, 1.0])) == pytest.approx(51 / 101)


def test_ap_uses_the_highest_precision_at_that_recall_or_above():
    # right, wrong, right on 2 objects: precision 1 up to recall 0.5, then 2/3
    ap = _compute_ap(np.array([0.5, 0.5, 1.0]), np.array([1.0, 1 / 2, 2 / 3]))
    assert ap == pytest.approx((51 * 1.0 + 50 * 2 / 3) / 101)


def test_ap_is_zero_when_nothing_is_right():
    assert _compute_ap(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 0.0


# Boxes as (image, class, x, y, width, height), predictions also with a confidence.
COCO_TRUTH = [
    (0, 1, 41, 53, 32, 36), (0, 0, 47, 7, 29, 37), (0, 0, 30, 59, 36, 36),
    (0, 0, 2, 26, 20, 22), (1, 0, 58, 41, 38, 24), (1, 1, 52, 11, 30, 39),
    (2, 1, 21, 38, 32, 22), (2, 0, 34, 58, 28, 32), (3, 0, 58, 57, 24, 20),
    (3, 1, 28, 56, 32, 38), (3, 0, 10, 22, 38, 40), (4, 1, 28, 45, 31, 30),
    (4, 0, 3, 1, 35, 27), (4, 0, 31, 26, 38, 34), (5, 1, 9, 24, 39, 26),
    (5, 0, 44, 48, 33, 22), (5, 1, 30, 5, 35, 24),
]
COCO_PREDICTIONS = [
    (0, 1, 37, 51, 30, 39, 0.87), (0, 0, 45, 9, 27, 41, 0.68), (0, 0, 29, 63, 36, 33, 0.72),
    (0, 0, 2, 29, 24, 25, 0.64), (0, 1, 5, 120, 25, 25, 0.21), (1, 0, 58, 37, 39, 27, 0.48),
    (1, 1, 55, 7, 32, 39, 0.65), (2, 1, 17, 39, 30, 20, 0.56), (2, 0, 34, 59, 28, 34, 0.6),
    (2, 0, 5, 120, 25, 25, 0.26), (3, 0, 60, 57, 27, 16, 0.88), (3, 0, 26, 53, 33, 35, 0.68),
    (3, 0, 11, 18, 37, 44, 0.33), (4, 0, 7, -2, 34, 31, 0.6), (4, 0, 30, 24, 40, 37, 0.83),
    (5, 0, 47, 51, 37, 18, 0.85), (5, 1, 28, 9, 34, 20, 0.95), (5, 0, 5, 120, 25, 25, 0.4),
]


@pytest.mark.parametrize('min_conf, coco_map, coco_map50', [
    (0.0, 0.3112293729372937, 0.7590759075907592),
    (0.6, 0.23657315731573159, 0.5973597359735974),
], ids=['all boxes', 'confidence 0.6 and above'])
def test_map_equals_the_official_coco_tool(tmp_path, min_conf, coco_map, coco_map50):
    """The expected values come from pycocotools (COCOeval, bbox) on the same boxes."""
    (tmp_path / 'images').mkdir()
    (tmp_path / 'labels').mkdir()
    results = []
    for image in range(6):
        path = tmp_path / 'images' / f'{image}.png'
        Image.new('RGB', (IMAGE_WIDTH, IMAGE_HEIGHT)).save(path)
        (tmp_path / 'labels' / f'{image}.txt').write_text(''.join(
            f'{c} {(x + w / 2) / IMAGE_WIDTH} {(y + h / 2) / IMAGE_HEIGHT} '
            f'{w / IMAGE_WIDTH} {h / IMAGE_HEIGHT}\n'
            for i, c, x, y, w, h in COCO_TRUTH if i == image))
        found = [row[1:] for row in COCO_PREDICTIONS if row[0] == image and row[-1] >= min_conf]
        results.append(_Result(path, [[x, y, x + w, y + h] for _, x, y, w, h, _ in found],
                               [row[-1] for row in found], [row[0] for row in found]))
    assert map(str(tmp_path), results, compute_ci=False) == pytest.approx(coco_map, abs=1e-9)
    assert map50(str(tmp_path), results, compute_ci=False) == pytest.approx(coco_map50, abs=1e-9)


@pytest.mark.parametrize('line', ['0 .1 .1 .9 .1 .9 .9 .1 .9 .5', '0 .5 .5 .2 .2 .9'])
def test_label_file_without_five_columns_raises(dataset, line):
    # Up to 0.4.0rc2 an outline with 10 numbers was read as two boxes.
    root, ground_truth = dataset
    (root / 'labels' / 'img0.txt').write_text('\n'.join([line] * 5) + '\n')
    with pytest.raises(ValueError, match=r'img0\.txt.*expected 5 columns'):
        map50(str(root), _perfect_predictions(root, ground_truth), compute_ci=False)


def test_label_file_with_one_blank_line_has_no_objects(dataset):
    root, ground_truth = dataset
    (root / 'labels' / 'img0.txt').write_text('\n')
    predictions = _perfect_predictions(root, ground_truth)
    assert map50(str(root), predictions, compute_ci=False) < 1
