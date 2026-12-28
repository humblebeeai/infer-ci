# Tests

Run the default test suite from the repository root:

```bash
python -m pytest tests/
```

## Folders

| Folder | What it tests |
|---|---|
| `classification/`, `regression/`, `detection/`, `verification/` | the metrics in the folder of the same name in `src/infer_ci/` |
| `intervals/` | the interval methods: bootstrap, DeLong, Takahashi |
| `evaluator/` | `MetricEvaluator` and `CIResult` |
| `package/` | rules for every metric: input checks, agreement with scikit-learn, code written for 0.3.0, documentation examples |
| `handover/` | the prototype in `handover/`: data, settings, expected results and the app |
| `notebooks/` | the helper modules in `notebooks/chokepoint/` |
| `reference/` | a second implementation of the formulas, used to check infer-ci (no tests inside) |

Run one folder with `python -m pytest tests/classification`.

## Slow tests

Tests marked `slow` are excluded by default (`pytest.ini`). At the moment
there is one: `detection/test_object_detection_ci.py`, which runs a real YOLO model on
the coco128 dataset (about 20 seconds). Run it with:

```bash
python -m pytest -m slow
```

It needs:

- `ultralytics` (installs PyTorch): `pip install ultralytics`
- the coco128 dataset in `datasets/coco128/`, with the pictures directly in
  `images/` and the label files directly in `labels/`. The zip keeps them one
  level deeper, in `train2017/`, so the last two lines move them up.
  `datasets/` is ignored by git, so download it once:

  ```bash
  mkdir -p datasets
  curl -L -o coco128.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
  unzip -q coco128.zip -d datasets && rm coco128.zip
  mv datasets/coco128/images/train2017/* datasets/coco128/images/ && rmdir datasets/coco128/images/train2017
  mv datasets/coco128/labels/train2017/* datasets/coco128/labels/ && rmdir datasets/coco128/labels/train2017
  ```

If either is missing, the test is skipped with the reason.
The model file `yolov8n.pt` is downloaded into a temporary folder on each run.

The detection metrics are also covered by `detection/test_detection_synthetic.py`, which
needs neither `ultralytics` nor a dataset and runs in the default suite.
