# ChokePoint face-recognition attendance

This folder evaluates a face-recognition attendance system on the
[ChokePoint dataset](https://zenodo.org/records/815657) with `infer-ci`.

| File | What it does |
|---|---|
| `chokepoint_data.py` | Downloads ChokePoint archives and loads the ground truth (INF-48) |
| `predict_insightface.py` | Enrols 25 people and writes face predictions as CSV (INF-49) |
| `attendance_metrics.py` | Turns predictions into attendance records and computes the metrics (INF-50) |
| `chokepoint_attendance.ipynb` | Runs the whole example from start to end |

## What to install

Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # infer-ci and its dependencies
pip install matplotlib jupyter
```

To make the predictions yourself (optional), also install:

```bash
pip install insightface onnxruntime opencv-python
```

`curl` must be available for the downloads.

## What to download

All data goes to `datasets/chokepoint/` at the repository root. This folder is in
`.gitignore`: do not commit data or prediction files.

| File | Size | Needed for | Time |
|---|---|---|---|
| `groundtruth.tar.xz` | 0.5 MB | the notebook (downloaded by the notebook) | a few seconds |
| `predictions/P2E_S1_C3.csv` | 0.4 MB | the notebook | reuse the INF-49 CSV, or make it below |
| `predictions/P2E_S2_C2.csv`, `P2E_S3_C1.csv`, `P2E_S4_C2.csv` | varies | the notebook | generate below |
| `P1E_S1.tar.xz` | 385 MB | making predictions only | depends on your connection |
| `P2E_S1.tar.xz` | 572 MB | making predictions only | depends on your connection |
| `P2E_S2.tar.xz`, `P2E_S3.tar.xz`, `P2E_S4.tar.xz` | 576 MB, 980 MB, 933 MB | making predictions only | depends on your connection |

Making the predictions took 3 min 49 s for the gallery and 7 min 12 s for
`P2E_S1_C3` (both days, 2,926 frames) on an Apple M1 Pro CPU.

## How to run

1. Put the four prediction CSVs in `datasets/chokepoint/predictions/`, or
   make them from the repository root. The downloader retrieves one file at a time:

   ```bash
   python -c "import sys; sys.path.insert(0, 'notebooks/chokepoint'); \
   from chokepoint_data import download_chokepoint; \
   download_chokepoint(['groundtruth.tar.xz', 'P1E_S1.tar.xz', 'P2E_S1.tar.xz', 'P2E_S2.tar.xz', 'P2E_S3.tar.xz', 'P2E_S4.tar.xz'])"
   python notebooks/chokepoint/predict_insightface.py --sequences P2E_S1 P2E_S2 P2E_S3 P2E_S4
   ```

2. Open and run the notebook from top to bottom:

   ```bash
   jupyter notebook notebooks/chokepoint/chokepoint_attendance.ipynb
   ```

The notebook downloads `groundtruth.tar.xz` itself. A second run skips the
download and extraction. Set `CHOKEPOINT_DATA_DIR` to an absolute path to
use an existing dataset directory outside the checkout.

The notebook is committed without outputs to keep frame-level tables out of the
repository. Run it as described above to see the tables and charts.
