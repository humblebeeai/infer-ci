---
title: File Structure
---

# 📂 File Structure

```txt
infer-ci/
├── src/infer_ci/           # The library
|   ├── classification/         # Accuracy, precision, recall, F1, AUC, ... one file per metric
|   ├── regression/             # MAE, MSE, R², MAPE, ... one file per metric
|   ├── detection/              # mAP, precision and recall for object detection
|   ├── verification/           # FMR and FNMR for face verification
|   ├── intervals/              # Interval methods: Wilson and others, Takahashi, DeLong, bootstrap
|   ├── evaluator.py            # MetricEvaluator: evaluate(), the one way to call every metric
|   ├── comparison.py           # compare_models(): model A against model B
|   ├── result.py               # CIResult, the result of a calculation
|   ├── ci_warnings.py          # Warning codes
|   ├── visualize.py            # Bootstrap plots
|   ├── _registry.py            # Table of every metric that evaluate() knows (internal)
|   ├── _validation.py          # Input checks (internal)
|   └── __version__.py          # Version number, changed with each release
├── tests/                  # Tests, in folders that match the library (see tests/README.md)
├── docs/                   # Pages of https://infer.humblebee.ai
|   ├── getting-started/        # Installation, quick start, warning codes, repeated people
|   ├── examples/               # Worked examples
|   ├── api-docs/               # One page per function
|   ├── research/               # Method selection, coverage study, references
|   ├── dev/                    # Pages for contributors, such as this one
|   ├── about/                  # FAQ, authors, contact, license
|   ├── assets/                 # Logo and scripts of the site
|   └── images/                 # Pictures used by the README and the pages
├── examples/               # Example script
├── notebooks/              # Example notebooks
├── datasets/               # Small CSV files used by tests and notebooks (other data is ignored by git)
├── benchmarks/             # Speed and coverage studies, run by hand
├── handover/               # Prototype: input data, settings, expected results and the dashboard app
├── scripts/                # Build, test, docs and release scripts (also through the Makefile)
├── requirements/           # Dependencies per purpose: plot, test, build, docs, examples, dev
├── overrides/              # Changes to the theme of the documentation site
├── templates/              # Example settings file shown on the Configuration page
├── .github/                # Workflows, pull request template, code owners
├── CHANGELOG.md            # What changed in each version
├── CONTRIBUTING.md         # Short guide; the full one is docs/dev/contributing.md
├── README.md, README.ko.md # Project page in English and Korean
├── pyproject.toml          # Package settings
├── requirements.txt        # Dependencies of the library
├── MANIFEST.in             # Files left out of the source package
├── mkdocs.yml              # Settings of the documentation site
└── pytest.ini              # Test settings
```

These folders are made by tools and are not committed: `build/`, `dist/`, `site/`, `htmlcov/`, `results/`.

## Where new files go

| New file | Folder |
|---|---|
| A metric | `src/infer_ci/<task>/`, one file per metric, and one entry in `_registry.py` |
| An interval method | `src/infer_ci/intervals/` |
| A test | the folder in `tests/` with the same name as the folder in `src/infer_ci/` |
| A documentation page | the matching folder in `docs/`, and one line in the `.nav.yml` of that folder |
| A notebook | `notebooks/` |
