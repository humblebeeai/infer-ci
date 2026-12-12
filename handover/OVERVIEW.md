# Handover package: start here

This folder is everything needed to evaluate AI models **with confidence intervals** and show the results on a screen and in a report. If you know nothing about it yet, read this page first. [README.md](README.md) is the technical reference.

## What problem it solves

An AI model's accuracy, error rate or F1 measured on a test set is only an estimate. A different test set would give a different number. A **confidence interval** shows how far the true value could be from the measured one. Reporting a model as "86.99% accurate" without it hides how uncertain that number is.

The package covers two cases:

| Case | Question it answers |
|---|---|
| **Industrial AI** (defect detection) | Is model B better than model A, and by how much? Accuracy, precision, recall and F1 of both models on the same test units, and the difference B − A, each with a 95% interval |
| **Face verification** | How often does the system accept two different people as the same person (FMR), and how often does it reject the same person (FNMR)? Each with a 95% interval that accounts for some people being harder to recognise than others |

All calculations come from **infer-ci**, the open-source library in this repository, pinned to a tagged release so the numbers can be reproduced exactly.

## What is inside

```
handover/
├── OVERVIEW.md          this page
├── README.md            technical reference: install, run, settings, display rule, acceptance tests
├── config.yaml          the settings every calculation uses
├── run_config.py        loads the settings and runs the calculations
├── requirements.lock    exact versions of every dependency
├── Dockerfile           reference image that runs the acceptance check
├── industrial/          industrial test data: model A vs model B
├── face/                synthetic face verification data and its threshold
├── tests/               acceptance cases with the expected results
└── app/                 the evaluation dashboard (screen + HTML report)
```

| Part | What it is | When you need it |
|---|---|---|
| **`app/`** | A web page that runs in Docker: choose a CSV file, see the results with intervals and charts, save an HTML report | To use or demonstrate the evaluation. Start with [app/README.md](app/README.md) |
| **`industrial/`** | 392 units from a real semiconductor production line (the public SECOM dataset), with the true label and the predictions of two models: A (logistic regression) and B (XGBoost) | The industrial example and its source |
| **`face/`** | 10,000 synthetic face comparison scores among 200 simulated persons, and the threshold that decides "same person". No real faces or person data | The face example and its source |
| **`config.yaml`** | The fixed settings: interval method, 9,999 resamples, seed 42, 95% level, the face threshold, file checksums and package versions | Whenever you need to know exactly how a number was computed |
| **`run_config.py`** | Reads `config.yaml`, checks it, and runs the calculations. The dashboard uses it too | To compute results from code, without the screen |
| **`tests/`** | 12 small and real test cases, their expected results (some checked by hand), and a script that compares any export with them | To prove that a screen, a report or a new version gives the right numbers |
| **`requirements.lock`, `Dockerfile`** | Pinned dependencies and a reference image for Apple Silicon (linux/arm64) | To reproduce the exact environment |

## Terms

**Confidence interval.** The range the true value is likely to be in, at 95% confidence. Accuracy 0.8699 [0.8367, 0.9031] means the measured accuracy is 0.8699 and the true accuracy is probably between 0.8367 and 0.9031.

**Bootstrap.** The method behind the intervals. The test data is resampled 9,999 times, the metric is computed on each resample, and the interval is read from those values. **n_valid** is the number of resamples where the metric could be computed; it appears next to every interval.

**B − A.** Model B's value minus model A's. A positive value means B scored higher. If the interval includes 0, the data doesn't show which model is better.

**FMR and FNMR.** FMR (false match rate) is the share of pairs of two different people that the system accepts as the same person. FNMR (false non-match rate) is the share of pairs of the same person that it rejects. Both depend on the **threshold**: two images count as the same person when their score is at or above it.

**Person-level.** Face intervals resample whole persons rather than single pairs, because all pairs of one person tend to be easy or hard together.

**Unavailable.** Shown when a value can't be computed on the data, for example precision when a model predicts no defects at all. It is never replaced by 0. Results like this also carry a **warning code**, such as `ZERO_DENOMINATOR`, with a short explanation.
