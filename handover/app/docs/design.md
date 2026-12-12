# Screen design: prototype evaluation dashboard

Deliverable A-1 of the prototype plan (v2): the screen flow and the design of the result screen. The look follows the public INFER website (reference only): dark header and footer with the Infer logo, amber accent, white rounded cards on a light grey page.

## Screen flow

The whole flow is one page. The result appears under the form, so the user can change a setting and run again without leaving it. The HTML report is a separate file built from the same result.

```
 Evaluate form ──Run evaluation──▶ checks the file
      ▲                              │
      │               ┌──────────────┼───────────────────────┐
      │               ▼              ▼                       ▼
      │      File cannot be used   Some rows rejected     All rows valid
      │      (yellow error box,    (results + "Rows        (results)
      │       what to fix)          left out" list)          │
      │               │              └──────────┬────────────┘
      └── fix the file┘                         ▼
      └── change threshold / type, same file ── Results ──Save as HTML report──▶ report file
```

| State | What the user sees |
|---|---|
| Start | The Evaluate form, with the settings of the default type (Industrial AI) |
| Running | The Run button shows "Processing…" and is disabled |
| File cannot be used | The form stays filled in; a yellow box says what is wrong and how to fix it (for example "Select Face verification") |
| Results | The results card under the form; the page scrolls to it |
| Report | A downloaded HTML file that opens without the dashboard |

## 1. Evaluate form

![Evaluate form](images/1-evaluate-form.png)

| Element | Behaviour |
|---|---|
| Evaluation type | Two cards: **Industrial AI** (compare two models) and **Face verification** (error rates). Switching the type changes the column hint and the settings shown |
| Upload CSV file | **Choose file** and the file name. **Use sample file** runs the supplied data for the selected type. After a run, the last file is kept and shown as "(same file as the last run)" |
| Column hint | The required columns, values and limits for the selected type |
| Settings | Confidence interval (95% bootstrap percentile, 9,999 resamples, seed 42), then for Industrial AI the models, positive class, metrics and resampling unit, and for Face verification the **threshold** (editable, with **Reset**), the rates and the resampling unit |
| Run evaluation | Disabled until a file is chosen; shows "Processing…" while running |

## 2. Result screen: Industrial AI

![Industrial AI results](images/2-industrial-results.png)

From top to bottom:

1. **Summary**: file, rows used (and how many were left out), model A, model B, positive class, the interval method.
2. **Interval charts**: model A (grey) and model B (amber) per metric with 95% intervals; the difference B − A with a dashed line at 0 and "model A higher ← → model B higher" under the axis.
3. **Table**: one row per metric (accuracy, precision, recall, F1), three columns: model A, model B, difference B − A. Each cell shows the estimate, the 95% interval, "Valid resamples n_valid: 9999 / 9999" and any warning codes as badges. A note explains the sign of B − A and an interval that contains 0.
4. **Bootstrap distributions**: one collapsible section per metric, each with three histograms (A, B, B − A) in the INFER website's style. A and B share one axis.
5. **Warnings**: every warning code with the result it belongs to and its meaning.
6. **Rows left out**: every rejected row with its line, column and reason.
7. **Run record** (collapsed on the screen, open in the report): run time, result ID, file and settings SHA-256, method, seed, models, display rule, engine versions.

**Save as HTML report** sits at the top right of the card.

## 3. Result screen: Face verification

![Face verification results](images/3-face-results.png)

The same layout, with the **threshold used** in the summary (and a note when it differs from the configured one), one interval chart per rate (FMR and FNMR each on their own axis), a table with the value, interval and n_valid, errors / pairs and persons per rate, and one histogram per rate.

## 4. Rejected rows and file errors

![Rows left out](images/4-rows-left-out.png)

Rows that fail a check are listed with their line, column and reason, and are left out of the calculation; the summary shows "6 / 10 · 4 rows left out".

![File error](images/5-file-error.png)

When the whole file cannot be used, no result is shown. The yellow box names the problem and the fix.

## 5. HTML report

![HTML report](images/6-html-report.png)

The report has the same header and footer, the same results part as the screen (byte for byte), and the run record opened. Collapsed sections open automatically, so the whole report prints. It uses system fonts and no external files, so it opens offline. Sample reports: [`../samples/`](../samples/).

## Display rules

| Rule | Example |
|---|---|
| Four decimals, rounded half up, on the 0–1 scale | 0.8699, FMR 0.0006 |
| A value that cannot be computed | **Unavailable** (red), never 0 |
| A measured zero | 0.0000 |
| A negative difference keeps its sign | −0.0918, −0.0000 |
| n_valid as a whole number next to every interval | 9999 / 9999 |
| Warnings | code badge next to the value, meaning in the Warnings list |

The text "Unavailable" is set in `../settings.yaml` (`display.missing`); the checklist's Korean wording is "산출 불가".

## Out of scope

As in the plan: login, multiple languages, mobile layout (the page works at narrow widths but is designed for a desktop browser), hosting, and changes to the public website.
