"""Prototype evaluation dashboard: one page from file selection to the HTML report.

Run::

    uvicorn main:app --app-dir handover/app --host 0.0.0.0 --port 8000

``GET /`` shows the form and the settings. ``POST /evaluate`` checks the file,
runs the evaluation and shows the results on the same page. ``GET
/report/{run_id}.html`` saves the result being viewed as a standalone HTML
report. Screen and report are rendered from the same result record with the
same template part, so they show the same values.
"""

import json
import os
import secrets
import warnings
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

import charts
import evaluate as ev
from validate import MAX_BYTES, MAX_ROWS

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("HANDOVER_CONFIG", ev.HANDOVER_DIR / "config.yaml"))
MAX_STORED_RUNS = 50

with warnings.catch_warnings():
    # a version difference is shown on the page from the record; no need to print it
    warnings.simplefilter("ignore", ev.run_config.ConfigVersionWarning)
    CFG = ev.run_config.load_config(CONFIG_PATH)
SETTINGS = ev.load_settings()

app = FastAPI(title="INFER evaluation dashboard (prototype)", docs_url=None, redoc_url=None)
templates = Jinja2Templates(directory=APP_DIR / "templates")
templates.env.globals["charts"] = charts.charts
templates.env.globals["histogram"] = charts.histogram
templates.env.globals["shared_range"] = charts.shared_range
# "Use sample file": the supplied data files named in config.yaml
SAMPLES = {kind: CFG["base_dir"] / CFG[kind]["data_file"] for kind in ("industrial", "face")}
RUNS: "OrderedDict[str, dict]" = OrderedDict()  # run_id -> record, in memory only
# upload_id -> (kind, file name, content): lets the user re-run the same file with another
# threshold without choosing it again. In memory only, the last few uploads.
UPLOADS: "OrderedDict[str, tuple]" = OrderedDict()
MAX_STORED_UPLOADS = 10


def _context(**extra):
    return {"cfg": CFG, "metric_labels": ev.METRIC_LABELS, "rate_labels": ev.RATE_LABELS,
            "expected_versions": CFG["versions"], "running_versions": ev.versions(),
            "max_rows": MAX_ROWS, "missing_text": SETTINGS["display"]["missing"],
            "sample_names": {k: p.name for k, p in SAMPLES.items()}, **extra}


def _store(record):
    run_id = record["record_sha256"][:16]
    RUNS[run_id] = record
    RUNS.move_to_end(run_id)
    while len(RUNS) > MAX_STORED_RUNS:
        RUNS.popitem(last=False)
    return run_id


def _keep_upload(kind, name, content):
    upload_id = secrets.token_hex(8)
    UPLOADS[upload_id] = (kind, name, content)
    while len(UPLOADS) > MAX_STORED_UPLOADS:
        UPLOADS.popitem(last=False)
    return upload_id


@app.middleware("http")
async def limit_body(request: Request, call_next):
    """Refuse oversized uploads before they are read (10,000 rows are well under 1 MB)."""
    size = request.headers.get("content-length")
    if request.method == "POST" and size and size.isdigit() and int(size) > MAX_BYTES + 64 * 1024:
        return Response(f"The file is too large; up to {MAX_ROWS:,} rows are accepted.",
                        status_code=413, media_type="text/plain; charset=utf-8")
    return await call_next(request)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", _context(kind="industrial"))


@app.post("/evaluate", response_class=HTMLResponse)
def run_evaluation(request: Request, kind: str = Form(...),
                   file: UploadFile | None = File(None), threshold: str = Form(""),
                   use_sample: str = Form(""), upload_id: str = Form("")):
    # A plain def: FastAPI runs it in a worker thread, so a slow upload or
    # evaluation does not stop other requests from being served.
    if kind not in ("industrial", "face"):
        raise HTTPException(400, "kind must be industrial or face")
    kept = None
    if use_sample:
        content, name = SAMPLES[kind].read_bytes(), SAMPLES[kind].name
    elif file is not None and file.filename:
        content, name = file.file.read(MAX_BYTES + 1), Path(file.filename).name
        kept = _keep_upload(kind, name, content)
    elif upload_id in UPLOADS:  # any type: after a wrong-type error the user switches type
        _, name, content = UPLOADS[upload_id]
        kept = upload_id
    else:
        ctx = _context(kind=kind, threshold_text=threshold,
                       form_error="Choose a CSV file, or tick “Use sample file”.")
        return templates.TemplateResponse(request, "index.html", ctx, status_code=422)
    value, threshold_error = ev.parse_threshold(threshold) if kind == "face" else (None, None)
    if threshold_error:
        ctx = _context(kind=kind, threshold_text=threshold, threshold_error=threshold_error,
                       use_sample=bool(use_sample), upload_id=kept,
                       kept_name=name if kept else None)
        return templates.TemplateResponse(request, "index.html", ctx, status_code=422)
    validation, record = ev.evaluate(content, kind, name, CFG, SETTINGS, threshold=value)
    ctx = _context(kind=kind, validation=validation, file_name=name,
                   threshold_text=threshold.strip() if kind == "face" else "",
                   use_sample=bool(use_sample), upload_id=kept,
                   kept_name=name if kept else None)
    if record is not None:
        ctx.update(record=record, run_id=_store(record),
                   warning_summary=ev.warning_summary(record))
    status = 200 if record is not None else 422
    return templates.TemplateResponse(request, "index.html", ctx, status_code=status)


@app.get("/report/{run_id}.html")
def report(request: Request, run_id: str):
    record = RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "Result not found. Run the evaluation again.")
    html = templates.get_template("report.html").render(_context(
        request=request, record=record, run_id=run_id, is_report=True,
        warning_summary=ev.warning_summary(record),
        record_json=json.dumps(record, ensure_ascii=False, indent=1)
        .replace("</", "<\\/")))
    filename = f"infer-report-{record['kind']}-{run_id}.html"
    return Response(html, media_type="text/html; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
