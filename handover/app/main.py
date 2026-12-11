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
import warnings
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

import evaluate as ev
from validate import MAX_ROWS

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("HANDOVER_CONFIG", ev.HANDOVER_DIR / "config.yaml"))
MAX_STORED_RUNS = 50

with warnings.catch_warnings():
    # a version difference is shown on the page from the record; no need to print it
    warnings.simplefilter("ignore", ev.run_config.ConfigVersionWarning)
    CFG = ev.run_config.load_config(CONFIG_PATH)
SETTINGS = ev.load_settings()

app = FastAPI(title="INFER 평가 대시보드 (프로토타입)", docs_url=None, redoc_url=None)
templates = Jinja2Templates(directory=APP_DIR / "templates")
RUNS: "OrderedDict[str, dict]" = OrderedDict()  # run_id -> record, in memory only


def _context(**extra):
    return {"cfg": CFG, "metric_labels": ev.METRIC_LABELS, "rate_labels": ev.RATE_LABELS,
            "expected_versions": CFG["versions"], "running_versions": ev.versions(),
            "max_rows": MAX_ROWS, **extra}


def _store(record):
    run_id = record["record_sha256"][:16]
    RUNS[run_id] = record
    RUNS.move_to_end(run_id)
    while len(RUNS) > MAX_STORED_RUNS:
        RUNS.popitem(last=False)
    return run_id


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", _context(kind="industrial"))


@app.post("/evaluate", response_class=HTMLResponse)
async def run_evaluation(request: Request, kind: str = Form(...),
                         file: UploadFile = File(...)):
    if kind not in ("industrial", "face"):
        raise HTTPException(400, "kind must be industrial or face")
    content = await file.read()
    name = Path(file.filename or "upload.csv").name
    validation, record = ev.evaluate(content, kind, name, CFG, SETTINGS)
    ctx = _context(kind=kind, validation=validation, file_name=name)
    if record is not None:
        ctx.update(record=record, run_id=_store(record),
                   warning_summary=ev.warning_summary(record))
    status = 200 if record is not None else 422
    return templates.TemplateResponse(request, "index.html", ctx, status_code=status)


@app.get("/report/{run_id}.html")
def report(request: Request, run_id: str):
    record = RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "결과를 찾을 수 없습니다. 평가를 다시 실행하세요.")
    html = templates.get_template("report.html").render(_context(
        request=request, record=record, run_id=run_id, is_report=True,
        warning_summary=ev.warning_summary(record),
        record_json=json.dumps(record, ensure_ascii=False, indent=1)
        .replace("</", "<\\/")))
    filename = f"infer-report-{record['kind']}-{run_id}.html"
    return Response(html, media_type="text/html; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
