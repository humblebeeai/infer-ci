"""Check an uploaded CSV before any calculation.

Two levels of problems:

- **File errors** stop the whole file: not UTF-8, no header, missing, extra or
  repeated columns, no data rows, more than 10,000 rows, or no valid row left.
- **Row errors** remove one row and give its line number and reason. The
  calculation then runs on the remaining rows, and the screen says how many
  rows were used and which were removed.

Every value is read as text with the ``csv`` module and converted here, so the
rules are exact: labels must be ``0`` or ``1``, scores are parsed with Python's
``float()`` (exact, see ``run_config.read_csv``), and ``same_person`` must
agree with the two person keys.
"""

import csv
import io
import math
from dataclasses import dataclass, field

import pandas as pd

MAX_ROWS = 10_000          # the real face file has exactly 10,000 pairs

INDUSTRIAL_COLUMNS = ("sample_id", "y_true", "pred_a", "pred_b")
FACE_COLUMNS = ("pair_id", "person_a_key", "person_b_key", "same_person", "score")
COLUMNS = {"industrial": INDUSTRIAL_COLUMNS, "face": FACE_COLUMNS}

TRUE_TEXT = {"true", "1"}
FALSE_TEXT = {"false", "0"}


@dataclass
class RowError:
    line: int        # line number in the file, the header is line 1
    column: str      # column name, or "" for the whole row
    code: str
    message: str     # for the screen and the report


@dataclass
class Validation:
    kind: str
    data: pd.DataFrame | None = None       # valid rows, ready for run_config.evaluate_*
    file_error: str | None = None          # set when the whole file is rejected
    file_error_code: str | None = None
    row_errors: list[RowError] = field(default_factory=list)
    n_rows: int = 0                        # data rows in the file

    @property
    def ok(self):
        return self.file_error is None

    @property
    def n_used(self):
        return 0 if self.data is None else len(self.data)

    @property
    def n_rejected_rows(self):
        return len({e.line for e in self.row_errors})


def _fail(result, code, message):
    result.file_error_code, result.file_error = code, message
    result.data = None
    return result


def _label(text):
    text = text.strip()
    return int(text) if text in ("0", "1") else None


def _flag(text):
    t = text.strip().lower()
    if t in TRUE_TEXT:
        return True
    if t in FALSE_TEXT:
        return False
    return None


def _score(text):
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _check_industrial(rows, errors):
    """rows: [(line, {column: text})]. Returns the valid rows as records."""
    out = []
    for line, r in rows:
        bad = False
        if not r["sample_id"].strip():
            errors.append(RowError(line, "sample_id", "EMPTY_ID", "sample_id is empty"))
            bad = True
        values = {}
        for col in ("y_true", "pred_a", "pred_b"):
            v = _label(r[col])
            if v is None:
                errors.append(RowError(line, col, "NOT_BINARY",
                                       f"{col} is '{r[col]}'; it must be 0 or 1"))
                bad = True
            values[col] = v
        if not bad:
            out.append((line, {"sample_id": r["sample_id"].strip(), **values}))
    return out


def _check_face(rows, errors):
    out = []
    for line, r in rows:
        bad = False
        for col in ("pair_id", "person_a_key", "person_b_key"):
            if not r[col].strip():
                errors.append(RowError(line, col, "EMPTY_ID", f"{col} is empty"))
                bad = True
        same = _flag(r["same_person"])
        if same is None:
            errors.append(RowError(line, "same_person", "NOT_BOOLEAN",
                                   f"same_person is '{r['same_person']}'; "
                                   "it must be True or False"))
            bad = True
        score = _score(r["score"])
        if score is None:
            errors.append(RowError(line, "score", "BAD_SCORE",
                                   f"score is '{r['score']}'; it must be a finite number"))
            bad = True
        a, b = r["person_a_key"].strip(), r["person_b_key"].strip()
        if same is not None and a and b and same != (a == b):
            errors.append(RowError(
                line, "same_person", "FLAG_CONFLICT",
                f"same_person is {same}, but the two person keys are "
                f"{'the same' if a == b else 'different'}"))  # keys are not repeated: no identifiers in outputs
            bad = True
        if not bad:
            out.append((line, {"pair_id": r["pair_id"].strip(), "person_a_key": a,
                               "person_b_key": b, "same_person": same, "score": score}))
    return out


def _duplicate_ids(rows, id_col, errors):
    """IDs that appear on more than one row. Every such row is removed: we cannot
    tell which one is right. Checked on all rows, valid or not."""
    lines = {}
    for line, r in rows:
        key = r[id_col].strip()
        if key:
            lines.setdefault(key, []).append(line)
    dup = {k: v for k, v in lines.items() if len(v) > 1}
    for key, where in dup.items():
        for line in where:
            others = ", ".join(str(x) for x in where if x != line)
            errors.append(RowError(line, id_col, "DUPLICATE_ID",
                                   f"{id_col} '{key}' also appears on line {others}"))
    return set(dup)


def validate(content: bytes, kind: str) -> Validation:
    """Check an uploaded file of ``kind`` ``"industrial"`` or ``"face"``."""
    if kind not in COLUMNS:
        raise ValueError("kind must be 'industrial' or 'face'")
    result = Validation(kind)
    expected = COLUMNS[kind]

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return _fail(result, "NOT_UTF8", "The file is not a UTF-8 CSV file")
    if not text.strip():
        return _fail(result, "EMPTY_FILE", "The file is empty")

    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = [h.strip() for h in next(reader)]
        body = [(reader.line_num, row) for row in reader]
    except csv.Error as exc:
        return _fail(result, "BAD_CSV", f"The CSV format is invalid: {exc}")

    repeated = sorted({h for h in header if header.count(h) > 1})
    if repeated:
        return _fail(result, "REPEATED_COLUMN", f"Repeated column names: {', '.join(repeated)}")
    missing = [c for c in expected if c not in header]
    extra = [h for h in header if h not in expected]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(missing)}")
        if extra:
            parts.append(f"unknown: {', '.join(extra) or '(empty name)'}")
        return _fail(result, "WRONG_COLUMNS",
                     "The columns are wrong (" + "; ".join(parts) + f"). Required columns: {', '.join(expected)}")

    body = [(line, row) for line, row in body if any(cell.strip() for cell in row)]
    result.n_rows = len(body)
    if not body:
        return _fail(result, "NO_ROWS", "The file has no data rows")
    if len(body) > MAX_ROWS:
        return _fail(result, "TOO_MANY_ROWS",
                     f"Too many rows ({len(body):,}; the maximum is {MAX_ROWS:,})")

    errors = result.row_errors
    rows = []
    for line, row in body:
        if len(row) != len(header):
            errors.append(RowError(line, "", "WRONG_FIELD_COUNT",
                                   f"The row has {len(row)} values; it must have {len(header)}"))
            continue
        rows.append((line, dict(zip(header, row))))

    checked = []
    for line, r in rows:
        empty = [c for c in expected if not r[c].strip()]
        for c in empty:
            errors.append(RowError(line, c, "EMPTY_VALUE", f"{c} is empty"))
        if not empty:
            checked.append((line, r))
    check = _check_industrial if kind == "industrial" else _check_face
    id_col = expected[0]
    dup = _duplicate_ids(rows, id_col, errors)
    records = [(line, rec) for line, rec in check(checked, errors) if rec[id_col] not in dup]
    errors.sort(key=lambda e: (e.line, expected.index(e.column) if e.column in expected else -1))

    if not records:
        return _fail(result, "NO_VALID_ROWS", "No valid rows are left")
    df = pd.DataFrame([rec for _, rec in records], columns=list(expected))
    if kind == "industrial":
        df[["y_true", "pred_a", "pred_b"]] = df[["y_true", "pred_a", "pred_b"]].astype("int64")
    else:
        df["same_person"] = df["same_person"].astype(bool)
        df["score"] = df["score"].astype("float64")
    result.data = df
    return result
