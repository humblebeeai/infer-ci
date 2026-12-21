"""Interval charts as inline SVG: a dot for each estimate, a line for its 95% CI.

Built from the result record, so the screen and the HTML report draw the same chart.
"""

import hashlib
import math
from html import escape

from markupsafe import Markup

WIDTH, LABEL_W, RIGHT_PAD, ROW_H, TOP, BOTTOM = 560, 130, 24, 28, 14, 34
COLORS = {"A": "#71717a", "B": "#f59e0b", "D": "#18181b", "R": "#f59e0b"}


def _nice_step(span, n=4):
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def _ticks(lo, hi):
    step = _nice_step(hi - lo)
    first = math.ceil(lo / step - 1e-9) * step
    out, t = [], first
    while t <= hi + 1e-9:
        out.append(0.0 if abs(t) < step / 1e6 else t)
        t += step
    return out


def _svg(title, rows, lo, hi, zero_line, fmt, direction=None):
    """rows: (label, estimate, ci_lower, ci_upper, color key); None values are skipped.
    ``direction``: (left text, right text) printed under the axis."""
    plot_w = WIDTH - LABEL_W - RIGHT_PAD
    plot_bottom = TOP + ROW_H * len(rows)
    height = plot_bottom + BOTTOM + (20 if direction else 0)
    x = lambda v: LABEL_W + (v - lo) / (hi - lo) * plot_w  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {WIDTH} {height}" role="img" '
           f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg">',
           f"<title>{escape(title)}</title>"]
    for t in _ticks(lo, hi):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{TOP - 6}" y2="{plot_bottom + 4}" '
                   f'stroke="#e5e7eb"/>')
        out.append(f'<text x="{x(t):.1f}" y="{plot_bottom + 20}" text-anchor="middle" '
                   f'font-size="12" fill="#6b7280">{fmt(t)}</text>')
    if zero_line and lo < 0 < hi:
        out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{TOP - 6}" y2="{plot_bottom + 4}" '
                   f'stroke="#18181b" stroke-dasharray="4 3"/>')
    for i, (label, est, ci_lo, ci_hi, color) in enumerate(rows):
        y = TOP + ROW_H * i + ROW_H / 2
        c = COLORS[color]
        out.append(f'<text x="{LABEL_W - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="13" '
                   f'fill="#374151">{escape(label)}</text>')
        if ci_lo is not None and ci_hi is not None:
            out.append(f'<line x1="{x(ci_lo):.1f}" x2="{x(ci_hi):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                       f'stroke="{c}" stroke-width="3" stroke-linecap="round"/>')
        if est is not None:
            out.append(f'<circle cx="{x(est):.1f}" cy="{y:.1f}" r="5" fill="{c}" stroke="#fff" '
                       f'stroke-width="1.5"/>')
        else:
            out.append(f'<text x="{LABEL_W + 4}" y="{y + 4:.1f}" font-size="11" fill="#b42318">'
                       "not computable</text>")
    if direction:
        y = plot_bottom + 44
        out.append(f'<text x="{LABEL_W}" y="{y}" font-size="12" fill="#6b7280">← {escape(direction[0])}</text>')
        out.append(f'<text x="{WIDTH - RIGHT_PAD}" y="{y}" text-anchor="end" font-size="12" '
                   f'fill="#6b7280">{escape(direction[1])} →</text>')
    out.append("</svg>")
    return "".join(out)


def _rate_axis_top(values):
    top = max(_finite(values) + [0.001]) * 1.15
    return min(1.0, math.ceil(top / _nice_step(top)) * _nice_step(top))


def _finite(values):
    return [v for v in values if v is not None and math.isfinite(v)]


def charts(record):
    """The charts for one record, as a list of (title, svg Markup)."""
    res = record["results"]
    if record["kind"] == "industrial":
        names = list(res)
        metric_rows = []
        for n in names:
            for key, tag in (("model_a", "A"), ("model_b", "B")):
                r = res[n][key]
                metric_rows.append((f"{n.upper() if n == 'f1' else n.capitalize()} · {tag}",
                                    r["estimate"], r["ci_lower"], r["ci_upper"], tag))
        diff_rows = [(n.upper() if n == "f1" else n.capitalize(), res[n]["diff"]["estimate"],
                      res[n]["diff"]["ci_lower"], res[n]["diff"]["ci_upper"], "D") for n in names]
        span = max(_finite(v for _, *vals, _ in diff_rows for v in vals) + [0.0], key=abs)
        span = max(abs(span), 0.05) * 1.1
        span = math.ceil(span / _nice_step(span, 3)) * _nice_step(span, 3)
        return [
            ("Model A (grey) and model B (amber), 95% CI",
             Markup(_svg("Metrics of model A and model B with 95% confidence intervals",
                         metric_rows, 0.0, 1.0, False, lambda t: f"{t:.2f}"))),
            ("Difference B − A, 95% CI (dashed line = no difference)",
             Markup(_svg("Difference B minus A with 95% confidence intervals",
                         diff_rows, -span, span, True, lambda t: "0" if t == 0 else f"{t:+.2g}",
                         direction=("model A higher", "model B higher")))),
        ]
    # One chart per rate, each on its own axis: FMR is often 100x smaller than
    # FNMR, and on a shared axis its interval would shrink to a dot at 0.
    out = []
    for n, r in res.items():
        row = [(n, r["estimate"], r["ci_lower"], r["ci_upper"], "R")]
        top = _rate_axis_top([r["estimate"], r["ci_lower"], r["ci_upper"]])
        out.append((f"{n}, 95% CI (axis 0 to {top:g})",
                    Markup(_svg(f"{n} with 95% confidence interval", row, 0.0, top, False,
                                lambda t: f"{t:.3g}" if t else "0"))))
    return out


# --- infer.web's bootstrap distribution chart (DistributionChart.tsx) ---------------

H_W, H_H = 600, 350
H_PAD = {"top": 40, "right": 40, "bottom": 50, "left": 40}


def shared_range(*hists):
    """One x range for several histograms (model A and B of a metric), widened to
    round tick values, so the charts can be compared by eye. None if no histogram."""
    hs = [h for h in hists if h]
    if not hs:
        return None
    lo, hi = min(h["bins"][0] for h in hs), max(h["bins"][-1] for h in hs)
    if hi - lo <= 0:
        lo, hi = lo - 0.01, hi + 0.01
    step = _nice_step(hi - lo, 8)  # fine rounding: little empty axis
    return (math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step)


def histogram(hist, result, label, x_range=None):
    """infer.web's histogram: amber bars, solid estimate line, dashed CI lines,
    a double arrow between the bounds, and hover text (SVG titles).

    ``x_range`` puts several histograms on the same axis (see ``shared_range``)."""
    if hist is None:
        return None
    uid = "h" + hashlib.sha1(label.encode("utf-8")).hexdigest()[:10]  # same on screen and report
    bins, counts = hist["bins"], hist["counts"]
    pad = H_PAD
    gw, gh = H_W - pad["left"] - pad["right"], H_H - pad["top"] - pad["bottom"]
    min_x, max_x = bins[0], bins[-1]
    if len(counts) == 1:  # every resample gave the same value: one narrow bar in a wider axis
        centre, half = (min_x + max_x) / 2, (max_x - min_x) / 2
        bins = [centre - half / 10, centre + half / 10]
        min_x, max_x = centre - half, centre + half
    if x_range is not None:
        min_x, max_x = x_range
    range_x = (max_x - min_x) or 1.0
    max_c = max(counts) or 1
    gx = lambda v: pad["left"] + (v - min_x) / range_x * gw  # noqa: E731
    gy = lambda c: H_H - pad["bottom"] - c / max_c * gh  # noqa: E731
    f4 = lambda v: f"{v:.4f}"  # noqa: E731
    o = [f'<svg class="hist" viewBox="0 0 {H_W} {H_H}" xmlns="http://www.w3.org/2000/svg" '
         f'role="img" aria-label="Bootstrap distribution of {escape(label)}">',
         f'<defs><marker id="{uid}l" markerWidth="8" markerHeight="8" refX="1" refY="4" orient="auto">'
         f'<path d="M8,0 L0,4 L8,8" fill="none" stroke="#d97706"/></marker>'
         f'<marker id="{uid}r" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         f'<path d="M0,0 L8,4 L0,8" fill="none" stroke="#d97706"/></marker></defs>']
    for p in (0, 0.25, 0.5, 0.75, 1):
        y = gy(p * max_c)
        o.append(f'<line x1="{pad["left"]}" y1="{y:.1f}" x2="{H_W - pad["right"]}" y2="{y:.1f}" stroke="#e4e4e7"/>')
    ticks = _ticks(min_x, max_x) if x_range is not None else (min_x, (min_x + max_x) / 2, max_x)
    tick_text = (lambda v: f"{v:.2f}".replace("-0.00", "0.00")) if x_range is not None else f4
    for v in ticks:
        o.append(f'<text x="{gx(v):.1f}" y="{H_H - 15}" text-anchor="middle" font-size="18" fill="#71717a">{tick_text(v)}</text>')
    total = sum(counts)
    for i, c in enumerate(counts):
        x1, x2 = gx(bins[i]), gx(bins[i + 1])
        w = max(0.0, (x2 - x1) - (1 if x2 - x1 > 4 else 0))
        o.append(f'<rect class="bar" x="{x1:.2f}" y="{gy(c):.2f}" width="{w:.2f}" height="{H_H - pad["bottom"] - gy(c):.2f}" rx="1">'
                 f'<title>Range {f4(bins[i])} – {f4(bins[i + 1])}: {c} of {total} resamples</title></rect>')

    def vline(v, title, dashed):
        if v is None or not (min_x <= v <= max_x):
            return
        x = gx(v)
        dash = ' stroke-dasharray="4,4"' if dashed else ""
        o.append(f'<g class="mark"><rect x="{x - 5:.1f}" y="{pad["top"]}" width="10" height="{gh}" fill="transparent"/>'
                 f'<line x1="{x:.1f}" y1="{H_H - pad["bottom"]}" x2="{x:.1f}" y2="{pad["top"]}" stroke="#d97706" stroke-width="2"{dash}/>'
                 f"<title>{title}</title></g>")

    lo, hi, est = result["ci_lower"], result["ci_upper"], result["estimate"]
    if lo is not None and hi is not None and min_x <= lo <= max_x and min_x <= hi <= max_x:
        y = H_H - pad["bottom"] + 10
        o.append(f'<line x1="{gx(lo):.1f}" y1="{y}" x2="{gx(hi):.1f}" y2="{y}" stroke="#d97706" stroke-width="2" '
                 f'marker-start="url(#{uid}l)" marker-end="url(#{uid}r)" opacity="0.5"/>')
    vline(lo, f"Lower bound · LCB: {result['display']['ci_lower']}", True)
    vline(hi, f"Upper bound · UCB: {result['display']['ci_upper']}", True)
    vline(est, f"Estimated metric · {result['display']['estimate']}", False)
    o.append("</svg>")
    return Markup(
        '<div class="hist-card"><span class="hist-pill">Bootstrap distribution</span>'
        f'<div class="hist-title">{escape(label)}</div>' + "".join(o) +
        f'<div class="hist-legend">Estimate {escape(result["display"]["estimate"])} (solid) · 95% CI '
        f'[{escape(result["display"]["ci_lower"])}, {escape(result["display"]["ci_upper"])}] (dashed) · '
        f'{hist["n_valid"]} valid resamples</div></div>')
