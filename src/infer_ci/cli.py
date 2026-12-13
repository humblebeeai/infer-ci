from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .report import report


def _load_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a top-level mapping/dictionary.")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="infer-ci", description="infer-ci CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate predictions from a CSV file")
    eval_parser.add_argument("csv_path", help="Path to input CSV file")
    eval_parser.add_argument("--y-true", required=True, dest="y_true", help="Ground truth column")
    eval_parser.add_argument("--pred", required=False, dest="pred", help="Prediction column")
    eval_parser.add_argument("--metric", required=False, dest="metric", help="Metric name (e.g. f1)")
    eval_parser.add_argument(
        "--compare",
        nargs="+",
        required=False,
        dest="compare",
        help="Prediction columns to compare (e.g. pred_a pred_b)",
    )
    eval_parser.add_argument(
        "--groups",
        required=False,
        dest="groups",
        help="Group column for grouped evaluation (e.g. person_id)",
    )
    eval_parser.add_argument(
        "--config",
        required=False,
        dest="config",
        help="Path to YAML config file (e.g. config.yaml)",
    )
    eval_parser.add_argument(
        "--report",
        required=False,
        dest="report_path",
        help="Output path for HTML report (e.g. out.html)",
    )
    eval_parser.add_argument(
        "--json",
        required=False,
        dest="json_path",
        help="Output path for JSON results (e.g. out.json)",
    )
    return parser


def _run_eval(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_config(args.config)
    df = pd.read_csv(args.csv_path)

    y_true = df[args.y_true].tolist()
    task = str(cfg.get("task", "classification"))
    confidence_level = float(cfg.get("confidence_level", 0.95))
    method = cfg.get("method")

    metric_arg = args.metric or cfg.get("metric")
    metrics = [metric_arg] if metric_arg else cfg.get("metrics")

    pred_cols: list[str]
    if args.compare:
        pred_cols = list(args.compare)
    elif args.pred:
        pred_cols = [args.pred]
    elif isinstance(cfg.get("pred"), str):
        pred_cols = [cfg["pred"]]
    elif isinstance(cfg.get("compare"), list):
        pred_cols = list(cfg["compare"])
    else:
        raise ValueError("Provide --pred, --compare, or specify 'pred'/'compare' in --config.")

    for col in pred_cols:
        if col not in df.columns:
            raise ValueError(f"Prediction column '{col}' not found in CSV.")
    if args.y_true not in df.columns:
        raise ValueError(f"Ground truth column '{args.y_true}' not found in CSV.")
    if args.groups and args.groups not in df.columns:
        raise ValueError(f"Group column '{args.groups}' not found in CSV.")

    payload: dict[str, Any] = {
        "csv": args.csv_path,
        "y_true": args.y_true,
        "results": {},
    }
    html_sections: list[str] = []

    for col in pred_cols:
        res_list = report(
            y_true=y_true,
            y_pred=df[col].tolist(),
            task=task,
            metrics=metrics,
            method=method,
            confidence_level=confidence_level,
        )
        col_entry: dict[str, Any] = {
            "overall": [item.to_dict() for item in res_list],
        }
        html_sections.append(f"<h3>{col} (overall)</h3>\n{res_list.to_html()}")

        if args.groups:
            group_entries: dict[str, list[dict[str, Any]]] = {}
            for group_val, group_df in df.groupby(args.groups, dropna=False):
                g_res = report(
                    y_true=group_df[args.y_true].tolist(),
                    y_pred=group_df[col].tolist(),
                    task=task,
                    metrics=metrics,
                    method=method,
                    confidence_level=confidence_level,
                )
                group_key = str(group_val)
                group_entries[group_key] = [item.to_dict() for item in g_res]
                html_sections.append(
                    f"<h4>{col} — {args.groups}={group_key}</h4>\n{g_res.to_html()}"
                )
            col_entry["groups"] = group_entries

        payload["results"][col] = col_entry

    if args.json_path:
        out_json = Path(args.json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.report_path:
        out_html = Path(args.report_path)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        html_doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>infer-ci report</title></head>"
            f"<body><h2>infer-ci Evaluation Report</h2>{''.join(html_sections)}</body></html>"
        )
        out_html.write_text(html_doc, encoding="utf-8")

    return payload


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "eval":
        payload = _run_eval(args)
        if not args.json_path:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
