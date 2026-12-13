import json
from pathlib import Path

from infer_ci.cli import main


def test_cli_eval_compare_groups_config_report_json(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("task: classification\nconfidence_level: 0.95\n", encoding="utf-8")

    csv_path = tmp_path / "predictions.csv"
    csv_path.write_text(
        "person_id,label,pred_a,pred_b\n"
        "1,0,0,0\n"
        "1,1,1,1\n"
        "2,1,1,0\n"
        "2,0,0,0\n"
        "3,1,1,1\n"
        "3,1,0,1\n",
        encoding="utf-8",
    )

    out_html = tmp_path / "out.html"
    out_json = tmp_path / "out.json"

    rc = main(
        [
            "eval",
            str(csv_path),
            "--y-true",
            "label",
            "--metric",
            "f1",
            "--compare",
            "pred_a",
            "pred_b",
            "--groups",
            "person_id",
            "--config",
            str(cfg_path),
            "--report",
            str(out_html),
            "--json",
            str(out_json),
        ]
    )

    assert rc == 0
    assert out_html.exists()
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "pred_a" in data["results"]
    assert "pred_b" in data["results"]
    assert "groups" in data["results"]["pred_a"]
    assert "<table" in out_html.read_text(encoding="utf-8")
