import pandas as pd
from infer_ci import CIResult, report


def test_report_binary_and_exports():
    y_true = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 0, 1, 0, 1, 1, 1, 0]

    res = report(y_true, y_pred, task="binary", metrics=["accuracy", "precision", "recall"])
    assert isinstance(res, list)
    assert len(res) == 3
    assert all(isinstance(item, CIResult) for item in res)
    assert all(item.lower <= item.estimate <= item.upper for item in res)
    assert all(item.method for item in res)

    df = res.to_dataframe()
    md = res.to_markdown()
    html = res.to_html()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert "|" in md
    assert "<table" in html


def test_report_multiclass_and_regression():
    y_true_mc = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    y_pred_mc = [0, 1, 1, 0, 1, 2, 0, 2, 2]
    res_mc = report(y_true_mc, y_pred_mc, task="multiclass")
    assert len(res_mc) >= 1
    assert isinstance(res_mc[0], CIResult)

    y_true_reg = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y_pred_reg = [1.1, 1.9, 3.2, 3.8, 5.1, 5.9]
    res_reg = report(y_true_reg, y_pred_reg, task="regression", metrics=["mae", "rmse"])
    assert len(res_reg) == 2
    assert all(isinstance(item, CIResult) for item in res_reg)
