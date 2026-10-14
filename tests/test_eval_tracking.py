"""eval_tracking.flatten: dict kết quả eval -> metric MLflow (không cần cài mlflow)."""

from eval_tracking import flatten


def test_flatten_nested_rows_and_names():
    res = {"n": 20, "ok": True, "note": "bỏ", "none": None, "nan": float("nan"),
           "scores": {"all": {"ndcg@10": 0.64}},
           "table": [{"config": "whole", "p@5": 0.9, "Δ": "+0.01"}, {"p@5": 0.8}],
           "ci": (0.1, 0.2)}
    assert flatten(res) == {"n": 20.0, "ok": 1.0, "scores/all/ndcg_10": 0.64, "table/whole/p_5": 0.9,
                            "table/1/p_5": 0.8, "ci/0": 0.1, "ci/1": 0.2}
