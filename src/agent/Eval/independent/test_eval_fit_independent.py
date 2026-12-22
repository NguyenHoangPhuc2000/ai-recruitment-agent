import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_fit_independent as E  # noqa: E402

DF = E.load_benchmark()
GOLD, JD = DF.gold.to_numpy(), DF.jd.to_numpy()


def test_benchmark_shape():
    assert len(DF) == 1759 and DF.jd.nunique() == 71


def test_perfect():
    s = E.score(GOLD, GOLD.copy(), JD)
    assert s["accuracy"] == 1 and s["macro_f1"] == 1 and s["kappa"] == pytest.approx(1)
    assert s["ranking"]["ndcg@5"] == pytest.approx(1) and s["ranking"]["ndcg@10"] == pytest.approx(1)


def test_all_no_fit():
    s = E.classification(GOLD, np.zeros_like(GOLD))
    assert s["accuracy"] == pytest.approx((GOLD == 0).mean())
    assert s["kappa"] == pytest.approx(0)


def test_all_invalid():
    s = E.classification(GOLD, np.full_like(GOLD, E.INVALID))
    assert s["accuracy"] == 0 and s["invalid_rate"] == 1 and s["macro_f1"] == 0
    assert np.array(s["confusion"]["matrix"])[:, 3].sum() == len(GOLD)


def test_ndcg_by_hand():
    # One JD, gold [Good, No, Potential] -> gains [3, 0, 1]; predictions rank them in that order (no ties).
    # DCG@5  = 3/log2(2) + 0/log2(3) + 1/log2(4) = 3 + 0 + 0.5 = 3.5
    # IDCG@5 = 3/log2(2) + 1/log2(3) + 0         = 3 + 0.63093 = 3.63093
    # nDCG@5 = 3.5 / 3.63093 = 0.96394.  P@5 (>=Potential) = 2/3, strict = 1/3 (3 CVs only).
    r = E.ranking(np.array([2, 0, 1]), np.array([2, 1, 0]), np.zeros(3, int))
    assert r["ndcg@5"] == pytest.approx(3.5 / (3 + 1 / np.log2(3)))
    assert r["p@5"] == pytest.approx(2 / 3) and r["p@5_strict"] == pytest.approx(1 / 3)


def test_invalid_ranks_last_and_jd_skipped():
    # JD 0: invalid prediction on the only relevant CV -> ranked last. JD 1: no relevant CV -> skipped for nDCG.
    r = E.ranking(np.array([1, 0, 0, 0]), np.array([-1, 0, 0, 0]), np.array([0, 0, 1, 1]))
    assert r["n_jd_ndcg"] == 1 and r["ndcg@5"] == pytest.approx(1 / np.log2(3))


def test_parse():
    assert E.parse_label('{"fit": "Good Fit"}') == 2
    assert E.parse_label('Sure: {"fit": " potential fit "}') == 1
    assert E.parse_label('{"fit": "Maybe"}') == E.INVALID
    assert E.parse_label("not json") == E.INVALID
    assert E.parse_label("") == E.INVALID


def test_cli_end_to_end(tmp_path):
    # Synthetic predictions: gold label, but every 10th pair is invalid; first 100 pairs missing.
    p = tmp_path / "predictions.jsonl"
    rows = []
    for i, r in enumerate(DF.itertuples()):
        if i < 100:
            continue
        raw = "garbage" if i % 10 == 0 else json.dumps({"fit": r.label})
        rows.append(json.dumps({"key": r.key, "raw": raw, "latency_s": 0.1}))
    p.write_text("\n".join(rows), encoding="utf-8")
    s = E.main(["--predictions", str(p)])
    n = len(DF) - 100
    n_bad = sum(1 for i in range(100, len(DF)) if i % 10 == 0)
    assert s["n"] == n and s["n_missing"] == 100
    assert s["accuracy"] == pytest.approx(1 - n_bad / n) and s["invalid_rate"] == pytest.approx(n_bad / n)
    assert (tmp_path / "summary.json").exists()
