import hashlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")  # reproduce.py importa torch; sem requirements-dl.txt o teste é pulado

from rsna_baseline import reproduce as R
from rsna_baseline.holdout import METRICS, youden_threshold


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = {k: np.clip(y * 0.3 + rng.normal(0.4, 0.2, n), 0, 1) for k in (42, 43)}
    return y, s


def test_evaluate_seeds_uses_validation_threshold():
    y_va, s_va = _data(seed=1)
    y_te, s_te = _data(seed=2)
    per_seed, thr, pred = R.evaluate_seeds(y_va, s_va, y_te, s_te)
    assert list(per_seed.seed) == [42, 43]
    for k in (42, 43):
        assert thr[k] == youden_threshold(y_va, s_va[k])
        assert (pred[k] == (s_te[k] >= thr[k])).all()
    assert set(METRICS) <= set(per_seed.columns)


def test_bootstrap_summary_is_paired_with_same_seed():
    y, s = _data()
    groups = np.repeat(np.arange(100), 2)
    per_seed, _, pred = R.evaluate_seeds(y, s, y, s)
    a = R.bootstrap_summary(y, s, pred, groups, per_seed, n_boot=50)[1]
    b = R.bootstrap_summary(y, s, pred, groups, per_seed, n_boot=50)[1]
    pd.testing.assert_frame_equal(a, b)


def test_paired_differences_zero_against_itself():
    y, s = _data()
    per_seed, _, pred = R.evaluate_seeds(y, s, y, s)
    _, boot = R.bootstrap_summary(y, s, pred, None, per_seed, n_boot=30)
    d = R.paired_differences({"a": boot, "b": boot}, [("a", "b")])
    assert (d.dif_media == 0).all() and (d.p_bootstrap == 1).all()


def test_compare_summary_flags_tolerance():
    ref = pd.DataFrame({"config": "m", "metric": ["auc_roc", "f1"], "mean": [0.8, 0.6],
                        "ci95_low": [0.7, 0.5], "ci95_high": [0.9, 0.7]})
    new = ref.copy()
    new.loc[0, "mean"] += 0.001
    new.loc[1, "ci95_high"] += 0.05
    c = R.compare_summary(new, ref)
    assert c.ok.tolist() == [True, False]


def test_predictions_from_csv_orders_rows(tmp_path):
    p = tmp_path / "pred.csv"
    pd.DataFrame({"patientId": ["b", "a", "b", "a"], "group": ["01", "02", "01", "02"], "class": "x",
                  "seed": [42, 42, 43, 43], "y_true": [1, 0, 1, 0], "y_score": [.9, .1, .8, .2],
                  "y_pred": [1, 0, 1, 0]}).to_csv(p, index=False)
    base, s, pr = R.predictions_from_csv(p, ["a", "b"])
    assert base.patientId.tolist() == ["a", "b"] and base.group.tolist() == ["02", "01"]
    assert s[43].tolist() == [.2, .8] and pr[42].tolist() == [0, 1]


def test_check_sha256(tmp_path):
    (tmp_path / "d").mkdir()
    f = tmp_path / "d" / "w.pt"
    f.write_bytes(b"abc")
    (tmp_path / "SUMS").write_text(f"{hashlib.sha256(b'abc').hexdigest()}  d/w.pt\n{'0' * 64}  d/w.pt\n")
    assert R.check_sha256(tmp_path / "SUMS").ok.tolist() == [True, False]


def test_fmt_ci_matches_docs_format():
    assert R.fmt_ci({"mean": 0.8918, "ci95_low": 0.8786, "ci95_high": 0.9028}) == "0,892 [0,879–0,903]"


def test_cached_scores_roundtrip(tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"pesos")
    calls = []

    def compute():
        calls.append(1)
        return np.array([0.1, 0.2]), np.array([0.3])

    v, t, o = R.cached_scores(w, compute, (), tmp_path / "c", ids_hash="h")
    assert o == "inferência" and len(calls) == 1
    v2, t2, o2 = R.cached_scores(w, compute, (tmp_path / "c",), None, ids_hash="h")
    assert o2.startswith("cache") and len(calls) == 1 and (v2 == v).all() and (t2 == t).all()
    _, _, o3 = R.cached_scores(w, compute, (tmp_path / "c",), None, ids_hash="outra ordem")
    assert o3 == "inferência" and len(calls) == 2
