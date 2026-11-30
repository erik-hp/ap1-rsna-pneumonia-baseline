import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from rsna_baseline import stats as S


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    a = y * 1.0 + rng.normal(0, 1, n)
    b = y * 0.6 + rng.normal(0, 1, n) + 0.3 * a
    return y, a, b


def test_placements_auc_matches_sklearn_with_ties():
    y, a, _ = _data()
    a = np.round(a, 1)  # força empates
    auc, v10, v01 = S.placements(y, a)
    assert auc == pytest.approx(roc_auc_score(y, a))
    assert v01.mean() == pytest.approx(auc)


def test_delong_known_variance_bruteforce():
    y, a, _ = _data(120, 1)
    aucs, cov = S.auc_covariance(y, [a])
    pos, neg = a[y == 1], a[y == 0]
    psi = (pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])
    v10, v01 = psi.mean(1), psi.mean(0)
    var = v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)
    assert cov[0, 0] == pytest.approx(var)


def test_clustered_reduces_to_delong_with_singleton_groups():
    y, a, b = _data()
    _, c_iid = S.auc_covariance(y, [a, b], None)
    _, c_cl = S.auc_covariance(y, [a, b], np.arange(len(y)))
    np.testing.assert_allclose(c_cl, c_iid, rtol=1e-10)


def test_clustered_variance_grows_with_duplicated_patients():
    y, a, b = _data(300, 2)
    # cada paciente aparece 3 vezes com a mesma imagem: DeLong comum subestima a variância
    Y, A, B = np.tile(y, 3), np.tile(a, 3), np.tile(b, 3)
    g = np.tile(np.arange(300), 3)
    iid = S.delong_test(Y, A, B, None)
    cl = S.delong_test(Y, A, B, g)
    one = S.delong_test(y, a, b, None)
    assert cl["se"] == pytest.approx(one["se"], rel=0.02)
    assert iid["se"] < 0.65 * cl["se"]


def test_delong_identical_scores_p_one():
    y, a, _ = _data()
    r = S.delong_test(y, a, a)
    assert r["dif"] == 0 and r["p"] == 1.0


def test_holm():
    adj = S.holm([0.01, 0.04, 0.03, 0.5])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.5])


def test_age_band_invalid_and_edges():
    b = S.age_band([29, 30, 59, 60, 100, 151, -1])
    assert list(b[:5]) == ["<30", "30-44", "45-59", ">=60", ">=60"]
    assert pd.isna(b[5]) and pd.isna(b[6])


def test_box_features_union_area():
    lab = pd.DataFrame({"patientId": ["a", "a", "b", "c"], "x": [0, 0, 512, np.nan],
                        "y": [0, 0, 512, np.nan], "width": [512, 256, 512, np.nan],
                        "height": [512, 256, 512, np.nan], "Target": [1, 1, 1, 0]})
    f = S.box_features(lab).set_index("patientId")
    assert f.loc["a", "n_boxes"] == 2 and f.loc["a", "box_area_frac"] == pytest.approx(0.25)
    assert "c" not in f.index


def test_subgroup_table_overall_matches_auc():
    y, a, b = _data(200, 3)
    meta = pd.DataFrame({"y_true": y, "group": np.arange(200) // 2, "view": np.where(np.arange(200) % 2, "AP", "PA"),
                         "sex": "M", "age_band": "<30", "n_boxes_cat": np.where(y == 1, "1", None),
                         "box_area_cat": np.where(y == 1, "T1", None)})
    scores = {"a": a, "b": b}
    preds = {"a": [(a > 0.5).astype(int)], "b": [(b > 0.5).astype(int)]}
    tab, dif = S.subgroup_table(meta, scores, preds, n_boot=50, diffs=[("a", "b")])
    r = tab[(tab.variavel == "todos") & (tab.modelo == "a")].iloc[0]
    assert r.auc_roc == pytest.approx(roc_auc_score(y, a))
    assert r.auc_roc_low <= r.auc_roc <= r.auc_roc_high
    # estrato de caixa: positivos do estrato x todos os negativos
    rb = tab[(tab.variavel == "box_area_cat") & (tab.modelo == "a")].iloc[0]
    assert rb.n_neg == (y == 0).sum()
    assert set(dif.metrica) == {"auc_roc", "sensitivity", "specificity"}


def test_error_overlap_counts():
    y = np.array([1, 1, 0, 0])
    preds = {"m1": [np.array([0, 1, 1, 0])], "m2": [np.array([0, 0, 0, 0])]}
    ov = S.error_overlap(y, preds).set_index(["tipo", "n_modelos_errando"]).n_imagens
    assert ov[("FN", 2)] == 1 and ov[("FN", 1)] == 1 and ov[("FP", 1)] == 1 and ov[("FP", 0)] == 1
