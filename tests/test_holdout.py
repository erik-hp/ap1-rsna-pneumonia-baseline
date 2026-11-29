import numpy as np
import pandas as pd
import pytest

from rsna_baseline.holdout import apply_threshold, attach_split, paired_bootstrap, summarize, youden_threshold
from rsna_baseline.splits import check_split, make_patient_split


def _patients(n=400, seed=0):
    rng = np.random.default_rng(seed)
    cls = rng.choice(["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"], n, p=[.3, .48, .22])
    return pd.DataFrame({"patientId": [f"p{i:04d}" for i in range(n)],
                         "Target": (cls == "Lung Opacity").astype(int), "class": cls})


def test_split_is_disjoint_deterministic_and_proportional():
    pat = _patients()
    a = make_patient_split(pat)
    b = make_patient_split(pat.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    check_split(a)
    frac = a["split"].value_counts(normalize=True)
    assert abs(frac["test"] - .2) < .02 and abs(frac["val"] - .1) < .02


def test_attach_split_lists_missing_and_rejects_label_mismatch():
    split = make_patient_split(_patients(200))
    feats = split[["patientId", "Target"]].iloc[:-3].assign(hog_0=1.0)
    merged, missing = attach_split(feats, split)
    assert len(merged) == 197 and len(missing) == 3
    bad = feats.copy()
    bad.loc[0, "Target"] = 1 - bad.loc[0, "Target"]
    with pytest.raises(ValueError):
        attach_split(bad, split)


def test_youden_threshold_and_constant_score():
    y = np.array([0, 0, 1, 1])
    thr = youden_threshold(y, np.array([.1, .2, .8, .9]))
    assert apply_threshold([.1, .2, .8, .9], thr).tolist() == [0, 0, 1, 1]
    assert youden_threshold(y, np.full(4, .3)) == float("inf")
    assert apply_threshold(np.full(4, .3), float("inf")).sum() == 0


def test_paired_bootstrap_is_reproducible_and_summarized():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = y + rng.normal(0, 1, 200)
    p = (s > .5).astype(int)
    a = paired_bootstrap(y, [s], [p], n_boot=50, seed=1)
    b = paired_bootstrap(y, [s], [p], n_boot=50, seed=1)
    pd.testing.assert_frame_equal(a, b)
    per_seed = pd.DataFrame([dict(auc_roc=.8, auc_pr=.7, sensitivity=.6, specificity=.7, f1=.6, balanced_accuracy=.65)])
    summ = summarize(per_seed, a)
    assert (summ["ci95_low"] <= summ["ci95_high"]).all()


def test_split_groups_real_patients_and_cluster_bootstrap():
    pat = _patients(300)
    pat["nih_patient_id"] = [f"n{i // 3}" for i in range(300)]  # 3 imagens por paciente
    pat["nih_img_id"] = ""
    split = make_patient_split(pat)
    assert split.groupby("nih_patient_id")["split"].nunique().max() == 1
    y = split["Target"].to_numpy()
    s = y + np.random.default_rng(0).normal(0, 1, len(y))
    boot = paired_bootstrap(y, [s], [(s > .5).astype(int)], n_boot=20, seed=0, groups=split["nih_patient_id"])
    assert len(boot) == 20


def test_paired_bootstrap_pairs_by_patient_regardless_of_row_order():
    # baselines e probe ordenam o teste de formas diferentes; o IC só é pareado
    # se a mesma semente reamostrar os mesmos pacientes NIH.
    rng = np.random.default_rng(0)
    g = np.repeat([f"n{i}" for i in range(80)], 2)
    y = rng.integers(0, 2, len(g))
    s = y + rng.normal(0, 1, len(g))
    p = (s > .5).astype(int)
    perm = rng.permutation(len(g))
    a = paired_bootstrap(y, [s], [p], n_boot=30, seed=7, groups=g)
    b = paired_bootstrap(y[perm], [s[perm]], [p[perm]], n_boot=30, seed=7, groups=g[perm])
    pd.testing.assert_frame_equal(a, b)
