import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from rsna_baseline.dl_data import CachedXrayDataset
from rsna_baseline.linear_probe import ProbeConfig, create_backbone, extract_features, run_probe
from rsna_baseline.splits import check_split


def test_published_split_groups_real_patients():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "splits" / "rsna_patient_split_seed42.csv"
    split = pd.read_csv(path)
    check_split(split)
    assert split.groupby("nih_patient_id")["split"].nunique().max() == 1


def test_dataset_three_channels_normalized_no_flip():
    imgs = np.zeros((2, 32, 32), dtype=np.uint8)
    imgs[0, :, :16] = 255  # metade esquerda clara
    ds = CachedXrayDataset(imgs, np.array([0, 1]), np.array([1, 0]), (.5, .5, .5), (.5, .5, .5))
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and torch.allclose(x[0], x[2])
    assert x[0, 0, 0] == 1.0 and x[0, 0, -1] == -1.0  # orientação preservada


@pytest.mark.parametrize("name,dim", [("resnet50_in1k", 2048), ("dinov2_vitb14", 1536)])
def test_feature_extraction_shapes(name, dim):
    model, mean, std = create_backbone(name, pretrained=False)
    assert all(not p.requires_grad for p in model.parameters())
    imgs = np.random.default_rng(0).integers(0, 255, (3, 224, 224), dtype=np.uint8)
    ds = CachedXrayDataset(imgs, np.arange(3), np.zeros(3), mean, std)
    f, info = extract_features(model, ds, batch_size=2, num_workers=0)
    assert f.shape == (3, dim) and np.isfinite(f).all()


def test_probe_learns_separable_signal_and_uses_val_only():
    rng = np.random.default_rng(0)
    def make(n):
        y = (rng.random(n) < .25).astype(int)
        X = rng.normal(size=(n, 20)); X[:, 0] += 2 * y
        return X, y
    Xtr, ytr = make(600); Xva, yva = make(200); Xte, yte = make(200)
    res = run_probe(Xtr, ytr, Xva, yva, Xte, ProbeConfig(seeds=(1, 2), max_epochs=60, batch_size=64, weight_decays=(0, 1e-2)))
    assert len(res) == 2
    from sklearn.metrics import roc_auc_score
    assert all(roc_auc_score(yte, r["test_score"]) > .8 for r in res)
    assert all(0 <= r["threshold"] <= 1 for r in res)


def test_cluster_bootstrap_is_wider_when_groups_duplicate_images():
    from sklearn.metrics import roc_auc_score
    from rsna_baseline.linear_probe import bootstrap_ci
    rng = np.random.default_rng(0)
    y = (rng.random(60) < .4).astype(int)
    s = y * .3 + rng.random(60)
    y5, s5, g5 = np.repeat(y, 5), np.repeat(s, 5), np.repeat(np.arange(60), 5)
    _, lo_row, hi_row = bootstrap_ci(y5, s5, roc_auc_score, n_boot=500)
    _, lo_grp, hi_grp = bootstrap_ci(y5, s5, roc_auc_score, groups=g5, n_boot=500)
    assert (hi_grp - lo_grp) > 1.5 * (hi_row - lo_row)
