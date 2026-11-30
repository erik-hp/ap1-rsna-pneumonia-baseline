"""Atalho por incidência (AP x PA), à luz de Zech et al. (2018) e DeGrave et al. (2021).

A incidência AP (leito, pacientes mais graves) tem prevalência de pneumonia
muito maior que a PA. Se o modelo só reconhecesse a incidência, a AUC global
seria alta e a AUC dentro de cada incidência cairia para perto de 0,5. Aqui:
AUC global, AUC dentro de AP e de PA (média das 3 sementes) e a AUC de um
"classificador" que usa só a incidência. IC 95% por bootstrap de pacientes NIH.

  python scripts/shortcut_view.py --manifest image_manifest.csv --out results/ap2_explain/auc_por_vista.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CONFIGS = {
    "resnet50_ft": "results/ap2_finetune/resnet50_in1k_ft_cosine_llrd_main",
    "xrv_ft": "results/ap2_finetune/xrv_densenet121_chex_ft_cosine_llrd_main",
    "dinov2_ft": "results/ap2_finetune/dinov2_vitb14_ft_cosine_llrd_main",
    "dinov2_frozen": "results/ap2_linear_probe/dinov2_vitb14",
    "resnet50_frozen": "results/ap2_linear_probe/resnet50_in1k",
}


def boot_auc(y, s, g, n_boot=2000, seed=42):
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="image_manifest.csv (ViewPosition por patientId)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, usecols=["patientId", "ViewPosition"])
    rows = []
    for key, path in CONFIGS.items():
        p = pd.read_csv(f"{path}/predictions_test.csv")
        p = p.groupby(["patientId", "group", "y_true"], as_index=False).y_score.mean().merge(man, on="patientId")
        strata = [("todos", p), *[(v, g) for v, g in p.groupby("ViewPosition")]]
        for name, g in strata:
            y, s, gr = g.y_true.to_numpy(), g.y_score.to_numpy(), g.group.astype(str).to_numpy()
            lo, hi = boot_auc(y, s, gr, a.n_boot)
            rows.append({"model": key, "stratum": name, "n_images": len(g), "prevalence": y.mean(),
                         "auc_mean_of_seeds_score": roc_auc_score(y, s), "ci95_low": lo, "ci95_high": hi})
    y, s, gr = p.y_true.to_numpy(), (p.ViewPosition == "AP").astype(float).to_numpy(), p.group.astype(str).to_numpy()
    lo, hi = boot_auc(y, s, gr, a.n_boot)
    rows.append({"model": "so_incidencia_AP", "stratum": "todos", "n_images": len(p), "prevalence": y.mean(),
                 "auc_mean_of_seeds_score": roc_auc_score(y, s), "ci95_low": lo, "ci95_high": hi})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
