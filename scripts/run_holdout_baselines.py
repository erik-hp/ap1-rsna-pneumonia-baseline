"""Retreina os baselines do TP1 no treino completo e avalia na partição fixa (AP2).

Protocolo:
1. Hiperparâmetros: GridSearchCV com StratifiedGroupKFold(3) por paciente NIH,
   somente no treino,
   selecionando por Average Precision (mesma métrica do TP1).
2. Limiar: Youden na validação (nunca no teste).
3. Teste: uma única inferência por semente; métricas + IC 95% por bootstrap
   em nível de paciente, pareado entre sementes e modelos.

Uso:
  python scripts/run_holdout_baselines.py \
    --features data/processed_full/features_all.csv \
    --split splits/rsna_patient_split_seed42.csv \
    --output-dir results/ap2_baselines
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from rsna_baseline.evaluation import classification_metrics
from rsna_baseline.holdout import (
    apply_threshold,
    attach_split,
    paired_bootstrap,
    summarize,
    youden_threshold,
)
from rsna_baseline.io import load_feature_table, parse_families
from rsna_baseline.modeling import build_model_specs, continuous_score

# Configurações do TP1 a retreinar. "trivial" = baseline obrigatório;
# "best_classical" = maior PR-AUC média no TP1 (HOG+LBP + Random Forest).
CONFIGS = {
    "dummy": ("HOG+LBP+GLCM", "dummy"),
    "hog_lbp_random_forest": ("HOG+LBP", "random_forest"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--output-dir", default="results/ap2_baselines")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--inner-splits", type=int, default=3)
    p.add_argument("--scoring", default="average_precision")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=1, help="Paralelismo do GridSearchCV (o RF já usa todos os núcleos).")
    return p.parse_args()


def family_columns(df: pd.DataFrame, combo: str) -> list[str]:
    base = parse_families("HOG=hog_,LBP=lbp_,GLCM=glcm_", df)
    cols: list[str] = []
    for name in combo.split("+"):
        cols.extend(c for c in base[name] if c not in cols)
    return cols


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    features = load_feature_table(args.features)
    split = pd.read_csv(args.split)
    if "nih_patient_id" not in split:
        raise ValueError("Partição sem nih_patient_id: gere-a com make_patient_split.py --mapping.")
    data, missing = attach_split(features, split)
    missing.to_csv(out / "patients_without_features.csv", index=False)

    counts = (
        data.groupby("split")
        .agg(patients=("nih_patient_id", "nunique"), images=("patientId", "size"), positives=("Target", "sum"))
        .reset_index()
    )
    counts.to_csv(out / "split_counts.csv", index=False)
    print(counts.to_string(index=False))
    print(f"Pacientes da partição sem features (excluídos): {len(missing)}")

    tr = data[data["split"] == "train"].reset_index(drop=True)
    va = data[data["split"] == "val"].reset_index(drop=True)
    te = data[data["split"] == "test"].reset_index(drop=True)

    per_seed_rows, preds_rows, best_params = [], [], {}
    summaries = []
    for cfg in configs:
        combo, model_name = CONFIGS[cfg]
        cols = family_columns(data, combo)
        test_scores, test_preds = [], []
        for seed in seeds:
            t0 = time.time()
            spec = build_model_specs(random_state=seed)[model_name]
            if spec.param_grid:
                search = GridSearchCV(
                    clone(spec.estimator),
                    spec.param_grid,
                    scoring=args.scoring,
                    cv=StratifiedGroupKFold(args.inner_splits, shuffle=True, random_state=seed),
                    n_jobs=args.jobs,
                    refit=True,
                )
                search.fit(tr[cols], tr["Target"], groups=tr["nih_patient_id"])
                model, params = search.best_estimator_, search.best_params_
            else:
                model, params = clone(spec.estimator).fit(tr[cols], tr["Target"]), {}
            best_params[f"{cfg}/seed{seed}"] = params

            s_val = continuous_score(model, va[cols])
            thr = youden_threshold(va["Target"], s_val)
            s_test = continuous_score(model, te[cols])
            p_val, p_test = apply_threshold(s_val, thr), apply_threshold(s_test, thr)

            for name, frame, s, pr in (("val", va, s_val, p_val), ("test", te, s_test, p_test)):
                m = classification_metrics(frame["Target"], s, pr)
                per_seed_rows.append({"config": cfg, "features": combo, "model": model_name, "seed": seed,
                                      "eval_set": name, "threshold": thr, **m})
                preds_rows.append(pd.DataFrame({"config": cfg, "seed": seed, "eval_set": name,
                                                "patientId": frame["patientId"],
                                                "nih_patient_id": frame["nih_patient_id"], "y_true": frame["Target"],
                                                "y_score": s, "y_pred": pr}))
            test_scores.append(np.asarray(s_test, dtype=float))
            test_preds.append(p_test)
            print(f"{cfg} seed={seed} thr={thr:.4f} params={params} ({time.time() - t0:.0f}s)")

        per_seed = pd.DataFrame(per_seed_rows)
        per_seed = per_seed[(per_seed["config"] == cfg) & (per_seed["eval_set"] == "test")]
        boot = paired_bootstrap(te["Target"], test_scores, test_preds, n_boot=args.n_boot, seed=args.boot_seed,
                                groups=te["nih_patient_id"])
        boot.insert(0, "config", cfg)
        boot.to_csv(out / f"bootstrap_test_{cfg}.csv", index=False)
        s = summarize(per_seed, boot)
        s.insert(0, "config", cfg)
        summaries.append(s)

    pd.DataFrame(per_seed_rows).to_csv(out / "metrics_per_seed.csv", index=False)
    pd.concat(preds_rows, ignore_index=True).to_csv(out / "predictions.csv", index=False, float_format="%.6g")
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / "summary_test.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))
    (out / "manifest.json").write_text(json.dumps({
        "features": Path(args.features).name,
        "split": Path(args.split).name,
        "configs": {c: CONFIGS[c] for c in configs},
        "seeds": seeds,
        "inner_cv": f"StratifiedGroupKFold({args.inner_splits}, shuffle=True, random_state=seed) no treino, grupo = nih_patient_id",
        "scoring": args.scoring,
        "threshold_rule": "Youden na validação",
        "bootstrap_unit": "paciente NIH (cluster bootstrap)",
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
