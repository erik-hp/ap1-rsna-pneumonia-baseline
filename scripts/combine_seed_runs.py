"""Junta sementes de uma mesma configuração que rodaram em kernels separados.

Concatena metrics_by_seed.csv, predictions_test.csv e runs.json de cada pasta e
recalcula o bootstrap pareado (holdout.paired_bootstrap, seed 42, grupo
nih_patient_id) sobre todas as sementes, exatamente como o run_finetune.py faria
se as sementes tivessem rodado juntas. Exige a mesma LR em todas as pastas.

Uso:
  python scripts/combine_seed_runs.py --run <dir seed 42> --run <dir seeds 43,44> \
    --out results/ap2_ablation/selecao_lr/cosine_1e-5_3sementes
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from rsna_baseline.holdout import paired_bootstrap, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args()
    runs = [Path(r) for r in args.run]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mdf = pd.concat([pd.read_csv(r / "metrics_by_seed.csv") for r in runs], ignore_index=True)
    if mdf["lr"].nunique() != 1 or mdf["config"].nunique() != 1 or mdf["seed"].duplicated().any():
        raise ValueError("pastas com LR/config diferentes ou sementes repetidas")
    pred = pd.concat([pd.read_csv(r / "predictions_test.csv", dtype={"patientId": str}) for r in runs],
                     ignore_index=True)
    seeds = sorted(mdf["seed"])
    ref = pred[pred.seed == seeds[0]].reset_index(drop=True)
    scores, preds = [], []
    for s in seeds:
        p = pred[pred.seed == s].reset_index(drop=True)
        if not (p["patientId"].to_numpy() == ref["patientId"].to_numpy()).all():
            raise ValueError("ordem do teste diferente entre sementes")
        scores.append(p["y_score"].to_numpy())
        preds.append(p["y_pred"].to_numpy())
    boot = paired_bootstrap(ref["y_true"].to_numpy(), scores, preds, n_boot=args.n_boot, seed=args.boot_seed,
                            groups=ref["group"].to_numpy())
    config = mdf["config"].iloc[0]
    boot.insert(0, "config", config)
    mdf.sort_values("seed").to_csv(out / "metrics_by_seed.csv", index=False)
    pred.sort_values(["seed"], kind="stable").to_csv(out / "predictions_test.csv", index=False)
    boot.to_csv(out / "bootstrap_test.csv", index=False)
    all_runs = sum((json.loads((r / "runs.json").read_text()) for r in runs), [])
    (out / "runs.json").write_text(json.dumps(sorted(all_runs, key=lambda r: r["seed"]), indent=2))
    grids = [r / "grid.json" for r in runs if (r / "grid.json").exists()]
    if grids:
        shutil.copy(grids[0], out / "grid.json")  # grade da 1ª pasta (semente que escolheu a LR)
    row = summarize(mdf, boot)
    row.insert(0, "config", config)
    row["lr"] = mdf["lr"].iloc[0]
    row["n_seeds"] = len(seeds)
    row.to_csv(out / "summary.csv", index=False)
    print(row.to_string(index=False))


if __name__ == "__main__":
    main()
