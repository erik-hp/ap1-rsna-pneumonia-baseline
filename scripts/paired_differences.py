"""Diferenças pareadas entre modelos a partir dos bootstrap_test.csv.

Todos os bootstrap_test.csv da AP2 (baselines, linear probe, ajuste fino) usam
holdout.paired_bootstrap com seed 42 e grupo nih_patient_id sobre o mesmo
teste, então a linha i de cada arquivo é a mesma reamostragem de pacientes.
A diferença linha a linha dá o IC 95% pareado da diferença.
p_bootstrap = 2 * min(P(dif <= 0), P(dif >= 0)), bilateral.

Uso:
  python scripts/paired_differences.py --model rf=results/.../bootstrap_test_rf.csv \
    --model resnet_ft=.../bootstrap_test.csv --pair resnet_ft-rf --out diffs.csv
"""
import argparse

import numpy as np
import pandas as pd

METRICS = ["auc_roc", "auc_pr", "balanced_accuracy", "f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="nome=caminho")
    ap.add_argument("--pair", action="append", required=True, help="a-b (a menos b)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    boots = {}
    for m in args.model:
        name, path = m.split("=", 1)
        boots[name] = pd.read_csv(path)
    rows = []
    for pair in args.pair:
        a, b = pair.split("-")
        A, B = boots[a], boots[b]
        if len(A) != len(B):
            raise ValueError(f"{a} e {b} têm {len(A)} e {len(B)} reamostragens: não pareados")
        for m in METRICS:
            d = A[m].to_numpy() - B[m].to_numpy()
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"comparacao": pair, "metrica": m, "dif_media": round(float(d.mean()), 4),
                         "ic_low": round(float(np.quantile(d, .025)), 4),
                         "ic_high": round(float(np.quantile(d, .975)), 4), "p_bootstrap": round(min(p, 1.0), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
