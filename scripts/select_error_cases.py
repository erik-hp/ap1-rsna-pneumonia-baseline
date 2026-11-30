"""Pré-registro dos casos de erro típicos (regra em stats.select_typical_errors).

Usa só predictions_test.csv do DINOv2 FT, semente 42 (o mesmo modelo e semente
dos mapas da Seção 6), e os metadados do teste. Roda e é commitado ANTES de
qualquer mapa desses casos ser calculado.

  python scripts/select_error_cases.py --out results/ap2_stats/casos_erro_tipicos.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from rsna_baseline.stats import select_typical_errors

ROOT = Path(__file__).resolve().parents[1]
PRED = str(ROOT) + "/results/ap2_finetune/dinov2_vitb14_ft_cosine_llrd_main/predictions_test.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(ROOT / "results") + "/ap2_stats/test_metadata.csv")
    ap.add_argument("--out", default=str(ROOT / "results") + "/ap2_stats/casos_erro_tipicos.csv")
    a = ap.parse_args()
    meta = pd.read_csv(a.meta, dtype={"group": str, "n_boxes_cat": str})
    p = pd.read_csv(PRED)
    p = p[p.seed == 42].set_index("patientId").loc[meta.patientId]
    sel = select_typical_errors(meta, p.y_score.to_numpy(), p.y_pred.to_numpy())
    sel.to_csv(a.out, index=False)
    print(sel.to_string())


if __name__ == "__main__":
    main()
