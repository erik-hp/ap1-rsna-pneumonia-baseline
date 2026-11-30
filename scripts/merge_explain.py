"""Junta saídas de várias execuções de scripts/run_explain.py e refaz os resumos.

Usado porque o XRV foi refeito à parte (pesos com BN reparada, X13) e o IG com
base borrada (X14) rodou em modo só-IG. Regra: uma execução posterior substitui
as linhas (modelo, método) que ela contém; o resto vem das anteriores. Os casos
selecionados precisam ser idênticos em todas.

  python scripts/merge_explain.py --runs dirA dirB dirC --out results/ap2_explain
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_baseline import explain as X

BY_METHOD = ["localization.csv", "shortcut_border.csv", "randomization.csv", "ig_completeness.csv"]
BY_MODEL = ["fidelity.csv"]
NPZ = ["maps_cases.npz", "maps_positives.npz", "maps_randomization.npz"]
SHARED = {"prior_treino"}


def merge_csv(frames, keys):
    out = None
    for df in frames:
        if df is None or df.empty:
            continue
        if "method" in keys and "method" not in df:
            df = df.assign(method="ig")
        if out is None:
            out = df
            continue
        new = set(map(tuple, df[keys].drop_duplicates().to_numpy()))
        keep = ~out[keys].apply(tuple, axis=1).isin(new)
        out = pd.concat([out[keep], df], ignore_index=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sel = [pd.read_csv(r / "selected_cases.csv") for r in runs]
    for s in sel[1:]:
        assert s[["idx", "category", "patientId"]].equals(sel[0][["idx", "category", "patientId"]]), "casos diferentes"
    sel[0].to_csv(out / "selected_cases.csv", index=False)

    for name in BY_METHOD + BY_MODEL:
        frames = [pd.read_csv(r / name) if (r / name).exists() and (r / name).stat().st_size > 2 else None
                  for r in runs]
        keys = ["model"] if name in BY_MODEL else ["model", "method"]
        df = merge_csv(frames, keys)
        if df is not None:
            df.to_csv(out / name, index=False)

    for name in NPZ:
        merged = {}
        for r in runs:
            if (r / name).exists():
                z = np.load(r / name, allow_pickle=True)
                merged.update({k: z[k] for k in z.files})
        np.savez_compressed(out / name, **merged)

    loc = pd.read_csv(out / "localization.csv")
    summ, pair = X.summarize_localization(loc)
    summ.to_csv(out / "localization_summary.csv", index=False)
    pair.to_csv(out / "localization_paired.csv", index=False)
    X.localization_by_prediction(loc).to_csv(out / "localization_by_prediction.csv", index=False)
    X.summarize_randomization(pd.read_csv(out / "randomization.csv")).to_csv(out / "randomization_summary.csv", index=False)
    infos = [json.loads((r / "run_info.json").read_text()) | {"run_dir": r.name} for r in runs]
    (out / "run_info.json").write_text(json.dumps(infos, indent=2))
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
