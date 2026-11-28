"""Linear probe (extrator congelado) para ResNet50-IN1k e DINOv2 ViT-B/14.

Uso (Kaggle, GPU ligada, Internet ligada para baixar pesos do HF Hub):
  python scripts/run_linear_probe.py \
    --data-dir /kaggle/input/rsna-pneumonia-detection-challenge \
    --split splits/rsna_patient_split_seed42.csv \
    --out /kaggle/working/results_linear_probe

Saídas por backbone em <out>/<backbone>/:
  features_{train,val,test}.npy, extraction.json,
  predictions_test.csv (uma linha por paciente x semente),
  metrics_by_seed.csv, grid_by_seed.json
e em <out>/: summary.csv (média ± desvio entre sementes + IC 95% bootstrap
da média das sementes), excluded_images.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from rsna_baseline.dl_data import CachedXrayDataset, build_image_cache
from rsna_baseline.evaluation import classification_metrics
from rsna_baseline.linear_probe import (
    BACKBONES, ProbeConfig, bootstrap_ci, create_backbone, extract_features, run_probe,
)
from rsna_baseline.splits import check_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/kaggle/working/cache/rsna_224_uint8.npy")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true", help="só para teste de fumaça")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(args.split, dtype={"patientId": str, "nih_patient_id": str})
    check_split(split)
    split = split.sort_values("patientId").reset_index(drop=True)
    # paciente real do NIH quando o CSV vem do mapeamento oficial RSNA->NIH
    group_col = "nih_patient_id" if "nih_patient_id" in split.columns else "patientId"
    if group_col == "patientId":
        print("ATENÇÃO: split sem nih_patient_id; bootstrap por imagem, não por paciente real")

    images, failures = build_image_cache(
        split["patientId"].tolist(), Path(args.data_dir) / "stage_2_train_images", args.cache, args.size,
    )
    failures.to_csv(out / "excluded_images.csv", index=False)
    if len(failures):
        print(f"ATENÇÃO: {len(failures)} imagens excluídas (listadas em excluded_images.csv)")
    keep = ~split["patientId"].isin(failures["patientId"])
    counts = split[keep].groupby("split").agg(patients=("patientId", "size"), positives=("Target", "sum"))
    counts.to_csv(out / "counts.csv")
    print(counts)

    idx = {s: np.where(keep & (split["split"] == s))[0] for s in ("train", "val", "test")}
    y = split["Target"].to_numpy()
    cfg = ProbeConfig(seeds=tuple(int(s) for s in args.seeds.split(",")))

    summary = []
    for name in args.backbones.split(","):
        bdir = out / name
        bdir.mkdir(exist_ok=True)
        model, mean, std = create_backbone(name, pretrained=not args.no_pretrained)
        feats, info = {}, {"timm_name": BACKBONES[name]["timm_name"], "input_size": args.size,
                           "mean": mean, "std": std,
                           "torch": torch.__version__, "timm": timm.__version__}
        for s, ii in idx.items():
            fpath = bdir / f"features_{s}.npy"
            if fpath.exists():
                feats[s] = np.load(fpath)
                continue
            ds = CachedXrayDataset(images, ii, y[ii], mean, std)
            feats[s], info[s] = extract_features(model, ds, args.batch_size, args.num_workers)
            np.save(fpath, feats[s])
        if any(s in info for s in idx):  # não sobrescreve tempos de uma extração anterior
            (bdir / "extraction.json").write_text(json.dumps(info, indent=2))
        del model

        results = run_probe(feats["train"], y[idx["train"]], feats["val"], y[idx["val"]], feats["test"], cfg)
        y_te = y[idx["test"]]
        pid_te = split["patientId"].to_numpy()[idx["test"]]
        cls_te = split["class"].to_numpy()[idx["test"]]
        grp_te = split[group_col].to_numpy()[idx["test"]]
        pred_rows, metric_rows = [], []
        for r in results:
            y_pred = (r["test_score"] >= r["threshold"]).astype(int)
            m = classification_metrics(y_te, r["test_score"], y_pred)
            metric_rows.append({"backbone": name, "seed": r["seed"], "weight_decay": r["weight_decay"],
                                "best_epoch": r["best_epoch"], "threshold": r["threshold"],
                                "val_auc_pr": r["val_auc_pr"], "val_auc_roc": r["val_auc_roc"],
                                "trainable_params": r["trainable_params"], **m})
            pred_rows.append(pd.DataFrame({"patientId": pid_te, "group": grp_te, "class": cls_te, "backbone": name,
                                           "seed": r["seed"], "y_true": y_te,
                                           "y_score": r["test_score"], "y_pred": y_pred}))
        mdf = pd.DataFrame(metric_rows)
        mdf.to_csv(bdir / "metrics_by_seed.csv", index=False)
        preds = pd.concat(pred_rows, ignore_index=True)
        preds.to_csv(bdir / "predictions_test.csv", index=False)
        (bdir / "grid_by_seed.json").write_text(json.dumps(
            {r["seed"]: r["grid"] for r in results}, indent=2))

        mean_score = preds.groupby("patientId")["y_score"].mean().reindex(pid_te).to_numpy()
        auc, lo, hi = bootstrap_ci(y_te, mean_score, roc_auc_score, groups=grp_te)
        ap_, ap_lo, ap_hi = bootstrap_ci(y_te, mean_score, average_precision_score, groups=grp_te)
        row = {"backbone": name, "regime": "linear_probe", "n_seeds": len(results),
               "bootstrap_unit": group_col, "n_test_groups": int(pd.unique(grp_te).size)}
        for col in ["auc_roc", "auc_pr", "sensitivity", "specificity", "f1", "balanced_accuracy"]:
            row[f"{col}_mean"] = mdf[col].mean()
            row[f"{col}_std"] = mdf[col].std(ddof=1) if len(mdf) > 1 else np.nan
        row.update({"auc_roc_seedavg": auc, "auc_roc_ci_low": lo, "auc_roc_ci_high": hi,
                    "auc_pr_seedavg": ap_, "auc_pr_ci_low": ap_lo, "auc_pr_ci_high": ap_hi})
        summary.append(row)
        print(pd.DataFrame([row]).T)

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
