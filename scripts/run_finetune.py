"""Ajuste fino de ResNet50-IN1k, DINOv2 ViT-B/14 e XRV DenseNet121-CheXpert (AP2).

Protocolo (ver docs/ap2_finetune.md e as suposições F1-F12 em
src/rsna_baseline/finetune.py):
  1. para cada modelo, treina a grade de taxas com a primeira semente e escolhe a
     taxa pela AUC-PR de validação;
  2. treina as demais sementes com a taxa escolhida (a execução da grade com a
     primeira semente é reaproveitada);
  3. limiar de Youden na validação; o teste é previsto uma vez por semente;
  4. IC 95% por bootstrap de pacientes NIH da média das sementes, com o mesmo
     estimador e os mesmos índices de reamostragem dos baselines e do probe
     (holdout.paired_bootstrap, seed 42), o que deixa os bootstrap_test.csv
     pareados entre todos os modelos.

Uso (Kaggle, GPU, Internet ligada):
  python scripts/run_finetune.py --data-dir <dir com stage_2_train_images> \
    --split splits/rsna_patient_split_seed42.csv --out /kaggle/working/results_finetune \
    --models resnet50_in1k

Saídas em <out>/<config>/ (config = <modelo>_ft_<estratégia>_<aumento>):
  grid.json, runs.json (histórico por época, tempos, parâmetros treináveis),
  metrics_by_seed.csv, predictions_test.csv, bootstrap_test.csv,
  weights_seed<k>.pt (fp16, opcional); e <out>/summary.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_baseline.dl_data import build_image_cache
from rsna_baseline.evaluation import classification_metrics
from rsna_baseline.finetune import MODELS, FTConfig, predict, train_finetune
from rsna_baseline.holdout import paired_bootstrap, summarize
from rsna_baseline.splits import check_split

DEFAULT_LR_GRID = {
    "resnet50_in1k": (1e-4, 3e-4),
    "dinov2_vitb14": (5e-5, 1e-4),
    "xrv_densenet121_chex": (1e-4, 3e-4),
}


def parse_grid(s: str | None) -> dict:
    grid = dict(DEFAULT_LR_GRID)
    if s:
        for part in s.split(";"):
            k, v = part.split("=")
            grid[k.strip()] = tuple(float(x) for x in v.split(","))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/kaggle/working/cache/rsna_224_uint8.npy")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--lr-grid", default=None, help='ex.: "resnet50_in1k=1e-4,3e-4;dinov2_vitb14=5e-5"')
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--strategy", default="cosine_llrd", choices=["constant", "cosine", "cosine_llrd"])
    ap.add_argument("--aug", default="main", choices=["none", "main", "alt"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=42)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="só para teste de fumaça")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="só para teste de fumaça")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = pd.read_csv(args.split, dtype={"patientId": str, "nih_patient_id": str})
    check_split(split)
    split = split.sort_values("patientId").reset_index(drop=True)
    group_col = "nih_patient_id" if "nih_patient_id" in split.columns else "patientId"

    images_np, failures = build_image_cache(
        split["patientId"].tolist(), Path(args.data_dir) / "stage_2_train_images", args.cache, args.size,
        n_jobs=args.n_jobs,
    )
    failures.to_csv(out / "excluded_images.csv", index=False)
    keep = ~split["patientId"].isin(failures["patientId"])
    if not keep[split["split"] == "test"].all():
        print("ATENÇÃO: imagens de teste excluídas; o IC deixa de ser pareado com os baselines")
    images = torch.from_numpy(np.array(images_np)).to(device)  # ~1,3 GB na GPU
    idx = {s: np.where(keep & (split["split"] == s))[0] for s in ("train", "val", "test")}
    y = split["Target"].to_numpy()
    seeds = [int(s) for s in args.seeds.split(",")]
    grid = parse_grid(args.lr_grid)

    summary_path = out / "summary.csv"
    summary = [pd.read_csv(summary_path)] if summary_path.exists() else []
    for name in args.models.split(","):
        config = f"{name}_ft_{args.strategy}_{args.aug}"
        cdir = out / config
        cdir.mkdir(exist_ok=True)
        base = FTConfig(epochs=args.epochs, batch_size=args.batch_size, strategy=args.strategy, aug=args.aug,
                        max_steps_per_epoch=args.max_steps_per_epoch)

        def run(lr, seed):
            cfg = FTConfig(**{**base.__dict__, "lr": lr})
            return train_finetune(name, images, idx["train"], y[idx["train"]], idx["val"], y[idx["val"]],
                                  seed, cfg, pretrained=not args.no_pretrained, device=device)

        # 1) grade de taxa com a primeira semente, escolha na validação
        grid_runs = []
        for lr in grid[name]:
            model, info = run(lr, seeds[0])
            grid_runs.append((info["val_auc_pr"], lr, model, info))
            if len(grid[name]) > 1:
                model.cpu()
        best_ap, best_lr, model0, info0 = max(grid_runs, key=lambda g: g[0])
        (cdir / "grid.json").write_text(json.dumps(
            [{"lr": g[1], "seed": seeds[0], "val_auc_pr": g[0], "best_epoch": g[3]["best_epoch"],
              "history": g[3]["history"]} for g in grid_runs], indent=2))
        print(f"{config}: lr escolhida na validação = {best_lr:g} (AUC-PR val {best_ap:.4f})")
        grid_runs = None

        # 2) demais sementes com a taxa escolhida; 3) teste uma vez por semente
        runs = []
        for seed in seeds:
            if seed == seeds[0]:
                model, info = model0.to(device), info0
            else:
                model, info = run(best_lr, seed)
            info["test_score"] = predict(model, images, idx["test"])
            if args.save_weights:
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                           cdir / f"weights_seed{seed}.pt")
            runs.append(info)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        model0 = None

        y_te = y[idx["test"]]
        pid_te = split["patientId"].to_numpy()[idx["test"]]
        cls_te = split["class"].to_numpy()[idx["test"]]
        grp_te = split[group_col].to_numpy()[idx["test"]]
        metric_rows, pred_rows = [], []
        for r in runs:
            y_pred = (r["test_score"] >= r["threshold"]).astype(int)
            m = classification_metrics(y_te, r["test_score"], y_pred)
            metric_rows.append({"config": config, "seed": r["seed"], "lr": best_lr, "best_epoch": r["best_epoch"],
                                "threshold": r["threshold"], "val_auc_pr": r["val_auc_pr"],
                                "val_auc_roc": r["val_auc_roc"], "trainable_params": r["trainable_params"],
                                "train_seconds": r["total_seconds"], "device": r["device"], **m})
            pred_rows.append(pd.DataFrame({"patientId": pid_te, "group": grp_te, "class": cls_te,
                                           "config": config, "seed": r["seed"], "y_true": y_te,
                                           "y_score": r["test_score"], "y_pred": y_pred}))
        mdf = pd.DataFrame(metric_rows)
        mdf.to_csv(cdir / "metrics_by_seed.csv", index=False)
        pd.concat(pred_rows, ignore_index=True).to_csv(cdir / "predictions_test.csv", index=False)
        (cdir / "runs.json").write_text(json.dumps(
            [{k: v for k, v in r.items() if k != "test_score"} for r in runs], indent=2))

        boot = paired_bootstrap(y_te, [r["test_score"] for r in runs],
                                [(r["test_score"] >= r["threshold"]).astype(int) for r in runs],
                                n_boot=args.n_boot, seed=args.boot_seed, groups=grp_te)
        boot.insert(0, "config", config)
        boot.to_csv(cdir / "bootstrap_test.csv", index=False)
        row = summarize(mdf, boot)
        row.insert(0, "config", config)
        row["regime"] = "finetune"
        row["strategy"] = args.strategy
        row["aug"] = args.aug
        row["lr"] = best_lr
        row["epochs"] = args.epochs
        row["n_seeds"] = len(runs)
        row["bootstrap_unit"] = group_col
        row["n_test_groups"] = int(pd.unique(grp_te).size)
        summary.append(row)
        pd.concat(summary, ignore_index=True).to_csv(summary_path, index=False)  # grava a cada modelo
        print(row.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
