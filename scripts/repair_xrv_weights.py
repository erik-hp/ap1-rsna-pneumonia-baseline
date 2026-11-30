"""Repara os pesos salvos do XRV (as 3 sementes) e confere a fidelidade.

Os weights_seed*.pt do XRV no PR #10 foram salvos em fp16, e a running_var de
`features.norm0` estourou (inf). Para cada semente, este script:
  1. carrega o peso e lista as camadas de BN com estatística não finita;
  2. reestima SÓ esses canais com 2.048 imagens de TREINO sob o aumento `main`
     (explain.repair_bn_stats, decisão X13 de docs/ap2_explicabilidade.md);
  3. recalcula o escore de todo o teste e compara com predictions_test.csv da
     mesma semente (máx |dif|, Spearman, concordância da classe no limiar);
  4. salva weights_seed<k>.pt com compact_state_dict (BN em fp32) e falha se
     a fidelidade ficar abaixo do critério (Spearman >= 0,9999 e concordância
     da classe >= 99,5%).

  python scripts/repair_xrv_weights.py --data-dir ... --split splits/rsna_patient_split_seed42.csv \
    --weights-root /kaggle/input --out /kaggle/working/xrv_weights_repaired
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from rsna_baseline import explain as X
from rsna_baseline.dl_data import build_image_cache
from rsna_baseline.finetune import compact_state_dict, gpu_augment
from rsna_baseline.splits import check_split

CONFIG = "xrv_densenet121_chex_ft_cosine_llrd_main"
RDIR = f"results/ap2_finetune/{CONFIG}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", default="/kaggle/tmp_cache")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n-bn", type=int, default=2048)
    ap.add_argument("--bn-seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--min-spearman", type=float, default=0.9999)
    ap.add_argument("--min-agreement", type=float, default=0.995)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    split = pd.read_csv(a.split, dtype={"patientId": str, "nih_patient_id": str})
    check_split(split)
    split = split.sort_values("patientId").reset_index(drop=True)
    te = split[split.split == "test"].patientId.tolist()
    tr = split[split.split == "train"].patientId.to_numpy()
    img_dir = Path(a.data_dir) / "stage_2_train_images"
    te_img, fl = build_image_cache(te, img_dir, Path(a.cache_dir) / "rsna_test_224_uint8.npy", X.IMG, n_jobs=a.n_jobs)
    assert len(fl) == 0, fl
    pick = np.sort(np.random.default_rng(a.bn_seed).choice(len(tr), size=a.n_bn, replace=False))
    bn_img, fl = build_image_cache([tr[i] for i in pick], img_dir, Path(a.cache_dir) / "bn_train_224_uint8.npy",
                                   X.IMG, n_jobs=a.n_jobs)
    assert len(fl) == 0, fl
    te_img = torch.from_numpy(np.array(te_img))
    bn_img = torch.from_numpy(np.array(bn_img))

    preds = pd.read_csv(f"{RDIR}/predictions_test.csv", dtype={"patientId": str})
    thr = pd.read_csv(f"{RDIR}/metrics_by_seed.csv").set_index("seed")["threshold"]
    report = []
    for seed in (int(s) for s in a.seeds.split(",")):
        src = sorted(glob.glob(f"{a.weights_root}/**/{CONFIG}/weights_seed{seed}.pt", recursive=True))
        assert len(src) == 1, src
        model = X.load_finetuned("xrv_densenet121_chex", src[0], dev)
        broken = X.nonfinite_bn(model)

        def batches():
            gen = torch.Generator(device="cpu").manual_seed(a.bn_seed)
            for i in range(0, len(bn_img), 64):
                x = (bn_img[i:i + 64].float() / 255.0).unsqueeze(1).to(dev)
                yield gpu_augment(x, "main", gen)

        fixed = X.repair_bn_stats(model, batches())
        assert not X.nonfinite_bn(model)
        s = []
        with torch.no_grad():
            for i in range(0, len(te_img), 128):
                x = (te_img[i:i + 128].float() / 255.0).unsqueeze(1).to(dev)
                s.append(torch.sigmoid(model(x)).cpu().numpy())
        s = np.concatenate(s)
        ref = preds[preds.seed == seed].set_index("patientId").loc[te, "y_score"].to_numpy()
        t = float(thr.loc[seed])
        row = {"seed": seed, "source": src[0], "broken_layers": broken, "channels_reestimated": fixed,
               "max_abs_diff": float(np.abs(s - ref).max()), "mean_abs_diff": float(np.abs(s - ref).mean()),
               "spearman": float(spearmanr(s, ref)[0]),
               "class_agreement": float(((s >= t) == (ref >= t)).mean())}
        ok = row["spearman"] >= a.min_spearman and row["class_agreement"] >= a.min_agreement
        row["passes"] = bool(ok)
        dst = out / CONFIG / f"weights_seed{seed}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if ok:
            torch.save(compact_state_dict(model.cpu()), dst)
            row["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
            # releitura: o arquivo salvo reproduz o mesmo escore
            m2 = X.load_finetuned("xrv_densenet121_chex", dst, dev)
            with torch.no_grad():
                x = (te_img[:256].float() / 255.0).unsqueeze(1).to(dev)
                row["reload_max_abs_diff_first256"] = float(np.abs(torch.sigmoid(m2(x)).cpu().numpy() - s[:256]).max())
            assert not X.nonfinite_bn(m2)
        report.append(row)
        print(json.dumps(row), flush=True)
    (out / "repair_report.json").write_text(json.dumps(report, indent=2))
    if not all(r["passes"] for r in report):
        raise SystemExit("alguma semente não reproduziu as predições publicadas: retreinar com o salvamento corrigido")


if __name__ == "__main__":
    main()
