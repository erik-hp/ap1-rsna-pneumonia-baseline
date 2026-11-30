"""Grad-CAM dos casos de erro típicos pré-registrados (results/ap2_stats/casos_erro_tipicos.csv).

Roda em CPU (7 imagens, ~1 min). Usa os pesos publicados (semente 42) dos três
modelos de ajuste fino, o mesmo pré-processamento (dl_data.dicom_to_uint8) e o
mesmo Grad-CAM (explain.gradcam) da Seção 6. Duas conferências:
  1. escore recalculado vs predictions_test.csv publicado;
  2. nos FN (positivos), mapa recalculado vs o salvo em
     results/ap2_explain/maps_positives.npz (calculado na GPU do Kaggle).
Grad-CAM é o único método que passou no teste de randomização (Seção 6), por
isso é o único usado aqui.

  python scripts/error_case_maps.py --data-dir <pasta com stage_2_train_images/ e stage_2_train_labels.csv> \
      --weights-root <pasta com <config>/weights_seed42.pt> --out results/ap2_stats/maps_erros.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from rsna_baseline import explain as X
from rsna_baseline.dl_data import dicom_to_uint8

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # chave: (arquitetura, config)
    "resnet50_ft": ("resnet50_in1k", "resnet50_in1k_ft_cosine_llrd_main"),
    "xrv_ft": ("xrv_densenet121_chex", "xrv_densenet121_chex_ft_cosine_llrd_main"),
    "dinov2_ft": ("dinov2_vitb14", "dinov2_vitb14_ft_cosine_llrd_main"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "results") + "/ap2_stats/casos_erro_tipicos.csv")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--out", default=str(ROOT / "results") + "/ap2_stats/maps_erros.npz")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(0)
    cases = pd.read_csv(a.cases)
    data = Path(a.data_dir)
    imgs = np.stack([dicom_to_uint8(data / "stage_2_train_images" / f"{p}.dcm", X.IMG) for p in cases.patientId])
    x = torch.from_numpy(imgs).float().div(255.0).unsqueeze(1)
    labels = pd.read_csv(data / "stage_2_train_labels.csv")
    out = {"images": imgs, "patientId": cases.patientId.to_numpy().astype(str),
           "categoria": cases.categoria.to_numpy().astype(str), "celula": cases.celula.to_numpy().astype(str)}
    for i, p in enumerate(cases.patientId):
        b = labels[(labels.patientId == p) & (labels.Target == 1)]
        out[f"boxes_{i}"] = b[["x", "y", "width", "height"]].to_numpy(float).reshape(-1, 4)
    saved = np.load(ROOT / "results/ap2_explain/maps_positives.npz", allow_pickle=True)
    pos_idx = {str(p): k for k, p in enumerate(saved["patientId"])}
    checks = []
    for key, (arch, cfg) in MODELS.items():
        w = next(Path(a.weights_root).rglob(f"{cfg}/weights_seed{a.seed}.pt"))
        m = X.load_finetuned(arch, w)
        assert not X.nonfinite_bn(m), "use os pesos publicados (BN reparada)"
        for prm in m.parameters():
            prm.requires_grad_(False)
        cam, logits = X.gradcam(m, x)
        out[f"{key}__gradcam"] = cam.numpy().astype(np.float32)
        score = torch.sigmoid(logits).numpy()
        out[f"{key}__score"] = score
        ref = pd.read_csv(ROOT / f"results/ap2_finetune/{cfg}/predictions_test.csv")
        ref = ref[ref.seed == a.seed].set_index("patientId").loc[cases.patientId]
        thr = pd.read_csv(ROOT / f"results/ap2_finetune/{cfg}/metrics_by_seed.csv").set_index("seed").threshold[a.seed]
        out[f"{key}__thr"] = np.float32(thr)
        out[f"{key}__pred_publicada"] = ref.y_pred.to_numpy()
        chk = {"model": key, "max_abs_dif_escore": float(np.abs(score - ref.y_score.to_numpy()).max()),
               "classe_igual": bool(((score >= thr).astype(int) == ref.y_pred.to_numpy()).all())}
        sims, difs = [], []
        for i, p in enumerate(cases.patientId):
            if p in pos_idx:
                old = saved[f"{key}__gradcam"][pos_idx[p]].astype(np.float32).ravel()
                new = out[f"{key}__gradcam"][i].ravel()
                # mapa todo zero (ReLU sem evidência positiva) não tem Spearman definido
                difs.append(float(np.abs(old - new).max() / max(old.max(), new.max(), 1e-12)))
                if old.max() > 0 and new.max() > 0:
                    sims.append(spearmanr(old, new)[0])
        chk["spearman_mapa_vs_salvo_min"] = float(np.min(sims)) if sims else None
        chk["dif_rel_max_mapa_vs_salvo"] = float(np.max(difs)) if difs else None
        chk["n_mapas_conferidos"] = len(difs)
        checks.append(chk)
        print(chk, flush=True)
    np.savez_compressed(a.out, **out)
    Path(a.out).with_name("maps_erros_conferencia.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
