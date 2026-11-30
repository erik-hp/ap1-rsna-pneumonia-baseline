"""Figuras da Seção 7 a partir de results/ap2_stats (sem GPU, sem imagens externas).

- fig_subgrupos.png: AUC e sensibilidade por subgrupo, IC 95% (bootstrap de pacientes NIH).
- fig_erros_tipicos.png: 7 casos de erro típicos pré-registrados; radiografia com caixa GT
  e escore, e o Grad-CAM dos 3 modelos de ajuste fino (contorno = região >= 0,5 do máximo,
  x = ponto do pointing game).

  python scripts/plot_stats.py --res results/ap2_stats --out results/ap2_stats/figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODEL_LABEL = {"rf_tp1": "RF (TP1)", "dinov2_lp": "DINOv2 congelado", "xrv_ft": "XRV-CheXpert FT",
               "resnet50_ft": "ResNet50 FT", "dinov2_ft": "DINOv2 FT"}
COLORS = {"rf_tp1": "#9a9a9a", "dinov2_lp": "#7fb3d5", "xrv_ft": "#c0392b",
          "resnet50_ft": "#e59b24", "dinov2_ft": "#1f4e79"}
STRATA = [("todos", "todos", "Todos"), ("view", "AP", "AP"), ("view", "PA", "PA"),
          ("sex", "F", "Feminino"), ("sex", "M", "Masculino"),
          ("age_band", "<30", "<30 anos"), ("age_band", "30-44", "30–44"), ("age_band", "45-59", "45–59"),
          ("age_band", ">=60", "≥60"), ("n_boxes_cat", "1", "1 caixa*"), ("n_boxes_cat", ">=2", "≥2 caixas*"),
          ("box_area_cat", "T1 pequena", "área T1 (pequena)*"), ("box_area_cat", "T2 media", "área T2*"),
          ("box_area_cat", "T3 grande", "área T3 (grande)*")]


def fig_subgroups(res: Path, out: Path):
    t = pd.read_csv(res / "subgrupos.csv")
    models = list(MODEL_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True)
    ypos = np.arange(len(STRATA))[::-1]
    off = np.linspace(-0.3, 0.3, len(models))
    for ax, metric, title in [(axes[0], "auc_roc", "AUC-ROC"), (axes[1], "sensitivity", "Sensibilidade (limiar de Youden)")]:
        for j, mdl in enumerate(models):
            for k, (var, lvl, _) in enumerate(STRATA):
                r = t[(t.variavel == var) & (t.nivel == lvl) & (t.modelo == mdl)].iloc[0]
                yv = ypos[k] + off[j]
                ax.plot([r[f"{metric}_low"], r[f"{metric}_high"]], [yv, yv], color=COLORS[mdl], lw=1.4)
                ax.plot(r[metric], yv, "o", ms=4, color=COLORS[mdl], mec="white", mew=0.6,
                        label=MODEL_LABEL[mdl] if k == 0 else None)
        ref = t[(t.variavel == "todos") & (t.modelo == "dinov2_ft")][metric].iloc[0]
        ax.axvline(ref, color="#1f4e79", lw=0.8, ls=":")
        for b in [2.5, 4.5, 8.5, 10.5]:
            ax.axhline(ypos[0] - b, color="#dddddd", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(ypos, [s[2] for s in STRATA], fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(models), fontsize=8.5, frameon=False)
    fig.text(0.01, 0.005, "* estratos de caixa: positivos do estrato contra todos os negativos do teste. "
             "Linha pontilhada: DINOv2 FT em todo o teste. IC 95%: bootstrap de pacientes NIH.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out / "fig_subgrupos.png", dpi=200)
    plt.close(fig)


def _up(cam: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(cam.astype(np.float32))[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def _boxes(ax, boxes, size):
    s = size / 1024
    for x, y, w, h in boxes:
        ax.add_patch(mpatches.Rectangle((x * s, y * s), w * s, h * s, fill=False, ec="#2ecc40", lw=1.5))


def fig_error_cases(res: Path, out: Path):
    z = np.load(res / "maps_erros.npz", allow_pickle=True)
    imgs, n = z["images"], len(z["images"])
    size = imgs.shape[-1]
    cols = [("radiografia + GT", None), ("DINOv2 FT", "dinov2_ft"), ("ResNet50 FT", "resnet50_ft"),
            ("XRV-CheXpert FT", "xrv_ft")]
    fig, axes = plt.subplots(len(cols), n, figsize=(1.75 * n, 1.9 * len(cols)))
    for i in range(n):
        cel = str(z["celula"][i]).replace("No Lung Opacity / Not Normal", "Not Normal").replace("area ", "área ")
        for r, (name, key) in enumerate(cols):
            ax = axes[r, i]
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
            if key is None:
                _boxes(ax, z[f"boxes_{i}"], size)
                ax.set_title(f"{z['categoria'][i]} · {cel}", fontsize=7.5)
            else:
                cam = _up(z[f"{key}__gradcam"][i], size)
                sc, thr = float(z[f"{key}__score"][i]), float(z[f"{key}__thr"])
                if cam.max() > 0:
                    c = cam / cam.max()
                    ax.imshow(c, cmap="Reds", alpha=np.clip(c, 0, 1) * 0.65, vmin=0, vmax=1)
                    ax.contour(c, levels=[0.5], colors="#00e5ff", linewidths=0.8)
                    yy, xx = np.unravel_index(np.argmax(c), c.shape)
                    ax.plot(xx, yy, "x", color="white", ms=6, mew=2)
                else:
                    ax.text(size / 2, size / 2, "mapa nulo", color="white", ha="center", va="center", fontsize=7,
                            bbox=dict(fc="black", alpha=0.5, lw=0))
                _boxes(ax, z[f"boxes_{i}"], size)
                ax.set_title(f"p={sc:.2f} (limiar {thr:.2f})", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(name, fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_erros_tipicos.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/ap2_stats")
    ap.add_argument("--out", default="results/ap2_stats/figures")
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_error_cases(res, out)
    if (res / "subgrupos.csv").exists():
        fig_subgroups(res, out)


if __name__ == "__main__":
    main()
