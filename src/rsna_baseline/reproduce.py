"""Reprodução das tabelas e figuras da AP2 a partir dos pesos publicados.

Usado por notebooks/ap2_reproducao_pesos.ipynb. Duas origens, sempre rotuladas:
- REGENERADO dos pesos: escores de validação e teste dos 3 modelos de ajuste
  fino x 3 sementes, limiar de Youden na validação, métricas, IC por bootstrap
  de pacientes NIH, diferenças pareadas e mapas de explicabilidade (Grad-CAM,
  IG, rollout) de quem tem pesos publicados.
- LIDO de resultados salvos (exigiria treino): baseline RF do TP1, sondas
  lineares, ablações (só os pesos da configuração principal foram publicados)
  e as partes caras da explicabilidade (IG em todos os positivos, cascata de
  randomização, sonda congelada).

Os pesos de ResNet50 e DINOv2 foram salvos em fp16 e os do XRV têm a BN de
`norm0` reestimada (docs/ap2_pesos.md); as predições publicadas vieram dos
modelos em memória antes do salvamento. Por isso a reprodução é conferida com
tolerância, não bit a bit (ver TOL).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .evaluation import classification_metrics
from .holdout import METRICS, paired_bootstrap, summarize, youden_threshold

# chave curta -> (arquitetura de finetune.MODELS, nome da configuração = pasta)
FT_MODELS = {
    "resnet_ft": ("resnet50_in1k", "resnet50_in1k_ft_cosine_llrd_main"),
    "xrv_ft": ("xrv_densenet121_chex", "xrv_densenet121_chex_ft_cosine_llrd_main"),
    "dino_ft": ("dinov2_vitb14", "dinov2_vitb14_ft_cosine_llrd_main"),
}
SEEDS = (42, 43, 44)

# Tolerâncias da conferência regenerado x publicado (diferença absoluta).
# AUCs dependem só da ordem dos escores; as métricas de limiar dependem do
# limiar de Youden, que pode cair em outro ponto da curva de validação.
TOL = {
    "spearman_min": 0.9999,
    "auc": 0.002,          # auc_roc e auc_pr (média e limites do IC)
    "threshold_metric": 0.02,  # sensibilidade, especificidade, F1, acurácia balanceada
    "paired_diff": 0.002,  # diferenças pareadas de AUC
    "pointing": 0.03,      # acerto e energia do Grad-CAM
    "map_spearman_min": 0.98,
}


def metric_tol(metric: str) -> float:
    return TOL["auc"] if metric in ("auc_roc", "auc_pr") else TOL["threshold_metric"]


def find_weights(root, config: str, seed: int) -> str:
    """Procura <root>/**/<config>/weights_seed<k>.pt (dataset montado em /kaggle/input)."""
    hits = sorted(glob.glob(str(Path(root) / "**" / config / f"weights_seed{seed}.pt"), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"{config}/weights_seed{seed}.pt: esperado 1 arquivo em {root}, achei {hits}")
    return hits[0]


def check_sha256(sums_file, root=None) -> pd.DataFrame:
    """Confere os arquivos listados num SHA256SUMS.txt (formato do sha256sum)."""
    import hashlib

    sums_file = Path(sums_file)
    root = Path(root) if root else sums_file.parent
    rows = []
    for line in sums_file.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        h = hashlib.sha256()
        with open(root / name, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rows.append({"file": name, "ok": h.hexdigest() == digest})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- regeneração
def evaluate_seeds(y_val, val_scores: dict, y_test, test_scores: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Limiar de Youden na validação e métricas de teste por semente.

    val_scores/test_scores: {seed: escores}. Devolve (métricas por semente,
    {seed: limiar}, {seed: predição binária no teste})."""
    rows, thr, pred = [], {}, {}
    for seed in sorted(test_scores):
        thr[seed] = youden_threshold(y_val, val_scores[seed])
        pred[seed] = (np.asarray(test_scores[seed]) >= thr[seed]).astype(int)
        rows.append({"seed": seed, "threshold": thr[seed],
                     **classification_metrics(y_test, test_scores[seed], pred[seed])})
    return pd.DataFrame(rows), thr, pred


def bootstrap_summary(y_test, test_scores: dict, preds: dict, groups, per_seed: pd.DataFrame,
                      n_boot: int = 2000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """O mesmo estimador dos baselines/probe/ajuste fino (holdout.paired_bootstrap,
    seed 42, grupo nih_patient_id): as linhas ficam pareadas com os
    bootstrap_test.csv salvos."""
    seeds = sorted(test_scores)
    boot = paired_bootstrap(y_test, [test_scores[s] for s in seeds], [preds[s] for s in seeds],
                            n_boot=n_boot, seed=seed, groups=groups)
    return summarize(per_seed, boot), boot


def predictions_from_csv(path, order=None) -> tuple[pd.DataFrame, dict, dict]:
    """Lê predictions_test.csv salvo: (tabela da 1ª semente, {seed: escore}, {seed: pred}).

    `order` (lista de patientId) fixa a ordem das linhas; por padrão, a ordenada."""
    p = pd.read_csv(path, dtype={"patientId": str, "group": str})
    scores, preds, base = {}, {}, None
    for s, g in p.groupby("seed"):
        g = g.set_index("patientId").loc[order] if order is not None else g.sort_values("patientId").set_index("patientId")
        scores[int(s)] = g["y_score"].to_numpy()
        preds[int(s)] = g["y_pred"].to_numpy().astype(int)
        if base is None:
            base = g.reset_index()[["patientId", "group", "class", "y_true"]]
    return base, scores, preds


# --------------------------------------------------------------- conferência
def fidelity(new: np.ndarray, ref: np.ndarray, thr_new: float, thr_ref: float) -> dict:
    """Escores regenerados x publicados da mesma semente."""
    new, ref = np.asarray(new, float), np.asarray(ref, float)
    return {"max_abs_diff": float(np.abs(new - ref).max()),
            "mean_abs_diff": float(np.abs(new - ref).mean()),
            "spearman": float(spearmanr(new, ref)[0]),
            "threshold_regen": float(thr_new), "threshold_pub": float(thr_ref),
            "pred_agreement": float(((new >= thr_new) == (ref >= thr_ref)).mean())}


def compare_summary(new: pd.DataFrame, ref: pd.DataFrame, key: str = "config") -> pd.DataFrame:
    """Junta dois resumos (config, metric, mean, std_seeds, ci95_low, ci95_high)
    e marca se cada métrica está dentro da tolerância."""
    cols = ["mean", "ci95_low", "ci95_high"]
    m = new[[key, "metric", *cols]].merge(ref[[key, "metric", *cols]], on=[key, "metric"],
                                          suffixes=("_regen", "_pub"), validate="one_to_one")
    m["max_abs_diff"] = np.max([np.abs(m[f"{c}_regen"] - m[f"{c}_pub"]) for c in cols], axis=0)
    m["tol"] = m["metric"].map(metric_tol)
    m["ok"] = m["max_abs_diff"] <= m["tol"]
    return m


def paired_differences(boots: dict, pairs, metrics=("auc_roc", "auc_pr", "balanced_accuracy", "f1")) -> pd.DataFrame:
    """Mesma conta de scripts/paired_differences.py: linha i de cada bootstrap é
    a mesma reamostragem de pacientes, então a diferença linha a linha dá o IC
    pareado. p bilateral = 2 * min(P(d <= 0), P(d >= 0))."""
    rows = []
    for a, b in pairs:
        A, B = boots[a], boots[b]
        if len(A) != len(B):
            raise ValueError(f"{a} e {b} têm {len(A)} e {len(B)} reamostragens: não pareados")
        for m in metrics:
            d = A[m].to_numpy() - B[m].to_numpy()
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"comparacao": f"{a}-{b}", "metrica": m, "dif_media": round(float(d.mean()), 4),
                         "ic_low": round(float(np.quantile(d, .025)), 4),
                         "ic_high": round(float(np.quantile(d, .975)), 4), "p_bootstrap": round(min(p, 1.0), 4)})
    return pd.DataFrame(rows)


def compare_paired(new: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    m = new.merge(ref, on=["comparacao", "metrica"], suffixes=("_regen", "_pub"), validate="one_to_one")
    m["max_abs_diff"] = np.max([np.abs(m[f"{c}_regen"] - m[f"{c}_pub"]) for c in ("dif_media", "ic_low", "ic_high")],
                               axis=0)
    m["tol"] = np.where(m["metrica"].isin(["auc_roc", "auc_pr"]), TOL["paired_diff"], TOL["threshold_metric"])
    m["ok"] = m["max_abs_diff"] <= m["tol"]
    return m


def fmt_ci(row, nd: int = 3) -> str:
    """'0,892 [0,879–0,903]' no formato dos docs."""
    f = lambda v: f"{v:.{nd}f}".replace(".", ",")  # noqa: E731
    return f"{f(row['mean'])} [{f(row['ci95_low'])}–{f(row['ci95_high'])}]"


def paper_table(summaries: dict, metrics=("auc_roc", "auc_pr", "balanced_accuracy")) -> pd.DataFrame:
    """{rótulo: resumo de uma configuração} -> tabela no formato do artigo."""
    rows = []
    for label, s in summaries.items():
        s = s.set_index("metric")
        row = {"modelo": label}
        for m in metrics:
            row[m] = fmt_ci(s.loc[m])
        row["dp_sementes_auc"] = round(float(s.loc["auc_roc", "std_seeds"]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_uint8(model, images: torch.Tensor, batch_size: int = 128, amp: bool = True) -> np.ndarray:
    """Mesma inferência do treino (finetune.predict): uint8/255, autocast fp16 na GPU."""
    from .finetune import predict

    return predict(model, images, np.arange(len(images)), batch_size, amp)


def sha256_file(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_scores(weights_path, compute, cache_dirs=(), write_dir=None, ids_hash: str = ""):
    """Escores (val, teste) de um arquivo de pesos, com cache pela SHA-256 do arquivo.

    Procura `<sha>.npz` em `cache_dirs` (por exemplo, a saída de kernels que fizeram
    só a inferência dos mesmos pesos, em CPU, em paralelo); se não houver, chama
    `compute()` e grava em `write_dir`. `ids_hash` amarra o cache à mesma ordem de
    imagens (hash dos patientId de val+teste). Devolve (val, teste, origem)."""
    key = sha256_file(weights_path)
    for d in cache_dirs:
        f = Path(d) / f"{key}.npz"
        if f.exists():
            z = np.load(f)
            if str(z["ids_hash"]) == ids_hash:
                return z["val"], z["test"], f"cache {f.parent.name}"
    v, t = compute()
    if write_dir is not None:
        Path(write_dir).mkdir(parents=True, exist_ok=True)
        np.savez(Path(write_dir) / f"{key}.npz", val=v, test=t, ids_hash=ids_hash,
                 weights=str(weights_path))
    return v, t, "inferência"


def ids_digest(ids) -> str:
    import hashlib

    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def all_checks(sections: dict) -> pd.DataFrame:
    """{seção: DataFrame com coluna ok} -> uma linha por seção."""
    rows = []
    for name, df in sections.items():
        ok = df["ok"].astype(bool)
        rows.append({"conferencia": name, "itens": int(len(df)), "dentro_da_tolerancia": int(ok.sum()),
                     "ok": bool(ok.all())})
    return pd.DataFrame(rows)


__all__ = [
    "FT_MODELS", "SEEDS", "TOL", "METRICS", "find_weights", "check_sha256", "evaluate_seeds",
    "bootstrap_summary", "predictions_from_csv", "fidelity", "compare_summary", "paired_differences",
    "compare_paired", "fmt_ci", "paper_table", "predict_uint8", "all_checks",
]
