"""Avaliação em partição fixa (treino/val/teste) para a AP2.

Regras do enunciado aplicadas aqui:
- hiperparâmetros escolhidos só no treino (CV interno estratificado);
- limiar escolhido só na validação;
- o teste é usado uma única vez, para reportar;
- IC 95% por bootstrap em nível de paciente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .evaluation import classification_metrics

METRICS = ["auc_roc", "auc_pr", "sensitivity", "specificity", "f1", "balanced_accuracy"]


def attach_split(features: pd.DataFrame, split: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Junta features e partição por patientId.

    Retorna (tabela com coluna `split`, pacientes da partição sem features).
    Pacientes sem features são os arquivos excluídos na extração e devem ser listados.
    """
    if split["patientId"].duplicated().any():
        raise ValueError("Partição com patientId duplicado.")
    if features["patientId"].duplicated().any():
        raise ValueError("Features com patientId duplicado.")

    merged = features.merge(
        split[["patientId", "nih_patient_id", "Target", "split"]].rename(columns={"Target": "Target_split"}),
        on="patientId",
        how="inner",
        validate="one_to_one",
    )
    if (merged["Target"] != merged["Target_split"]).any():
        raise ValueError("Target das features difere do Target da partição.")
    merged = merged.drop(columns="Target_split")

    extra = set(features["patientId"]) - set(split["patientId"])
    if extra:
        raise ValueError(f"Features de pacientes fora da partição: {sorted(extra)[:5]}")

    missing = split[~split["patientId"].isin(features["patientId"])].copy()
    return merged, missing


def youden_threshold(y_true, y_score) -> float:
    """Limiar que maximiza sensibilidade + especificidade - 1.

    Com escore constante (baseline trivial), retorna +inf: o modelo prediz
    sempre a classe negativa, como o DummyClassifier(prior) do TP1.
    """
    y_score = np.asarray(y_score, dtype=float)
    if np.unique(y_score).size < 2:
        return float("inf")
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(thr[best])


def apply_threshold(y_score, threshold: float) -> np.ndarray:
    return (np.asarray(y_score, dtype=float) >= threshold).astype(int)


def paired_bootstrap(
    y_true,
    scores: list[np.ndarray],
    preds: list[np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
    groups=None,
) -> pd.DataFrame:
    """Bootstrap por paciente (cluster) da média das métricas entre sementes.

    Cada linha é uma imagem. `groups` é o paciente real (nih_patient_id):
    reamostramos pacientes com reposição e levamos todas as suas imagens.
    Sem `groups`, cada linha é tratada como um paciente. O mesmo conjunto de índices
    é usado para todas as sementes e, com a mesma `seed`, para todos os modelos,
    o que permite comparações pareadas depois.
    Retorna um DataFrame com n_boot linhas e uma coluna por métrica.
    """
    y_true = np.asarray(y_true, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if groups is None:
        members = [np.array([i]) for i in range(n)]
    else:
        codes, _ = pd.factorize(pd.Series(groups), sort=True)
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        members = np.split(order, bounds)
    n_groups = len(members)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([members[g] for g in pick])
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        per_seed = [classification_metrics(yt, s[idx], p[idx]) for s, p in zip(scores, preds)]
        rows.append({m: float(np.nanmean([d[m] for d in per_seed])) for m in METRICS})
    return pd.DataFrame(rows, columns=METRICS)


def summarize(per_seed: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio entre sementes + IC 95% (percentis 2,5 e 97,5) do bootstrap."""
    out = []
    for m in METRICS:
        out.append(
            {
                "metric": m,
                "mean": float(per_seed[m].mean()),
                "std_seeds": float(per_seed[m].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                "ci95_low": float(boot[m].quantile(0.025)),
                "ci95_high": float(boot[m].quantile(0.975)),
            }
        )
    return pd.DataFrame(out)
