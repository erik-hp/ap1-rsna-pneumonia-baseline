"""Entrada para redes pré-treinadas: DICOM -> cache uint8 -> tensor 3 canais.

Decisões (marcadas para o artigo):
- S3: SEM CLAHE e sem o pré-processamento do TP1. As redes foram pré-treinadas
  em imagens naturais; aplicamos apenas a inversão MONOCHROME1 (load_dicom) e
  normalização robusta por percentis 1/99 para [0, 1], depois a normalização
  média/desvio do pré-treino (lida do pretrained_cfg do timm).
- S4: 1 -> 3 canais por replicação do canal cinza. Alternativa a justificar ou
  testar: janelas distintas por canal.
- S5: redimensionamento direto para 224x224 (as radiografias RSNA são
  quadradas, 1024x1024), interpolação de área (antialias) feita uma vez no cache.
- Sem flip horizontal (coração à direita) e, no linear probe, sem nenhum
  aumento: as features são extraídas uma vez, de forma determinística.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import Dataset

from .preprocessing import load_dicom


def dicom_to_uint8(path: str | Path, size: int) -> np.ndarray:
    img, _ = load_dicom(path)
    lo, hi = np.percentile(img, (1, 99))
    img = np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    t = torch.from_numpy(img)[None, None]
    t = torch.nn.functional.interpolate(t, size=(size, size), mode="area")
    return (t[0, 0].numpy() * 255.0 + 0.5).astype(np.uint8)


def _safe_load(pid: str, image_dir: Path, size: int):
    try:
        return pid, dicom_to_uint8(image_dir / f"{pid}.dcm", size), ""
    except Exception as exc:  # arquivo corrompido: listado, nunca omitido em silêncio
        return pid, None, f"{type(exc).__name__}: {exc}"


def build_image_cache(
    patient_ids: list[str],
    image_dir: str | Path,
    cache_path: str | Path,
    size: int = 224,
    n_jobs: int = -1,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cria (ou reaproveita) um .npy N x size x size uint8 na ordem de patient_ids.

    Retorna o array e um DataFrame de falhas (patientId, error). Pacientes com
    falha ficam como imagem zerada no cache e precisam ser excluídos e listados.
    """
    cache_path = Path(cache_path)
    fail_path = cache_path.with_suffix(".failures.csv")
    ids_path = cache_path.with_suffix(".ids.txt")
    if cache_path.exists() and ids_path.exists():
        cached_ids = ids_path.read_text().split()
        if cached_ids == list(patient_ids):
            return np.load(cache_path, mmap_mode="r"), pd.read_csv(fail_path)

    image_dir = Path(image_dir)
    out = np.zeros((len(patient_ids), size, size), dtype=np.uint8)
    results = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_safe_load)(pid, image_dir, size) for pid in patient_ids
    )
    failures = []
    for i, (pid, arr, err) in enumerate(results):
        if arr is None:
            failures.append({"patientId": pid, "error": err})
        else:
            out[i] = arr
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    ids_path.write_text("\n".join(patient_ids))
    failures = pd.DataFrame(failures, columns=["patientId", "error"])
    failures.to_csv(fail_path, index=False)
    return np.load(cache_path, mmap_mode="r"), failures


class CachedXrayDataset(Dataset):
    """Lê do cache uint8 e devolve tensor float 3xHxW já normalizado.

    `transform` (opcional) recebe tensor 1xHxW em [0,1], antes da replicação;
    fica para o ajuste fino. Nunca inclua flip horizontal.
    """

    def __init__(self, images: np.ndarray, indices: np.ndarray, labels: np.ndarray,
                 mean, std, transform=None):
        self.images = images
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.images[self.indices[i]], dtype=np.float32) / 255.0)[None]
        if self.transform is not None:
            x = self.transform(x)
        x = x.expand(3, -1, -1)
        x = (x - self.mean) / self.std
        return x, torch.tensor(self.labels[i])
