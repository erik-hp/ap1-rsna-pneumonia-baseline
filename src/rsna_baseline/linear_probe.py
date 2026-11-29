"""Extração congelada + sondagem linear (linear probe) para ResNet50 e DINOv2.

- S6: ResNet50 = `resnet50.tv_in1k` (pesos supervisionados ImageNet-1k do
  torchvision); representação = global average pooling, 2048-d.
- S7: DINOv2 = `vit_base_patch14_dinov2.lvd142m` (ViT-B/14, LVD-142M) criado com
  img_size=224: o timm interpola as codificações de posição de 37x37 para 16x16
  (224/14). Representação = [CLS ; média dos patch tokens], 1536-d, como no
  protocolo de avaliação linear do DINOv2 (Oquab et al., 2023).
- S8: cabeça linear em PyTorch (não LogisticRegression do sklearn): com o
  extrator congelado e um problema convexo, a semente só muda inicialização e
  ordem dos minibatches, então o desvio entre sementes será pequeno por
  construção. Isso deve ser dito no artigo; a dispersão relevante vem do
  bootstrap por paciente.
- S9: BCE com pos_weight = neg/pos do treino (análogo ao class_weight do TP1).
- S10: weight decay em {0, 1e-4, ..., 1e-1, 0,3, 1, 3, 10} (grade estendida
  depois que a 1a execução no Kaggle escolheu 0,1, o limite antigo, nas 6
  execuções) escolhido na validação por AUC-PR (mesmo critério do TP1),
  early stopping na validação; limiar escolhido na validação por Youden (=
  máxima acurácia balanceada). Nada é escolhido no teste.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

BACKBONES = {
    "resnet50_in1k": {"timm_name": "resnet50.tv_in1k", "kwargs": {}},
    "dinov2_vitb14": {"timm_name": "vit_base_patch14_dinov2.lvd142m", "kwargs": {"img_size": 224}},
}


def create_backbone(name: str, pretrained: bool = True):
    import timm

    spec = BACKBONES[name]
    model = timm.create_model(spec["timm_name"], pretrained=pretrained, num_classes=0, **spec["kwargs"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.pretrained_cfg
    return model, tuple(cfg["mean"]), tuple(cfg["std"])


def _embed(model, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "num_prefix_tokens"):  # ViT
        tokens = model.forward_features(x)  # B x (prefix + N) x D, já normalizado
        cls = tokens[:, 0]
        patches = tokens[:, model.num_prefix_tokens:].mean(dim=1)
        return torch.cat([cls, patches], dim=1)
    return model(x)  # CNN com num_classes=0 -> pooled


@torch.no_grad()
def extract_features(model, dataset, batch_size: int = 128, num_workers: int = 2,
                     device: str | None = None, amp: bool = True) -> tuple[np.ndarray, dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device == "cuda")
    feats = []
    t0 = time.time()
    use_amp = amp and device == "cuda"
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            f = _embed(model, x)
        feats.append(f.float().cpu())
    elapsed = time.time() - t0
    info = {
        "n_images": len(dataset),
        "seconds": elapsed,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "backbone_params": sum(p.numel() for p in model.parameters()),
    }
    return torch.cat(feats).numpy(), info


@dataclass
class ProbeConfig:
    weight_decays: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)
    lr: float = 1e-3
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 512
    seeds: tuple[int, ...] = (42, 43, 44)
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _scores(head, X: torch.Tensor) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        return torch.sigmoid(head(X).squeeze(1)).cpu().numpy()


def train_probe(X_tr, y_tr, X_va, y_va, weight_decay: float, seed: int, cfg: ProbeConfig):
    """Treina uma cabeça linear; retorna (cabeça no melhor epoch, AUC-PR val, epoch)."""
    _seed_everything(seed)
    dev = cfg.device
    Xtr = torch.as_tensor(X_tr, dtype=torch.float32, device=dev)
    ytr = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    Xva = torch.as_tensor(X_va, dtype=torch.float32, device=dev)

    head = torch.nn.Linear(Xtr.shape[1], 1).to(dev)
    pos = float(ytr.sum())
    pos_weight = torch.tensor([(len(ytr) - pos) / max(pos, 1.0)], device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best = (-np.inf, None, 0)
    bad = 0
    for epoch in range(1, cfg.max_epochs + 1):
        head.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(dev)
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(Xtr[idx]).squeeze(1), ytr[idx])
            loss.backward()
            opt.step()
        ap = average_precision_score(y_va, _scores(head, Xva))
        if ap > best[0] + 1e-5:
            best = (ap, {k: v.detach().clone() for k, v in head.state_dict().items()}, epoch)
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    head.load_state_dict(best[1])
    return head, float(best[0]), best[2]


def youden_threshold(y_true, y_score) -> float:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    t = thr[int(np.argmax(j))]
    return float(min(t, 1.0))


def standardize(X_tr, *others):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    return [(X - mu) / sd for X in (X_tr, *others)]


def run_probe(X_tr, y_tr, X_va, y_va, X_te, cfg: ProbeConfig):
    """Para cada semente: escolhe weight decay na validação, fixa limiar na
    validação e prevê o teste. Retorna lista de dicts por semente."""
    X_tr, X_va, X_te = standardize(X_tr, X_va, X_te)
    Xte_t = torch.as_tensor(X_te, dtype=torch.float32, device=cfg.device)
    Xva_t = torch.as_tensor(X_va, dtype=torch.float32, device=cfg.device)
    out = []
    for seed in cfg.seeds:
        grid = []
        for wd in cfg.weight_decays:
            head, ap, ep = train_probe(X_tr, y_tr, X_va, y_va, wd, seed, cfg)
            grid.append((ap, wd, ep, head))
        ap, wd, ep, head = max(grid, key=lambda g: g[0])
        s_va = _scores(head, Xva_t)
        thr = youden_threshold(y_va, s_va)
        out.append({
            "seed": seed,
            "weight_decay": wd,
            "best_epoch": ep,
            "val_auc_pr": ap,
            "val_auc_roc": float(roc_auc_score(y_va, s_va)),
            "threshold": thr,
            "test_score": _scores(head, Xte_t),
            "grid": [{"weight_decay": g[1], "val_auc_pr": g[0], "best_epoch": g[2]} for g in grid],
            "trainable_params": sum(p.numel() for p in head.parameters()),
        })
    return out


def bootstrap_ci(y_true, y_score, metric=roc_auc_score, groups=None, n_boot: int = 2000,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """IC por bootstrap em nível de paciente (cluster bootstrap).

    No RSNA o patientId é 1:1 com a imagem, mas várias imagens vêm do mesmo
    paciente real do NIH ChestX-ray14. Passe `groups` = nih_patient_id para
    reamostrar pacientes reais, com todas as suas imagens. Sem `groups`, cada
    linha é tratada como um paciente.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if groups is None:
        groups = np.arange(len(y_true))
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    members = [order[bounds[g]:bounds[g + 1]] for g in range(len(bounds) - 1)]
    rng = np.random.default_rng(seed)
    n_groups = len(members)
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, n_groups, n_groups)])
        if y_true[idx].min() == y_true[idx].max():
            continue
        stats.append(metric(y_true[idx], y_score[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, y_score)), float(lo), float(hi)
