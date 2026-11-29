import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from rsna_baseline.finetune import (  # noqa: E402
    MODELS, FineTuneClassifier, FTConfig, XRVFeatures, gpu_augment, layer_id, lr_factor,
    param_groups, train_finetune,
)

TIMM_MODELS = ["resnet50_in1k", "dinov2_vitb14"]


def _models():
    names = list(TIMM_MODELS)
    try:
        import torchxrayvision  # noqa: F401
        names.append("xrv_densenet121_chex")
    except ImportError:
        pass
    return names


@pytest.mark.parametrize("name", _models())
def test_forward_shape_and_full_param_coverage(name):
    model = FineTuneClassifier(name, pretrained=False)
    out = model(torch.rand(2, 1, 224, 224))
    assert out.shape == (2,)
    groups = param_groups(model, 1e-3, 0.05, llrd=0.75)
    in_groups = {id(p) for g in groups for p in g["params"]}
    trainable = {id(p) for n, p in model.named_parameters() if not n.startswith("adapter.")}
    assert in_groups == trainable  # ajuste fino completo: nenhum parâmetro esquecido
    head_lr = max(g["lr"] for g in groups)
    assert head_lr == pytest.approx(1e-3)
    assert min(g["lr"] for g in groups) < head_lr  # LLRD reduz a base
    for g in groups:
        for p in g["params"]:
            if p.ndim <= 1:
                assert g["weight_decay"] == 0.0


def test_layer_ids_are_monotonic_for_vit():
    assert layer_id("dinov2_vitb14", "backbone.model.patch_embed.proj.weight") == (0, 13)
    assert layer_id("dinov2_vitb14", "backbone.model.blocks.0.attn.qkv.weight") == (1, 13)
    assert layer_id("dinov2_vitb14", "backbone.model.blocks.11.mlp.fc2.weight") == (12, 13)
    assert layer_id("dinov2_vitb14", "head.weight") == (13, 13)
    assert layer_id("resnet50_in1k", "backbone.model.conv1.weight") == (0, 5)
    assert layer_id("resnet50_in1k", "backbone.model.layer3.0.conv1.weight") == (3, 5)
    assert layer_id("xrv_densenet121_chex", "backbone.features.denseblock2.denselayer1.conv1.weight") == (2, 5)


def test_no_llrd_means_same_lr():
    model = FineTuneClassifier("resnet50_in1k", pretrained=False)
    assert {g["lr"] for g in param_groups(model, 3e-4, 0.05, llrd=None)} == {3e-4}


def test_forbidden_xrv_weights_raise():
    pytest.importorskip("torchxrayvision")
    for w in ("densenet121-res224-all", "densenet121-res224-nih", "densenet121-res224-rsna"):
        with pytest.raises(ValueError):
            XRVFeatures(w)
    assert MODELS["xrv_densenet121_chex"]["weights"] == "densenet121-res224-chex"


def test_xrv_adapter_range():
    model = FineTuneClassifier("resnet50_in1k", pretrained=False)
    assert model.adapter(torch.zeros(1, 1, 4, 4)).shape == (1, 3, 4, 4)
    from rsna_baseline.finetune import InputAdapter
    a = InputAdapter("xrv")
    assert a(torch.zeros(1, 1, 2, 2)).min() == -1024 and a(torch.ones(1, 1, 2, 2)).max() == 1024


@pytest.mark.parametrize("policy", ["none", "main", "alt"])
def test_augment_range_shape_and_no_flip(policy):
    gen = torch.Generator().manual_seed(0)
    x = torch.zeros(16, 1, 64, 64)
    x[:, :, :, :20] = 1.0  # lado esquerdo claro
    y = gpu_augment(x, policy, gen)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    # sem espelhamento: o lado esquerdo continua mais claro que o direito em todas as amostras
    assert (y[:, :, :, :16].mean(dim=(1, 2, 3)) > y[:, :, :, -16:].mean(dim=(1, 2, 3))).all()
    if policy == "none":
        assert torch.equal(x, y)
    else:
        assert not torch.equal(x, y)


def test_lr_schedules():
    assert lr_factor(0, 100, 10, "constant") == 1.0
    assert lr_factor(0, 100, 10, "cosine") == pytest.approx(0.1)
    assert lr_factor(9, 100, 10, "cosine") == pytest.approx(1.0)
    assert lr_factor(99, 100, 10, "cosine") < 0.01


def test_train_finetune_smoke_selects_on_val():
    rng = np.random.default_rng(0)
    n = 48
    y = (rng.random(n) < 0.4).astype(int)
    imgs = rng.integers(0, 60, (n, 64, 64)).astype(np.uint8)
    imgs[y == 1, 20:44, 20:44] = 220  # sinal simples
    images = torch.from_numpy(imgs)
    idx_tr, idx_va = np.arange(32), np.arange(32, 48)
    cfg = FTConfig(epochs=2, batch_size=8, lr=1e-3, amp=False, eval_batch_size=16)
    model, info = train_finetune("resnet50_in1k", images, idx_tr, y[idx_tr], idx_va, y[idx_va],
                                 seed=1, cfg=cfg, pretrained=False, device="cpu", log=lambda *_: None)
    assert len(info["history"]) == 2
    assert info["best_epoch"] in (1, 2)
    assert info["val_auc_pr"] == max(h["val_auc_pr"] for h in info["history"])
    assert np.isfinite(info["threshold"]) or info["threshold"] == float("inf")
    assert info["trainable_params"] > 20_000_000
