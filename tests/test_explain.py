import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")

from rsna_baseline import explain as X  # noqa: E402
from rsna_baseline.finetune import FineTuneClassifier  # noqa: E402


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    return {n: FineTuneClassifier(n, pretrained=False).eval() for n in ("resnet50_in1k", "dinov2_vitb14")}


def test_box_mask_scaling():
    m = X.box_mask([(0, 0, 512, 1024)])
    assert m.shape == (224, 224)
    assert m[:, :112].all() and not m[:, 112:].any()
    assert X.box_mask([(np.nan, np.nan, np.nan, np.nan)]).sum() == 0


def test_localization_metrics_and_border():
    mask = np.zeros((224, 224), bool)
    mask[50:100, 50:100] = True
    sal = np.zeros((224, 224))
    sal[60, 60] = 1.0
    r = X.localization_metrics(sal, mask)
    assert r["hit"] == 1.0 and r["energy_in"] == 1.0
    sal2 = np.zeros((224, 224))
    sal2[0, 0] = 1.0
    r2 = X.localization_metrics(sal2, mask)
    assert r2["hit"] == 0.0 and r2["energy_in"] == 0.0 and r2["iou50"] == 0.0
    assert X.localization_metrics(np.zeros((224, 224)), mask)["hit"] == 0.0
    assert X.border_energy(sal2) == pytest.approx(1.0)
    assert X.border_energy(np.ones((224, 224))) == pytest.approx(1 - (180 / 224) ** 2, abs=1e-6)


def test_fold_standardization_matches_probe():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(10, 6)).astype(np.float32)
    mu, sd = rng.normal(size=6), rng.uniform(0.5, 2, size=6)
    w, b = rng.normal(size=6), 0.3
    expected = ((f - mu) / sd) @ w + b
    wf, bf = X.fold_standardization(w, b, mu, sd)
    np.testing.assert_allclose(f @ wf + bf, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name,shape", [("resnet50_in1k", (7, 7)), ("dinov2_vitb14", (16, 16))])
def test_gradcam_shapes(models, name, shape):
    cam, logits = X.gradcam(models[name], torch.rand(2, 1, 224, 224))
    assert cam.shape == (2, *shape) and (cam >= 0).all() and logits.shape == (2,)


def test_ig_completeness(models):
    m = models["resnet50_in1k"]
    attr, delta = X.integrated_gradients(m, torch.rand(1, 1, 224, 224), steps=64, chunk=16)
    assert attr.shape == (1, 1, 224, 224)
    assert delta[0] < 0.2  # completude aproximada com soma de Riemann
    ev = X.ig_eval_map(attr)
    assert ev.shape == (1, 224, 224) and (ev >= 0).all()


def test_rollout_is_distribution(models):
    r = X.attention_rollout(models["dinov2_vitb14"], torch.rand(2, 1, 224, 224))
    assert r.shape == (2, 16, 16) and (r >= 0).all()
    # restaura atenção fundida
    assert all(b.attn.fused_attn == models["dinov2_vitb14"].backbone.model.blocks[0].attn.fused_attn
               for b in models["dinov2_vitb14"].backbone.model.blocks)
    with pytest.raises(ValueError):
        X.attention_rollout(models["resnet50_in1k"], torch.rand(1, 1, 224, 224))


@pytest.mark.parametrize("name", ["resnet50_in1k", "dinov2_vitb14"])
def test_cascade_randomizes_everything_top_down(models, name):
    import copy

    m = copy.deepcopy(models[name])
    with torch.no_grad():  # simula pesos treinados: normas deixam de ser 1/0
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    levels = X.randomization_levels(m)
    assert levels[0] == max(levels) and levels[-1] == 0
    changed_by_step = []
    for depth, mr in X.cascade(m, seed=1):
        changed = {n for n, p in mr.named_parameters() if not torch.equal(p, before[n])}
        changed_by_step.append(changed)
    # cumulativo e, no fim, tudo reinicializado; o original intacto
    for a, b in zip(changed_by_step, changed_by_step[1:]):
        assert a <= b
    assert changed_by_step[-1] == set(before)
    assert all(torch.equal(p, before[n]) for n, p in m.named_parameters())
    # o primeiro nível é só a cabeça
    assert changed_by_step[0] == {"head.weight", "head.bias"} or name == "dinov2_vitb14"


def test_select_cases_rules():
    score = np.array([0.95, 0.9, 0.1, 0.05, 0.6, 0.4, 0.51, 0.2])
    y = np.array([1, 0, 1, 0, 1, 0, 0, 1])
    sel = X.select_cases(score, y, thr=0.5, k=1)
    d = {c: i for i, c in sel}
    assert d == {"VP": 0, "FP": 1, "FN": 2, "VN": 3, "limiar": 6}


def test_cluster_bootstrap_mean():
    v = np.array([1, 1, 0, 0, np.nan])
    g = np.array(["a", "a", "b", "c", "c"])
    mean, lo, hi = X.cluster_bootstrap_mean(v, g, n_boot=500)
    assert mean == 0.5 and 0 <= lo <= mean <= hi <= 1


def test_map_similarity():
    a = np.random.default_rng(0).random((32, 32))
    s = X.map_similarity(a, a)
    assert s["spearman"] == pytest.approx(1.0) and s["ssim"] == pytest.approx(1.0)


def test_compact_state_dict_keeps_bn_stats_fp32():
    from rsna_baseline.finetune import compact_state_dict

    m = FineTuneClassifier("resnet50_in1k", pretrained=False)
    m.backbone.model.bn1.running_var.fill_(1e6)  # estoura no fp16
    sd = compact_state_dict(m)
    assert sd["backbone.model.bn1.running_var"].dtype == torch.float32
    assert torch.isfinite(sd["backbone.model.bn1.running_var"]).all()
    assert sd["backbone.model.conv1.weight"].dtype == torch.float16


def test_repair_bn_stats_only_touches_broken_channels():
    m = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.BatchNorm2d(4)).eval()
    xs = [torch.rand(8, 1, 16, 16) for _ in range(4)]
    with torch.no_grad():
        f = torch.cat([m[0](x) for x in xs])
    true_var = f.transpose(0, 1).reshape(4, -1).var(dim=1)
    m[1].running_var.copy_(torch.tensor([float("inf"), 2.0, float("inf"), 3.0]))
    assert X.nonfinite_bn(m) == ["1"]
    fixed = X.repair_bn_stats(m, xs)
    assert fixed == {"1": 2}
    torch.testing.assert_close(m[1].running_var[[0, 2]], true_var[[0, 2]], rtol=1e-4, atol=1e-6)
    assert m[1].running_var[1] == 2.0 and m[1].running_var[3] == 3.0
    assert X.nonfinite_bn(m) == []
