"""Method M: low-band sampler, MIC count (exact and soft), noun-only prompts, training on the tiny generator."""
import json

import torch
from conftest import TINY_SELF, tiny_cfg

from countsampler.data import ObjectPromptSampler, build_prompt_sampler
from countsampler.novel.losses.mic_count import (
    MICParams,
    masked_symmetric_attention,
    mic_hard_count,
    mic_soft_count,
    otsu_threshold,
)
from countsampler.novel.losses.owl_count import (
    OwlCountCritic,
    OwlParams,
    balanced_rank_hinge,
    gap_count_loss,
    hard_count,
    log_ratio_count_loss,
    pairwise_order_loss,
    select_instances,
)
from countsampler.novel.lowband import LowBandSampler, band_anchor_loss, low_band, split_bands, whiteness_loss
from countsampler.novel.methods.method_m import MICCountMethod
from countsampler.training import SamplerTrainer, load_sampler_checkpoint
from countsampler.utils.config import wrap


def _scene(k, size=4, seed=0):
    """k square objects on a 16x16 grid: their pixels attend to each other; ā is high on them."""
    g = torch.Generator().manual_seed(seed)
    S, a = torch.rand(256, 256, generator=g) * 0.02, torch.rand(256, generator=g) * 0.1
    for j in range(k):
        r0, c0 = 1 + 5 * (j // 3), 1 + 5 * (j % 3)
        idx = torch.tensor([(r0 + y) * 16 + c0 + x for y in range(size) for x in range(size)])
        S[idx[:, None], idx[None]] += 1.0
        a[idx] = 1.0
    return (S / S.sum(-1, keepdim=True))[None], a[None]


P = MICParams(min_samples=3, min_cluster_size=4, min_blob_size=3)


def test_band_split_is_exact_and_gaussian():
    eps = torch.randn(64, 4, 64, 64)
    low, r = split_bands(eps, 4)
    assert torch.allclose(torch.nn.functional.interpolate(low, scale_factor=4, mode="nearest") / 4 + r, eps, atol=1e-5)
    assert abs(low.var().item() - 1.0) < 0.05 and abs(low.mean().item()) < 0.02
    assert torch.allclose(torch.nn.functional.avg_pool2d(r, 4), torch.zeros_like(low), atol=1e-5)


def test_lowband_sampler_identity_at_init_and_ignores_text():
    s = LowBandSampler()
    eps, n = torch.randn(3, 4, 64, 64), torch.tensor([1, 5, 10])
    assert torch.allclose(s(eps, n), eps, atol=1e-5)
    assert torch.allclose(s(eps, n, torch.randn(3, 1280)), s(eps, n), atol=1e-6)
    with torch.no_grad():
        s.conv_out.weight.normal_(std=0.1)
    z = s(eps, n)
    assert not torch.allclose(z[1], s(eps[1:2], torch.tensor([2]))[0])          # depends on n
    _, r_z = split_bands(z, 4)
    assert torch.allclose(r_z, split_bands(eps, 4)[1], atol=1e-5)                # fine detail untouched
    lz, le = low_band(z, 4), low_band(eps, 4)                                      # moments kept
    assert torch.allclose(lz.std(dim=(-2, -1)), le.std(dim=(-2, -1)), atol=1e-4)
    assert torch.allclose(lz.mean(dim=(-2, -1)), le.mean(dim=(-2, -1)), atol=1e-4)
    assert band_anchor_loss(eps[:, None], eps, 4, 0.5).item() == 0.0


def test_otsu_separates_bimodal():
    x = torch.cat([torch.rand(1, 200) * 0.2, 0.8 + torch.rand(1, 56) * 0.2], dim=1)
    thr = otsu_threshold(x)[0].item()
    fg = x[0] > thr
    assert fg[200:].all() and fg[:200].sum() <= 3   # the gap's first bin sits at the low mode's top edge


def test_hard_and_soft_count_agree_with_truth():
    for k in (1, 3, 5):
        S, a = _scene(k)
        fg = a > otsu_threshold(a)[:, None]
        W = masked_symmetric_attention(S, fg)
        hard = mic_hard_count(W, (16, 16), P)
        assert int(hard["count"]) == k
        soft = mic_soft_count(W, fg, hard["eps"].float(), P)
        assert abs(float(soft["k_hat"]) - k) < 0.2


def test_soft_count_gradient_reaches_attention():
    S, a = _scene(3)
    S.requires_grad_(True)
    fg = a > otsu_threshold(a)[:, None]
    W = masked_symmetric_attention(S, fg)
    soft = mic_soft_count(W, fg, mic_hard_count(W, (16, 16), P)["eps"].float(), P)
    soft["k_hat"].sum().backward()
    assert torch.isfinite(S.grad).all()


def test_object_prompts_have_no_number():
    cfg = wrap({"n_max": 10, "objects": ["apple"], "heldout_objects": ["banana"], "counts": [5],
                "object_template": "{object}", "plural": True, "prompt_mode": "object"})
    ps = build_prompt_sampler(cfg)
    assert isinstance(ps, ObjectPromptSampler)
    st = ps.sample(1)
    assert st.counts == [5] and ps.prompt(5, st.color, st.shape) == ("apples", "apples")
    assert ps.prompt(1, "", "apple") == ps.prompt(9, "", "apple")


def _m_cfg(tmp_path, extra=()):
    return tiny_cfg("method_m.yaml", tmp_path, [
        "method.owl.enable=false", "method.stages=[{start: 0, terms: [anc_low]}]",
        f"method.mic.self_layer={TINY_SELF}", "method.mic.min_foreground=2", "train.counts_per_eps=2",
        "data.counts=[2,3]", "train.save_train_images_every=2", "train.steps=2", "train.preview.every=2",
        "train.preview.seeds=[0]", "train.preview.counts=[3]", "train.preview.objects=[apple, banana]",
        "generator.timesteps=[999, 499]", *extra])


def test_method_m_trains_and_saves_images(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.mic.mode=loss", "method.weights.cnt=1.0",
                            "method.stages=[{start: 0, terms: [cnt, anc_low]}]"])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "run")
    try:
        assert trainer.method.cross_layers and isinstance(trainer.sampler, LowBandSampler)
        w0 = trainer.sampler.conv_out.weight.detach().clone()
        logs = trainer.train_step()
        assert logs["skipped"] == 0 and torch.isfinite(torch.tensor(logs["loss/total"]))
        assert "M/k_soft" in logs and "M/k_hard" in logs and "geom/d_low_max" in logs
        assert not torch.equal(w0, trainer.sampler.conv_out.weight)
        trainer.fit()
    finally:
        tiny_gen.unwatch()
    run = tmp_path / "run"
    assert (run / "train_images" / "step_000002.png").exists()
    meta = json.loads((run / "train_images" / "step_000002.json").read_text())
    assert meta["images"][0]["prompt"] == "apples" and "mic_hard" in meta["images"][0]
    assert (run / "previews" / "step_000002_banana.png").exists()
    assert (run / "curves.png").exists()
    sampler, _ = load_sampler_checkpoint(run / "sampler_last.pt")
    assert isinstance(sampler, LowBandSampler)


def test_fixed_seeds_reuse_the_preview_noise(tiny_gen, tmp_path):
    trainer = SamplerTrainer(_m_cfg(tmp_path, ["train.fixed_seeds=[2]"]), generator=tiny_gen, out_dir=tmp_path / "fx")
    tiny_gen.unwatch()
    e = torch.randn(1, *tiny_gen.latent_shape, generator=torch.Generator().manual_seed(2))
    assert torch.equal(trainer._sample_eps(2), torch.cat([e, e]))


# ------------------------------------------------------------------------------ OWLv2 count (offline, fake detector)
def _fake_owl():
    """Real selection + rank hinge, fake detector: 4 quadrant boxes whose logit = 8 * mean brightness."""
    c = OwlCountCritic.__new__(OwlCountCritic)
    c.p = OwlParams(threshold=0.5, margin=0.5)
    quad = torch.tensor([[0, 0, .5, .5], [.5, 0, 1, .5], [0, .5, .5, 1], [.5, .5, 1, 1]])

    def detect(images, nouns):
        h, w = images.shape[-2:]
        q = [images[:, :, :h // 2, :w // 2], images[:, :, :h // 2, w // 2:],
             images[:, :, h // 2:, :w // 2], images[:, :, h // 2:, w // 2:]]
        z = torch.stack([8 * x.mean(dim=(1, 2, 3)) for x in q], dim=1)          # [B, 4]
        return z, quad.to(images.device).expand(images.shape[0], -1, -1)
    c.detect = detect
    return c


def test_select_instances_drops_group_boxes_duplicates_and_specks():
    p = OwlParams(threshold=0.2, min_area=0.005)
    boxes = torch.tensor([[0.0, 0.0, 0.3, 0.3], [0.4, 0.0, 0.7, 0.3], [0.0, 0.5, 0.3, 0.8],   # 3 objects
                          [0.0, 0.0, 0.75, 0.35],                                             # group box of 2
                          [0.05, 0.05, 0.25, 0.25],                                           # nested duplicate
                          [0.9, 0.9, 0.93, 0.93]])                                            # speck
    scores = torch.tensor([0.7, 0.6, 0.5, 0.8, 0.4, 0.6])
    keep = select_instances(scores, boxes, p)
    assert keep.tolist() == [0, 1, 2]


def test_hard_count_matches_the_critic():
    """hard_count on stored detections gives the critic's own hard count, and moves with the threshold."""
    c = _fake_owl()
    img = torch.full((1, 3, 32, 32), -1.0)
    img[:, :, :16, :] = 1.0                         # two bright quadrants: two objects
    r = c.count_loss(img, ["apple"], torch.zeros(1, dtype=torch.long))
    z, boxes = c.detect(img, ["apple"])
    assert hard_count(z[0], boxes[0], c.p) == int(r["hard"][0]) == 2
    assert hard_count(z[0], boxes[0], OwlParams(threshold=0.9999999)) == 0


def test_random_views_identity_shape_and_gradient():
    from countsampler.novel.losses.owl_count import ViewParams, apply_view, draw_views

    x = torch.rand(2, 3, 32, 32) * 2 - 1
    ident = {"zoom": 1.0, "ox": 0.0, "oy": 0.0, "flip": False, "blur": 0.0, "noise_std": 0.0, "noise_seed": 0}
    assert torch.allclose(apply_view(x, ident), x)
    flip = dict(ident, flip=True)
    assert torch.allclose(apply_view(x, flip), x.flip(-1), atol=1e-5)
    vs = draw_views(4, ViewParams(), torch.Generator().manual_seed(0))
    assert vs == draw_views(4, ViewParams(), torch.Generator().manual_seed(0))      # reproducible
    xg = x.clone().requires_grad_(True)
    for v in vs:
        y = apply_view(xg, v)
        assert y.shape == x.shape and torch.isfinite(y).all()
        y.square().mean().backward()
    assert xg.grad is not None and float(xg.grad.norm()) > 0


def test_owl_rank_hinge_and_gradient():
    c = _fake_owl()
    img = torch.full((1, 3, 32, 32), -1.0)
    img[:, :, :16, :16] = 1.0                       # one bright quadrant: logit 8 (one object), others -8
    img.requires_grad_(True)
    r = c.count_loss(img, ["apple"], torch.tensor([1]))
    assert int(r["hard"][0]) == 1 and float(r["loss"][0].detach()) == 0.0
    r = c.count_loss(img, ["apple"], torch.tensor([2]))
    assert float(r["loss"][0].detach()) > 0
    r["loss"].sum().backward()
    assert torch.isfinite(img.grad).all() and img.grad.abs().sum() > 0      # pushes a dark quadrant up


def test_method_m_trains_on_owl_with_mic_logged_only(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.stages=[{start: 0, terms: [det, anc_low]}]", "method.mic.mode=log"])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "owl",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        w0 = trainer.sampler.conv_out.weight.detach().clone()
        logs = trainer.train_step()
        assert logs["skipped"] == 0 and "OWL/k_hard" in logs and "M/k_hard" in logs and "MIC_minus_OWL" in logs
        assert not torch.equal(w0, trainer.sampler.conv_out.weight)
        trainer.save_train_images("t")
        trainer.preview("p")
    finally:
        tiny_gen.unwatch()
    meta = json.loads((tmp_path / "owl" / "train_images" / "t.json").read_text())
    assert "owl_hard" in meta["images"][0] and "mic_hard" in meta["images"][0]
    assert json.loads((tmp_path / "owl" / "previews" / "p_apple.json").read_text())[0].keys() >= {"baseline", "sampler"}


def test_mic_log_mode_has_no_gradient(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.mic.mode=log"])
    m = MICCountMethod(cfg, tiny_gen)
    try:
        tiny_gen.watch(m.attention_request())
        z = torch.randn(2, *tiny_gen.latent_shape, requires_grad=True)
        enc = tiny_gen.encode_prompts(["apples", "apples"])
        out = tiny_gen.unroll(z, enc, [999, 499], capture=True)[-1]
        from countsampler.novel.methods import FlatBatch
        batch = FlatBatch(["apples"] * 2, ["apples"] * 2, ["", ""], ["apple"] * 2, torch.tensor([2, 3]), torch.tensor([0, 1]))
        terms, _ = m.method_terms(out, batch, 0)
        assert not terms["cnt"].requires_grad
    finally:
        tiny_gen.unwatch()


def test_deeper_count_mlp_and_identity_at_init():
    s = LowBandSampler(channels=128, dilations=(1, 2, 4, 1), cond_layers=4, cond_hidden=256, cond_dim=256)
    linears = [m for m in s.cond_mlp if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 4 and linears[0].in_features == 66 and linears[-1].out_features == 256
    eps = torch.randn(2, 4, 64, 64)
    assert torch.allclose(s(eps, torch.tensor([3, 9])), eps, atol=1e-5)
    assert 1_000_000 < sum(p.numel() for p in s.parameters()) < 1_200_000


def test_objects_file_split_and_counts():
    cfg = wrap({"n_max": 10, "prompt_mode": "object", "objects_file": "configs/objects/countable_objects.json",
                "object_template": "{object}", "plural": True})
    train, held = build_prompt_sampler(cfg, "train"), build_prompt_sampler(cfg, "heldout")
    assert len(train.objects) == 20 and len(held.objects) == 20 and not set(train.objects) & set(held.objects)
    assert train.counts == list(range(1, 11)) and "apple" in held.objects
    assert OwlCountCritic.query("apple") == "a photo of an apple" and OwlCountCritic.query("bus") == "a photo of a bus"


def test_cosine_schedule():
    from countsampler.training.sampler_trainer import lr_lambda
    f = lr_lambda("cosine", 10, 110, 0.1)
    assert abs(f(0) - 0.1) < 1e-9 and abs(f(9) - 1.0) < 1e-9 and abs(f(10) - 1.0) < 1e-9
    assert abs(f(60) - 0.55) < 1e-9 and abs(f(110) - 0.1) < 1e-9




def test_object_templates_are_drawn_per_prompt_set():
    base = {"prompt_mode": "object", "n_max": 10, "objects": ["apple", "dog"], "object_template": "{count} {object}"}
    one = ObjectPromptSampler(wrap(base), seed=3)
    assert {one.sample(2).template for _ in range(20)} == {"{count} {object}"}
    tpls = ["{count} {object}", "a photo of {count} {object}", "{count} {object} on a table"]
    many = ObjectPromptSampler(wrap({**base, "object_templates": tpls}), seed=3)
    drawn = [many.sample(2) for _ in range(60)]
    assert {ps.template for ps in drawn} == set(tpls)
    ps = next(ps for ps in drawn if ps.template == tpls[2])
    assert many.prompt(5, "", ps.shape, ps.template)[0] == f"five {many.noun(ps.shape)} on a table"
    import pytest
    with pytest.raises(ValueError):
        ObjectPromptSampler(wrap({**base, "object_templates": ["a photo of {object}"]}), seed=0)

def test_build_optimizer():
    import pytest
    from countsampler.training.sampler_trainer import build_optimizer
    w = [torch.nn.Parameter(torch.zeros(3))]
    assert isinstance(build_optimizer(wrap({"lr": 1e-3}), w), torch.optim.AdamW)
    o = build_optimizer(wrap({"lr": 1e-3, "optimizer": "rmsprop"}), w)
    assert isinstance(o, torch.optim.RMSprop) and o.defaults["momentum"] == 0.0
    with pytest.raises(ValueError):
        build_optimizer(wrap({"lr": 1e-3, "optimizer": "sgd"}), w)

# ------------------------------------------------------------------------------ run-2 losses
def test_log_ratio_count_loss_is_symmetric_in_log_space():
    n = torch.tensor([10.0, 1.0, 5.0])
    k = torch.tensor([2.0, 15.0, 5.0], requires_grad=True)
    l = log_ratio_count_loss(k, n, c=0.5, kappa=0.5)
    assert float(l[2]) == 0.0
    l[:2].sum().backward()
    g = k.grad.abs()
    assert abs(float(g[0]) - 0.5 / 2.5) < 1e-5 and abs(float(g[1]) - 0.5 / 15.5) < 1e-5   # under-count pushed ~6x harder


def test_boundary_hinge_zero_only_when_count_right_with_margin():
    c = _fake_owl()
    img = torch.full((1, 3, 32, 32), -1.0)
    img[:, :, :16, :16] = 1.0                                   # one strong box, three strongly negative
    r1 = c.count_loss(img, ["apple"], torch.tensor([1]))
    r2 = c.count_loss(img, ["apple"], torch.tensor([2]))
    assert float(r1["bnd"][0].detach()) == 0.0 and float(r2["bnd"][0].detach()) > 0
    assert r1["soft_grad"].requires_grad is False or r1["soft_grad"].grad_fn is not None


def test_pairwise_order_loss_and_its_gradient():
    k = torch.tensor([3.0, 3.0, 2.0, 8.0], requires_grad=True)
    n = torch.tensor([2, 8, 2, 8])
    grp = torch.tensor([0, 0, 1, 1])
    loss, pairs = pairwise_order_loss(k, n, grp, gamma=0.5)
    assert pairs.shape == (2, 2) and float(loss) > 0              # group 0 is flat -> penalised
    loss.backward()
    assert k.grad[1] < 0 < k.grad[0] and k.grad[2] == 0 and k.grad[3] == 0   # group 1 already ordered enough


def test_whiteness_loss_small_for_real_noise_large_for_smooth():
    torch.manual_seed(0)
    real, _ = whiteness_loss(torch.randn(32, 1, 4, 64, 64), 4)
    smooth = torch.nn.functional.interpolate(torch.randn(32, 4, 8, 8), size=(64, 64), mode="bilinear")
    paint, _ = whiteness_loss(smooth[:, None].requires_grad_(), 4)
    assert float(real) < 1.0 < float(paint)
    paint.backward()


def test_run2_objective_trains_with_separate_gradient_budgets(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.stages=[{start: 0, terms: [ocnt, bnd, pair, white, anc_low]}]",
                            "method.weights.ocnt=1.0", "method.weights.bnd=0.25", "method.weights.pair=1.0",
                            "method.weights.white=0.1", "method.weights.anc_low=10.0", "method.mic.mode=log",
                            "train.reg_grad=separate"])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "r2",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        w0 = trainer.sampler.conv_out.weight.detach().clone()
        logs = trainer.train_step()
        for _ in range(2):
            logs = trainer.train_step()
    finally:
        tiny_gen.unwatch()
    assert logs["skipped"] == 0 and "OWL/pair_acc" in logs and "reg_grad_norm" in logs
    assert {"loss/ocnt", "loss/bnd", "loss/pair", "loss/white"} <= set(logs)
    assert not torch.equal(w0, trainer.sampler.conv_out.weight)


def test_balanced_rank_hinge_zero_at_exact_n_and_equal_sided():
    u = torch.tensor([2.0, 1.8, 1.5, -1.0, -2.0], requires_grad=True)
    assert balanced_rank_hinge(u, 3).item() == 0.0                    # exactly 3 with margin
    loss = balanced_rank_hinge(u, 1)                                   # 2 extra boxes
    loss.backward()
    assert u.grad[0] == 0 and u.grad[1] > 0 and u.grad[2] > 0          # extras pushed down, even confident ones
    assert torch.isclose(u.grad[1], u.grad[2])
    # one extra box or ten: the push on the "extra" side has the same total size
    many = torch.tensor([2.0] * 11 + [-2.0])
    assert torch.isclose(balanced_rank_hinge(many, 1), balanced_rank_hinge(torch.tensor([2.0, 2.0, -2.0]), 1))


def test_gap_count_loss_prefers_the_drop_after_n():
    u = torch.tensor([2.0, 1.9, 1.8, -1.0, -1.1], requires_grad=True)
    good, gk = gap_count_loss(u, 3)
    assert gk == 3
    bad, _ = gap_count_loss(u, 2)
    assert good < bad
    bad.backward()
    assert u.grad[1] < 0 and u.grad[2] > 0          # raise box 2, lower box 3 to move the drop to after 2
    # all boxes requested: the drop to the floor is the gap, no crash
    l_all, gk_all = gap_count_loss(torch.tensor([1.0, 0.9]), 2)
    assert gk_all == 2 and torch.isfinite(l_all)
    l_more, _ = gap_count_loss(torch.tensor([1.0, 0.9]), 5)
    assert torch.isfinite(l_more)


def test_per_image_gradient_normalisation(tiny_gen, tmp_path):
    for mode in ("separate", "joint"):
        cfg = _m_cfg(tmp_path, ["method.stages=[{start: 0, terms: [ocnt, bnd, pair, white, anc_low]}]",
                                "method.weights.ocnt=1.0", "method.weights.bnd=0.25", "method.weights.pair=1.0",
                                "method.weights.white=0.1", "method.weights.anc_low=10.0", "method.mic.mode=log",
                                f"train.reg_grad={mode}", "train.per_image_grad=true"])
        trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / f"pi_{mode}",
                                 method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
        try:
            w0 = trainer.sampler.conv_out.weight.detach().clone()
            for _ in range(3):
                logs = trainer.train_step()
        finally:
            tiny_gen.unwatch()
        assert logs["skipped"] == 0 and "zgrad_norm_median" in logs and "zgrad_norm_ratio" in logs
        assert not torch.equal(w0, trainer.sampler.conv_out.weight)


def test_count_in_prompt_is_the_samplers_n(tiny_gen, tmp_path):
    from countsampler.data.prompts import NUMBER_WORDS
    cfg = _m_cfg(tmp_path, ['data.object_template="{count} {object}"'])
    s = build_prompt_sampler(cfg.data)
    assert s.prompt(1, "", "apple") == ("one apple", "apple")
    assert s.prompt(5, "", "wine glass") == ("five wine glasses", "wine glasses")
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "cp",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    sets = [trainer.prompts.sample(trainer.J) for _ in range(3)]
    batch = trainer._flat_batch(sets)
    for p, n in zip(batch.prompts, batch.counts.tolist()):
        assert p.split()[0] == NUMBER_WORDS[n]            # the text number is exactly the n the sampler gets


def test_run3_objective_rank_term_trains(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.stages=[{start: 0, terms: [rank, pair, white, anc_low]}]",
                            "method.weights.rank=1.0", "method.weights.pair=0.5", "method.weights.white=0.1",
                            "method.weights.anc_low=10.0", "method.mic.mode=log", "train.reg_grad=separate",
                            "train.per_image_grad=true", 'data.object_template="{count} {object}"'])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "r3",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        w0 = trainer.sampler.conv_out.weight.detach().clone()
        for _ in range(3):
            logs = trainer.train_step()
    finally:
        tiny_gen.unwatch()
    assert logs["skipped"] == 0 and "loss/rank" in logs and logs["loss/rank"] >= 0
    recs = [json.loads(line) for line in (tmp_path / "r3" / "per_image.jsonl").read_text().splitlines()]
    assert len(recs) == 3 * trainer.accum * trainer.J * trainer.eps_per_micro
    assert {"step", "object", "n", "k_hard", "rank", "ocnt", "u_n", "u_n1"} <= set(recs[0])
    assert not torch.equal(w0, trainer.sampler.conv_out.weight)


def test_count_weights_sampling():
    from countsampler.data.prompts import ObjectPromptSampler
    s = ObjectPromptSampler(wrap({"n_max": 10, "objects": ["apple"], "counts": [1, 10],
                                  "count_weights": [1.0, 9.0]}), seed=0)
    firsts = [s.sample(1).counts[0] for _ in range(400)]
    assert 0.8 < firsts.count(10) / 400 < 0.97
    pair = s.sample(2).counts
    assert sorted(pair) == [1, 10]                       # without replacement


def test_v4_seed_pool_ema_and_loss_weighted_step(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.stages=[{start: 0, terms: [rank, pair, white, anc_low]}]",
                            "method.weights.rank=1.0", "method.weights.pair=0.5", "method.weights.white=0.1",
                            "method.weights.anc_low=10.0", "method.mic.mode=log", "train.reg_grad=separate",
                            "train.per_image_grad=loss", "train.ema_decay=0.9",
                            "train.seed_pool={start: 1000, initial: 4, grow_every: 2, grow_by: 2}",
                            'data.object_template="{count} {object}"'])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "v4",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        assert trainer.pool_size() == 4
        for _ in range(4):
            logs = trainer.train_step()
        assert trainer.pool_size() == 4 + 2 * (4 // 2)
        assert logs["skipped"] == 0
        raw = trainer.sampler.conv_out.weight.detach().clone()
        ema = trainer.ema.conv_out.weight.detach().clone()
        assert not torch.equal(raw, ema)                 # the average lags the raw weights
        trainer.save(tmp_path / "v4" / "ck.pt")
        s, ck = load_sampler_checkpoint(tmp_path / "v4" / "ck.pt")
        assert torch.allclose(s.conv_out.weight, ema.cpu()) and "raw_state_dict" in ck
        t2 = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "v4b",
                            method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
        t2.load(tmp_path / "v4" / "ck.pt")
        assert torch.allclose(t2.sampler.conv_out.weight, raw) and torch.allclose(t2.ema.conv_out.weight, ema)
    finally:
        tiny_gen.unwatch()


def test_patch_sampler_identity_coarse_only_and_trains(tiny_gen, tmp_path):
    from countsampler.novel.patch_sampler import PatchTransformerSampler
    s = PatchTransformerSampler(latent_channels=4, patch=8, pool=4, width=64, depth=2, heads=4, cond_hidden=64)
    eps = torch.randn(3, 4, 32, 32)
    n = torch.tensor([1, 5, 10])
    assert torch.allclose(s(eps, n), eps, atol=1e-5)         # zero-init: z = ε (moment matching: up to rounding)
    opt = torch.optim.Adam(s.parameters(), 1e-2)
    for _ in range(3):
        loss = (s(eps, n) * torch.randn_like(eps)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    d = s(eps, n) - eps
    low, rest = split_bands(d, 4)
    assert rest.abs().max() < 1e-5 and low.abs().max() > 0  # writes the coarse band only
    cfg = _m_cfg(tmp_path, ["sampler.type=patch", "sampler.width=64", "sampler.depth=2", "sampler.cond_hidden=64",
                            "method.stages=[{start: 0, terms: [rank, white, anc_low]}]", "method.weights.rank=1.0",
                            "method.weights.white=0.1", "method.weights.anc_low=10.0", "method.mic.mode=log",
                            "train.reg_grad=separate", "train.per_image_grad=loss", "train.ema_decay=0.9"])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "patch",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        for _ in range(3):
            logs = trainer.train_step()
        trainer.save(tmp_path / "patch" / "ck.pt")
    finally:
        tiny_gen.unwatch()
    assert logs["skipped"] == 0
    s2, _ = load_sampler_checkpoint(tmp_path / "patch" / "ck.pt")
    assert type(s2).__name__ == "PatchTransformerSampler"


def test_shortcut_penalties_catch_n_ignoring_and_noise_ignoring_edits(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["method.mic.mode=log"])
    m = MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl())
    torch.manual_seed(0)
    H = tiny_gen.latent_shape[-1]
    eps = torch.randn(3, 4, H, H)
    counts = torch.tensor([[1, 9], [2, 8], [3, 7]])
    pattern = torch.randn(1, 1, 4, H // 4, H // 4).repeat_interleave(4, -1).repeat_interleave(4, -2)
    same = eps[:, None] + pattern.expand(3, 2, -1, -1, -1)          # one edit for every noise and every n
    t1, l1 = m.shortcut_terms(same, eps, counts)
    t1b, l1b = m.shortcut_terms(same, eps, counts)                   # second call: running means exist
    assert l1["shortcut/ndiff_cos"] > 0.99 and t1["ndiff"] > 0.1
    assert l1b["shortcut/shared_cos"] > 0.99 and t1b["shared"] > 0.5
    m2 = MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl())
    rnd = eps[:, None] + torch.randn(3, 2, 4, H // 4, H // 4).repeat_interleave(4, -1).repeat_interleave(4, -2)
    m2.shortcut_terms(rnd, eps, counts)
    t2, l2 = m2.shortcut_terms(eps[:, None] + torch.randn(3, 2, 4, H // 4, H // 4).repeat_interleave(4, -1)
                               .repeat_interleave(4, -2), eps, counts)
    assert abs(l2["shortcut/ndiff_cos"]) < 0.3 and float(t2["ndiff"]) < 1e-3 and float(t2["shared"]) < 0.1
    z = same.clone().requires_grad_(True)
    t3, _ = m.shortcut_terms(z, eps, counts)
    (t3["ndiff"] + t3["shared"]).backward()
    assert z.grad.abs().sum() > 0


def test_patch_sampler_rel_positions_train(tiny_gen, tmp_path):
    cfg = _m_cfg(tmp_path, ["sampler.type=patch", "sampler.width=64", "sampler.depth=2", "sampler.cond_hidden=64",
                            "sampler.pos=rel", "sampler.qk_norm=true",
                            "method.stages=[{start: 0, terms: [rank, white, anc_low, ndiff, shared]}]",
                            "method.weights.rank=1.0", "method.weights.white=0.1", "method.weights.anc_low=10.0",
                            "method.weights.ndiff=1.0", "method.weights.shared=1.0", "method.mic.mode=log",
                            "train.reg_grad=separate", "train.per_image_grad=loss"])
    trainer = SamplerTrainer(cfg, generator=tiny_gen, out_dir=tmp_path / "rel",
                             method=MICCountMethod(cfg, tiny_gen, owl_critic=_fake_owl()))
    try:
        for _ in range(3):
            logs = trainer.train_step()
    finally:
        tiny_gen.unwatch()
    assert logs["skipped"] == 0 and "shortcut/edit_size" in logs
    assert trainer.sampler.rel is not None and trainer.sampler.pos_mode == "rel"
