"""Stage 0 D3: the R1 degradation-augmented training regime."""
import pytest
import torch
from omegaconf import OmegaConf

from src.augment import TrainDegradation


def batch(n=16):
    g = torch.Generator().manual_seed(0)
    return {"optical": torch.randn(n, 12, 32, 32, generator=g) + 3.0,
            "sar": torch.randn(n, 2, 32, 32, generator=g), "label": torch.zeros(n, 19)}


BOTH = ("optical", "sar")


def test_zero_probabilities_are_the_identity() -> None:
    aug, b = TrainDegradation(p_cloud=0, p_drop_optical=0, p_drop_sar=0), batch()
    out = aug(b, BOTH, step=0)
    assert all(torch.equal(out[k], b[k]) for k in b)


def _same(x, y) -> bool:
    return (x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))


def test_same_seed_and_step_give_the_same_corruption_and_other_steps_differ() -> None:
    b = batch()
    o1, o2 = TrainDegradation(seed=3)(b, BOTH, 5), TrainDegradation(seed=3)(b, BOTH, 5)
    assert all(_same(o1[k], o2[k]) for k in b)
    others = [TrainDegradation(seed=3)(b, BOTH, s) for s in range(6, 16)]
    assert any(not _same(o["optical"], o1["optical"]) or not _same(o["sar"], o1["sar"])
               for o in others)


def test_cloud_fraction_never_exceeds_the_held_out_threshold() -> None:
    aug = TrainDegradation(p_cloud=1.0, p_drop_optical=0, p_drop_sar=0)
    for step in range(20):
        out = aug(batch(8), BOTH, step)
        frac = aug.last["cloud_fraction"]
        assert float(frac.max()) <= 0.5 and float(frac.min()) > 0.0
        occluded = (out["optical"] == 0.0).all(dim=1).float().mean(dim=(1, 2))
        assert torch.allclose(occluded, frac, atol=1e-3)


def test_sar_and_labels_are_untouched_by_cloud() -> None:
    b = batch()
    out = TrainDegradation(p_cloud=1.0, p_drop_optical=0, p_drop_sar=0)(b, BOTH, 0)
    assert torch.equal(out["sar"], b["sar"]) and torch.equal(out["label"], b["label"])


def test_dropout_rates_roughly_match_and_are_capped() -> None:
    aug = TrainDegradation(p_cloud=0.0)
    drops = [aug(batch(2), BOTH, s) for s in range(2000)]
    opt = sum(o["optical"] is None for o in drops) / 2000
    sar = sum(o["sar"] is None for o in drops) / 2000
    assert 0.09 < opt < 0.16 and 0.09 < sar < 0.16
    assert not any(o["optical"] is None and o["sar"] is None for o in drops)
    with pytest.raises(ValueError, match="cap"):
        TrainDegradation(p_drop_optical=0.2, p_drop_sar=0.2)


def test_larger_clouds_are_held_out() -> None:
    with pytest.raises(ValueError, match="held out"):
        TrainDegradation(cloud_max=0.6)


def test_unimodal_arms_only_get_their_own_corruptions() -> None:
    aug = TrainDegradation(p_cloud=1.0)
    for s in range(50):
        o = aug(batch(4), ("optical",), s)  # opt arm: cloud only, never a dropped input
        assert o["optical"] is not None and o["sar"] is not None
        sar_only = aug(batch(4), ("sar",), s)  # sar arm: nothing to corrupt
        assert aug.last == {"cloud_fraction": None, "dropped": None}
        assert sar_only["optical"] is not None


def test_litmodule_builds_the_r1_regime_from_config() -> None:
    from src.models import LitModule

    from hydra import compose, initialize

    with initialize(config_path="../configs", version_base="1.3"):
        c = compose(config_name="config", overrides=["model=late", "train_aug=r1"])
    assert c.train_aug.p_drop_optical + c.train_aug.p_drop_sar <= 0.25
    m = LitModule(OmegaConf.to_container(c.model, resolve=True),
                  OmegaConf.to_container(c.optim, resolve=True), 0.5,
                  train_aug_cfg={**OmegaConf.to_container(c.train_aug), "seed": 0})
    assert m.train_aug is not None
