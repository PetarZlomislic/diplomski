"""Stage 0 D1: ViT-S/16 encoder and SSL4EO-S12 weight adaptation."""
from pathlib import Path

import pytest
import torch

from src.vit import S2_B10_INDEX, ViTEncoder, resize_pos_embed, ssl4eo_kernel

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
S2 = WEIGHTS / "B13_vits16_mae_ep99_enc.pth"
S1 = WEIGHTS / "B2_vits16_mae_ep99_enc.pth"
BANDS = {"optical": 12, "sar": 2}
needs_weights = pytest.mark.skipif(not (S2.exists() and S1.exists()),
                                   reason="SSL4EO-S12 checkpoints not in weights/")


def small(modalities, **kw) -> ViTEncoder:  # tiny random model: fast structural tests
    return ViTEncoder(BANDS, modalities, dim=32, depth=2, heads=2, init_seed=0, **kw)


def test_forward_shape_resizes_120_to_8x8_tokens() -> None:
    enc = small(("optical",))
    out = enc(torch.randn(2, 12, 120, 120))
    assert out.shape == (2, 32, 8, 8) and enc.out_dim == 32


def test_early_encoder_takes_14_channels() -> None:
    enc = small(("optical", "sar"))
    assert enc.patch_embed.proj.in_channels == 14
    assert enc(torch.randn(1, 14, 128, 128)).shape == (1, 32, 8, 8)


def test_random_init_is_seeded_and_private() -> None:
    a, b = small(("sar",)), small(("sar",))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_resize_pos_embed_keeps_cls_and_identity() -> None:
    pos = torch.randn(1, 1 + 14 * 14, 8)
    out = resize_pos_embed(pos, 8)
    assert out.shape == (1, 65, 8) and torch.equal(out[:, 0], pos[:, 0])
    assert torch.equal(resize_pos_embed(pos, 14), pos)


def test_ssl4eo_kernel_rejects_wrong_band_count() -> None:
    with pytest.raises(ValueError):
        ssl4eo_kernel({"patch_embed.proj.weight": torch.zeros(4, 12, 16, 16)}, "optical")
    with pytest.raises(ValueError):
        ssl4eo_kernel({"patch_embed.proj.weight": torch.zeros(4, 3, 16, 16)}, "sar")


@needs_weights
def test_pretrained_s2_drops_b10_and_loads_every_encoder_weight() -> None:
    state = torch.load(S2, map_location="cpu", weights_only=True)
    enc = ViTEncoder(BANDS, ("optical",), pretrained={"optical": str(S2)})
    k = enc.patch_embed.proj.weight
    assert k.shape == (384, 12, 16, 16)
    keep = [i for i in range(13) if i != S2_B10_INDEX]
    assert torch.equal(k, state["patch_embed.proj.weight"][:, keep])
    for name, p in enc.named_parameters():
        if name not in ("patch_embed.proj.weight", "pos_embed"):
            assert torch.equal(p, state[name]), name
    assert enc.pos_embed.shape == (1, 65, 384)
    assert torch.equal(enc.pos_embed[:, 0], state["pos_embed"][:, 0])


@needs_weights
def test_pretrained_early_kernels_are_concatenated_and_halved() -> None:
    s2 = torch.load(S2, map_location="cpu", weights_only=True)
    s1 = torch.load(S1, map_location="cpu", weights_only=True)
    enc = ViTEncoder(BANDS, ("optical", "sar"), pretrained={"optical": str(S2), "sar": str(S1)})
    k = enc.patch_embed.proj.weight
    assert k.shape == (384, 14, 16, 16)
    assert torch.equal(k[:, 12:], s1["patch_embed.proj.weight"] * 0.5)
    assert torch.equal(k[:, :12], ssl4eo_kernel(s2, "optical") * 0.5)


@needs_weights
def test_pretrained_forward_on_both_streams_is_finite() -> None:
    for mod, c in BANDS.items():
        enc = ViTEncoder(BANDS, (mod,), pretrained={mod: str(S2 if mod == "optical" else S1)})
        out = enc.eval()(torch.randn(2, c, 120, 120))
        assert out.shape == (2, 384, 8, 8) and torch.isfinite(out).all()


def test_missing_weights_without_repo_explain_the_fix(monkeypatch) -> None:
    from src.vit import resolve_weights

    monkeypatch.delenv("WEIGHTS_REPO", raising=False)
    with pytest.raises(FileNotFoundError, match="WEIGHTS_REPO"):
        resolve_weights("weights/does-not-exist.pth")


def test_missing_weights_come_from_the_hub_repo(monkeypatch, tmp_path) -> None:
    import huggingface_hub

    got = {}
    monkeypatch.setenv("WEIGHTS_REPO", "me/ssl4eo")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, **kw: got.update(repo=repo, name=name, **kw) or "x.pth")
    from src.vit import resolve_weights

    assert resolve_weights("weights/not-on-disk.pth") == "x.pth"
    assert got["repo"] == "me/ssl4eo" and got["name"] == "not-on-disk.pth"
    assert got["repo_type"] == "dataset"
