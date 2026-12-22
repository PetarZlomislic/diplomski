"""E5: the probe figures render from a dump."""
import numpy as np

from src.visualise import gate_maps, trust_curve


def dump(tmp_path):
    rng = np.random.default_rng(0)
    cloud = rng.random((6, 8, 8))
    np.savez(tmp_path / "p.npz", modalities=np.array(["optical", "sar"]),
             severities=np.array([0.0, 0.25, 0.5, 0.75]),
             **{f"cloud_frac_s{k}": cloud for k in (1, 2, 3)},
             **{f"gate_map_s{k}": np.stack([1 - cloud, cloud], 1) for k in (1, 2, 3)},
             **{f"attn_optical_s{k}": rng.random((6, 8, 8)) for k in (1, 2, 3)})
    return np.load(tmp_path / "p.npz")


def test_figures_render(tmp_path) -> None:
    z = dump(tmp_path)
    assert gate_maps(z, tmp_path / "g.png", samples=2).stat().st_size > 0
    assert trust_curve(z, tmp_path / "t.png").stat().st_size > 0


def test_nothing_to_draw_without_gate_or_attention(tmp_path) -> None:
    np.savez(tmp_path / "e.npz", modalities=np.array(["optical"]), severities=np.array([0.0]))
    z = np.load(tmp_path / "e.npz")
    assert gate_maps(z, tmp_path / "g.png") is None and trust_curve(z, tmp_path / "t.png") is None
