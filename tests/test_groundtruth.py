"""B3/B4: ground truth saved to disk, identical across repeated saves, boundary share defined."""
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.groundtruth import boundary_share, save


def _dm():
    from hydra import compose, initialize

    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(config_name="config")
    dm = instantiate(cfg.data)
    dm.setup("test")
    return dm


def test_boundary_share() -> None:
    f = np.array([0.0, 0.05, 0.1, 0.5, 0.9, 1.0])
    assert boundary_share(f) == 1 / 6  # only 0.5 is strictly inside (0.1, 0.9)


def test_cloud_ground_truth_is_saved_and_reproducible(tmp_path) -> None:
    dm = _dm()
    deg = instantiate(OmegaConf.load("configs/degradation/cloud.yaml"))
    a = np.load(save(dm, deg, "cloud", [0.25, 0.5], 7, tmp_path / "a", patch=8))
    deg2 = instantiate(OmegaConf.load("configs/degradation/cloud.yaml"))
    b = np.load(save(_dm(), deg2, "cloud", [0.25, 0.5], 7, tmp_path / "b", patch=8))
    assert set(a.files) == set(b.files)
    for k in a.files:
        assert np.array_equal(a[k], b[k]), k
    n = len(a["patch_id"])
    assert a["cloud_frac_s1"].shape[0] == n and a["cloud_bits_s1"].dtype == np.uint8
    side = a["cloud_frac_s1"].shape[-1]
    assert abs(a["cloud_frac_s1"].mean() - 0.5) < 0.05 and side > 0
    unpacked = np.unpackbits(a["cloud_bits_s1"], axis=1)[:, :]  # pixel mask recoverable
    assert abs(unpacked.mean() - 0.5) < 0.02
