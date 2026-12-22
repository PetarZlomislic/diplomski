"""Stage 0 E2: the probe saves per-token gate weights and cloud ground truth."""
import numpy as np
from hydra import compose, initialize
from omegaconf import OmegaConf

from src.probe import probe
from src.train import run


def test_probe_saves_gate_map_and_cloud_truth(tmp_path) -> None:
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=[
            "model=gate_spatial", "trainer.max_epochs=1", f"output_dir={tmp_path}",
            "wandb.enabled=false"])
    rd = run(cfg, {"model": "gate_spatial", "data": "dummy"})
    deg = OmegaConf.load("configs/degradation/cloud.yaml")
    path = probe(str(rd), "last", deg, "cloud", [0.0, 0.5], 12345, n=64)
    z = np.load(path)
    assert z["gate_map_s1"].shape[0] == z["labels"].shape[0] > 0 and z["gate_map_s1"].ndim == 4
    assert np.allclose(z["gate_map_s1"].sum(axis=1), 1.0, atol=1e-5)  # softmax over modalities
    assert "cloud_frac_s1" in z and "cloud_frac_s0" not in z
    assert z["cloud_frac_s1"].shape == (z["labels"].shape[0], *z["gate_map_s1"].shape[-2:])
    assert abs(float(z["cloud_frac_s1"].mean()) - 0.5) < 0.05  # exact fraction per sample


def test_vit_records_class_token_attention() -> None:
    import torch

    from src.vit import ViTEncoder

    enc = ViTEncoder({"optical": 12}, ("optical",), dim=32, depth=2, heads=2, init_seed=0)
    for b in enc.blocks:
        b.store_attn = True
    enc(torch.randn(3, 12, 128, 128))
    a = enc.blocks[-1].last_cls_attn
    assert a.shape == (3, 64)  # patches only, cls dropped
    assert torch.all(a >= 0) and float(a.sum(1).max()) <= 1.0 + 1e-5
