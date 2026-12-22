"""E2 probe: what does the model look at, and does it trust the right modality?

  python -m src.probe run_dir=<run> ckpt=best degradation=cloud severities=[0,0.25,0.5,0.75]

Runs a FIXED probe set (the first `n` test samples, in dataset order, the same for every arm and
checkpoint) through the model at each severity and saves one `probe_<degradation>.npz` in
<run>/probe/ holding, per severity s<k>:
    gate_map_s<k>   (n, M, h, w)  per-token modality weights  (spatial gate only)
    gate_w_s<k>     (n, M)        per-sample mean weights     (any arm with weights)
    attn_<mod>_s<k> (n, g, g)     last-layer class->patch attention (ViT encoders)
    cloud_frac_s<k> (n, h, w)     ground-truth occluded fraction per token (cloud only)
plus `labels`, `patch_id`, `modalities`. Ground truth makes the key question testable: does the
weight on optical fall where the cloud actually is?
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.degradations import token_cloud_fraction
from src.evaluate import CONFIG_DIR, RUN_CONFIG, _to, degraded_batches, resolve_ckpt
from src.models import LitModule

PROBE_N = 512


def _attention(module) -> dict[str, torch.Tensor]:
    """Last-block class-token attention of every ViT encoder, as (B, g, g)."""
    out = {}
    m = module.model
    encs = m.encoders if hasattr(m, "encoders") else {"fused": getattr(m, "encoder", None)}
    for name, enc in encs.items():
        blocks = getattr(enc, "blocks", None)
        a = getattr(blocks[-1], "last_cls_attn", None) if blocks is not None else None
        if a is not None:
            g = enc.grid
            out[name] = a.reshape(a.shape[0], g, g)
    return out


@torch.no_grad()
def probe(run_dir: str, ckpt: str, degradation_cfg, name: str, severities: list[float],
          degradation_seed: int, n: int = PROBE_N) -> Path:
    ckpt_path, rd, _ = resolve_ckpt(ckpt, run_dir)
    run = OmegaConf.load(rd / RUN_CONFIG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = LitModule.load_from_checkpoint(ckpt_path, map_location=device).eval()
    for blk in module.modules():
        if hasattr(blk, "store_attn"):
            blk.store_attn = True
    dm = instantiate(run.cfg.data)
    dm.setup("test")
    degradation = instantiate(degradation_cfg)
    degradation.bind(dm)
    mods = getattr(module.model, "required_modalities", ())
    data: dict[str, np.ndarray] = {"modalities": np.array(mods)}
    for k, s in enumerate(severities):
        acc: dict[str, list] = {}
        seen = 0
        for batch in degraded_batches(dm, degradation, float(s), degradation_seed):
            ids = batch.get("patch_id")
            b = _to(batch, device)
            module(b)
            fusion = module.model.fusion
            parts = {"gate_w": module.model.gate_weights,
                     "gate_map": getattr(fusion, "last_map", None)}
            parts.update({f"attn_{m}": a for m, a in _attention(module).items()})
            mask = getattr(degradation, "last_mask", None)
            grid = next((v.shape[-1] for k2, v in parts.items()
                         if v is not None and k2 in ("gate_map",) or k2.startswith("attn_")), None)
            if mask is not None and float(s) > 0 and grid and mask.shape[-1] % grid == 0:
                parts["cloud_frac"] = token_cloud_fraction(
                    mask, mask.shape[-1] // grid).reshape(mask.shape[0], grid, grid)
            for key, v in parts.items():
                if v is not None:
                    acc.setdefault(key, []).append(v.detach().cpu().numpy())
            acc.setdefault("labels", []).append(batch["label"].cpu().numpy())
            if isinstance(ids, list):
                acc.setdefault("patch_id", []).append(np.array([str(i) for i in ids]))
            seen += batch["label"].shape[0]
            if seen >= n:
                break
        for key, chunks in acc.items():
            arr = np.concatenate(chunks)[:n]
            data[f"{key}_s{k}" if key not in ("labels", "patch_id") else key] = arr
    data["severities"] = np.array(severities, dtype=float)
    path = rd / "probe" / f"probe_{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--degradation", default="cloud")
    ap.add_argument("--severities", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=PROBE_N)
    a = ap.parse_args()
    cfg = OmegaConf.load(CONFIG_DIR / "degradation" / f"{a.degradation}.yaml")
    print(probe(str(a.run_dir), a.ckpt, cfg, a.degradation, a.severities, a.seed, a.n))


if __name__ == "__main__":
    main()
