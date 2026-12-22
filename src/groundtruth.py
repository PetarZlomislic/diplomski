"""B3/B4: save the exact degradation ground truth to disk.

  python -m src.groundtruth <data_uri> --degradation cloud --severities 0.25 0.5 0.75 1.0

For every test sample and severity, `<out>/groundtruth_<degradation>.npz` holds
    patch_id, seed_s<k>                 the per-(sample, severity) seed that made the corruption
    cloud_frac_s<k>   (n, g, g)         occluded fraction per ViT token          (cloud)
    cloud_bits_s<k>   (n, h*w/8) uint8  the pixel mask, packed with np.packbits  (cloud)
and `boundary_share_s<k>`: the share of tokens with a cloud fraction strictly between 0.1 and
0.9, which a token-level analysis reports separately from clear and fully clouded tokens.
Other degradations save patch_id and seeds only (their parameters are the severity).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.degradations import sample_seed, token_cloud_fraction
from src.evaluate import CONFIG_DIR, degraded_batches

BOUNDARY = (0.1, 0.9)


def boundary_share(frac: np.ndarray) -> float:
    """Share of tokens that are neither clear nor fully clouded."""
    return float(((frac > BOUNDARY[0]) & (frac < BOUNDARY[1])).mean()) if frac.size else 0.0


def save(datamodule, degradation, name: str, severities: list[float], degradation_seed: int,
         out: Path, patch: int = 16, limit: int | None = None) -> Path:
    data: dict[str, np.ndarray] = {}
    for k, s in enumerate(severities):
        ids, fracs, bits = [], [], []
        for batch in degraded_batches(datamodule, degradation, float(s), degradation_seed):
            ids += [str(i) for i in (batch.get("patch_id") or [])]
            mask = getattr(degradation, "last_mask", None)
            if mask is not None and float(s) > 0:
                side = mask.shape[-1]
                grid = side // patch if side % patch == 0 else side // (side // 8)
                fracs.append(token_cloud_fraction(mask, side // grid).reshape(-1, grid, grid)
                             .numpy())
                bits.append(np.packbits(mask.reshape(mask.shape[0], -1).numpy(), axis=1))
            if limit and len(ids) >= limit:
                break
        data["patch_id"] = np.array(ids[:limit])
        data[f"seed_s{k}"] = np.array([sample_seed(degradation_seed, i, float(s))
                                       for i in ids[:limit]], dtype=np.int64)
        if fracs:
            f = np.concatenate(fracs)[:limit]
            data[f"cloud_frac_s{k}"] = f
            data[f"cloud_bits_s{k}"] = np.concatenate(bits)[:limit]
            data[f"boundary_share_s{k}"] = np.array(boundary_share(f))
    data["severities"] = np.array(severities, dtype=float)
    path = out / f"groundtruth_{name}.npz"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_uri")
    ap.add_argument("--degradation", default="cloud")
    ap.add_argument("--severities", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=Path("groundtruth"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    dm = instantiate(OmegaConf.load(CONFIG_DIR / "data" / "streaming.yaml"),
                     data_uri=a.data_uri)
    dm.setup("test")
    deg = instantiate(OmegaConf.load(CONFIG_DIR / "degradation" / f"{a.degradation}.yaml"))
    deg.bind(dm)
    torch.set_grad_enabled(False)
    print(save(dm, deg, a.degradation, a.severities, a.seed, a.out, limit=a.limit))


if __name__ == "__main__":
    main()
