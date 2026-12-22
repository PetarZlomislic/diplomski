"""Training-time degradation augmentation: the R1 regime (Stage 0 D3).

R0 trains on clean data. R1 trains on batches in which, with total probability 0.5, one
corruption is applied; the held-out corruptions below never appear in training, so the
evaluation measures transfer to unseen degradations, not memorisation of the training ones.

    cloud          per sample, w.p. p_cloud: occlude a fraction ~ U(0, cloud_max] of the optical
                   image (same blob mask as the evaluation cloud, fill 0 = band mean)
    drop_optical   per BATCH, w.p. p_drop_optical: optical is None
    drop_sar       per BATCH, w.p. p_drop_sar: SAR is None
    HELD OUT       cloud fraction > cloud_max, all speckle, cross_modal_conflict

Dropout is per batch because the models take None as "modality absent" for a whole batch (the
evaluation does the same). The dropout total p_drop_optical + p_drop_sar is capped at 0.25 so
fusion arms keep seeing both modalities in at least three batches of four.

Each arm only gets corruptions of modalities it uses: `opt` sees cloud only (dropping its sole
input leaves nothing to learn from), `sar` is never augmented, fusion arms get all three.
Randomness comes from (seed, step), independent of the data order and of the model.
"""
import torch

from src.degradations import cloud_mask

DROPOUT_CAP = 0.25
CLOUD_HELD_OUT_ABOVE = 0.5


class TrainDegradation:
    def __init__(self, seed: int = 0, p_cloud: float = 0.25, p_drop_optical: float = 0.125,
                 p_drop_sar: float = 0.125, cloud_max: float = CLOUD_HELD_OUT_ABOVE):
        if p_drop_optical + p_drop_sar > DROPOUT_CAP + 1e-9:
            raise ValueError(f"dropout probability {p_drop_optical + p_drop_sar} exceeds the "
                             f"cap {DROPOUT_CAP}")
        if not 0.0 < cloud_max <= CLOUD_HELD_OUT_ABOVE:
            raise ValueError(f"cloud_max {cloud_max} must be in (0, {CLOUD_HELD_OUT_ABOVE}]: "
                             "larger clouds are held out")
        if not 0.0 <= p_cloud <= 1.0:
            raise ValueError("p_cloud must be a probability")
        self.seed, self.p_cloud = seed, p_cloud
        self.p_drop = {"optical": p_drop_optical, "sar": p_drop_sar}
        self.cloud_max = cloud_max
        self.last: dict = {}  # what the latest call did, for tests and logging

    def _generator(self, step: int) -> torch.Generator:
        return torch.Generator().manual_seed((self.seed * 1_000_003 + step) % 2**63)

    def __call__(self, batch: dict, modalities: tuple[str, ...], step: int) -> dict:
        """Return a (shallow) copy of `batch` with this step's corruption applied."""
        g = self._generator(step)
        out, self.last = dict(batch), {"cloud_fraction": None, "dropped": None}
        both = "optical" in modalities and "sar" in modalities
        u = float(torch.rand(1, generator=g))  # one batch-level draw for the dropout event
        if both and u < self.p_drop["optical"]:
            out["optical"], self.last["dropped"] = None, "optical"
        elif both and u < self.p_drop["optical"] + self.p_drop["sar"]:
            out["sar"], self.last["dropped"] = None, "sar"
        elif "optical" in modalities and out.get("optical") is not None and self.p_cloud > 0:
            x = out["optical"]
            n, _, h, w = x.shape
            hit = torch.rand(n, generator=g) < self.p_cloud
            frac = torch.zeros(n)
            frac[hit] = (1.0 - torch.rand(int(hit.sum()), generator=g)) * self.cloud_max  # (0, max]
            mask = torch.zeros(n, h, w, dtype=torch.bool)
            for i in hit.nonzero().flatten().tolist():
                mask[i] = cloud_mask(1, h, w, float(frac[i]), g)[0]
            out["optical"] = x.masked_fill(mask.to(x.device).unsqueeze(1), 0.0)
            self.last["cloud_fraction"] = frac
        return out
