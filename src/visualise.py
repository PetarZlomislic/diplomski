"""E5: figures of what the model does under the hood, from E2 probe dumps.

  python -m src.visualise <probe_cloud.npz> [--out DIR] [--samples 4]

  fig_gate_maps.png   per sample and severity: the cloud truth, the spatial gate's weight on
                      optical, and the last-layer attention of each ViT encoder
  fig_trust.png       trust versus damage: mean weight on optical against the token's true
                      cloud fraction, one curve per severity. A gate that tracks reliability
                      falls from left to right; a flat line means it ignores the damage.
Band-importance and reliability-diagram figures belong to Ch. 5/6 and need the band-group
model and calibrated outputs, which do not exist yet.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis import GRID, INK, INK_MUTED, SERIES_COLORS, SURFACE  # noqa: E402


def _panels(z) -> tuple[list[int], list[str]]:
    sev = [k for k in range(len(z["severities"])) if f"cloud_frac_s{k}" in z]
    attn = sorted({key.split("_s")[0] for key in z.files if key.startswith("attn_")})
    return sev, attn


def gate_maps(z, path: Path, samples: int = 4) -> Path | None:
    """Rows = (sample, severity) pairs with cloud; columns = cloud truth, optical weight,
    attention per ViT encoder."""
    sev, attn = _panels(z)
    mods = [str(m) for m in z["modalities"]]
    has_gate = any(f"gate_map_s{k}" in z for k in sev) and "optical" in mods
    if not sev or not (has_gate or attn):
        return None
    cols = ["cloud truth"] + (["weight on optical"] if has_gate else []) + \
        [a.replace("attn_", "attention: ") for a in attn]
    n = min(samples, z["cloud_frac_s%d" % sev[0]].shape[0])
    sev = sev[-3:]  # the most damaged severities show the effect best
    fig, axes = plt.subplots(n * len(sev), len(cols), squeeze=False,
                             figsize=(1.9 * len(cols) + 0.8, 1.9 * n * len(sev)), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    for r, (i, k) in enumerate((i, k) for i in range(n) for k in sev):
        panels = [(z[f"cloud_frac_s{k}"][i], "Greys", (0, 1))]
        if has_gate:
            panels.append((z[f"gate_map_s{k}"][i, mods.index("optical")], "viridis", (0, 1)))
        panels += [(z[f"{a}_s{k}"][i], "magma", None) for a in attn]
        for c, (img, cmap, lim) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img, cmap=cmap, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], color=INK, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"#{i} s={z['severities'][k]:g}", color=INK_MUTED, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def trust_curve(z, path: Path, bins: int = 10) -> Path | None:
    """Mean optical weight per bin of true token cloud fraction, one line per severity."""
    mods = [str(m) for m in z["modalities"]]
    sev = [k for k in range(len(z["severities"]))
           if f"cloud_frac_s{k}" in z and f"gate_map_s{k}" in z]
    if "optical" not in mods or not sev:
        return None
    edges = np.linspace(0, 1, bins + 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for color, k in zip(SERIES_COLORS, sev):
        frac = z[f"cloud_frac_s{k}"].ravel()
        w = z[f"gate_map_s{k}"][:, mods.index("optical")].ravel()
        idx = np.clip(np.digitize(frac, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            if (idx == b).sum() >= 5:
                xs.append((edges[b] + edges[b + 1]) / 2)
                ys.append(w[idx == b].mean())
        ax.plot(xs, ys, marker="o", color=color, linewidth=2, markersize=4,
                label=f"severity {z['severities'][k]:g}")
    ax.set_xlabel("true cloud fraction of the token", color=INK_MUTED, fontsize=8)
    ax.set_ylabel("mean weight on optical", color=INK_MUTED, fontsize=8)
    ax.set_title("Does the gate distrust what is damaged?", color=INK, loc="left", fontsize=10)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=4)
    a = ap.parse_args()
    out = a.out or a.probe.parent
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.probe, allow_pickle=False)
    for p in (gate_maps(z, out / "fig_gate_maps.png", a.samples),
              trust_curve(z, out / "fig_trust.png")):
        print(p or "nothing to draw (no gate map or attention in this dump)")


if __name__ == "__main__":
    main()
