"""ViT-S/16 encoder with SSL4EO-S12 MAE initialisation (Stage 0 D1).

Drop-in for `models.ConvEncoder`: image -> feature map (B, dim, g, g). Parameter names match
timm and the SSL4EO-S12 checkpoints, so the encoder-only checkpoints load directly.
"""
import os
from pathlib import Path

import torch
from torch import Tensor, nn

S2_B10_INDEX = 10  # SSL4EO-S12 S2 checkpoints are L1C (13 bands, B01..B12 incl. B10); reBEN is
#                    L2A (12 bands, no B10), so that input channel is dropped from the kernel.


def resolve_weights(path: str) -> str:
    """The checkpoint at `path`; else the file of the same name in $WEIGHTS_DIR (a mounted
    dataset); else, if WEIGHTS_REPO ("<user>/<dataset>") is set, from that Hub dataset repo
    (private repos use HF_TOKEN). Checkpoints are git-ignored, so a remote job has to get
    them from one of these, not from the clone."""
    if Path(path).exists():
        return path
    if d := os.environ.get("WEIGHTS_DIR"):
        if (Path(d) / Path(path).name).exists():
            return str(Path(d) / Path(path).name)
    repo = os.environ.get("WEIGHTS_REPO")
    if not repo:
        raise FileNotFoundError(f"{path} not found; put the SSL4EO-S12 checkpoints in weights/, "
                                "set WEIGHTS_DIR, or set WEIGHTS_REPO=<user>/<hub dataset repo>")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, Path(path).name, repo_type="dataset",
                           token=os.environ.get("HF_TOKEN"))


class _ViTBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.heads = heads
        self.store_attn = False             # E2 probe: keep the class token's attention row
        self.last_cls_attn: Tensor | None = None  # (B, n - 1) head-mean attention, cls -> patches
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, 3 * dim)
        self.attn.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.mlp.fc2 = nn.Linear(int(dim * mlp_ratio), dim)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = (self.attn.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads)
                   .permute(2, 0, 3, 1, 4))
        if self.store_attn:
            a = torch.softmax(q[:, :, :1] @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5), dim=-1)
            self.last_cls_attn = a.mean(1)[:, 0, 1:].detach()
        y = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.attn.proj(y)
        return x + self.mlp.fc2(nn.functional.gelu(self.mlp.fc1(self.norm2(x))))


def resize_pos_embed(pos: Tensor, grid: int) -> Tensor:
    """(1, 1 + g0*g0, D) -> (1, 1 + grid*grid, D): bicubic on the patch part, cls kept."""
    cls, patch = pos[:, :1], pos[:, 1:]
    g0 = round(patch.shape[1] ** 0.5)
    if g0 == grid:
        return pos
    patch = patch.reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
    patch = nn.functional.interpolate(patch.float(), size=(grid, grid), mode="bicubic",
                                      align_corners=False)
    return torch.cat([cls, patch.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)], 1)


def ssl4eo_kernel(state: dict[str, Tensor], modality: str) -> Tensor:
    """Patch-embedding kernel (D, C, p, p) of one modality's SSL4EO-S12 checkpoint, adapted to
    reBEN's band layout: S2 loses the B10 channel (13 -> 12); S1 is used as is (2)."""
    w = state["patch_embed.proj.weight"]
    if modality == "optical":
        if w.shape[1] != 13:
            raise ValueError(f"expected a 13-band S2 checkpoint, got {w.shape[1]} channels")
        return w[:, [i for i in range(13) if i != S2_B10_INDEX]]
    if w.shape[1] != 2:
        raise ValueError(f"expected a 2-band S1 checkpoint, got {w.shape[1]} channels")
    return w


class ViTEncoder(nn.Module):
    """ViT-S/16 over one image -> feature map (B, dim, g, g).

    The input (120 px reBEN) is bilinearly resized to `img_size` (128): g = 8, 64 tokens. The
    checkpoint's 14x14 position embedding is interpolated to g x g. The output is the
    final-norm patch tokens as a map (the class token is not returned, so the pooling and
    token-level gates of FusionNet apply unchanged).

    Same shared-initialisation contract as ConvEncoder: built over the full band layout
    `bands`, with the patch embedding sized for `modalities`. `pretrained` maps each modality
    to its SSL4EO-S12 MAE ViT-S/16 encoder checkpoint (S2 13-band, B10 dropped; S1 2-band).
    A multi-modality encoder (early fusion) concatenates the per-modality kernels, each scaled
    by 1/len(modalities), and takes all other weights from the first modality's checkpoint.
    Without `pretrained` the weights are random (seeded by `init_seed`, default the global
    torch seed). Never mix /14 and /16 checkpoints across arms.
    """

    def __init__(self, bands: dict[str, int], modalities: tuple[str, ...] | list[str],
                 pretrained: dict[str, str] | None = None, img_size: int = 128,
                 patch: int = 16, dim: int = 384, depth: int = 12, heads: int = 6,
                 init_seed: int | None = None):
        super().__init__()
        self.modalities = tuple(modalities)
        unknown = set(self.modalities) - set(bands)
        if unknown:
            raise ValueError(f"modalities {sorted(unknown)} not in bands {list(bands)}")
        self.img_size, self.grid, self.out_dim = img_size, img_size // patch, dim
        self.in_channels = sum(bands[m] for m in self.modalities)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(self.in_channels, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid**2, dim))
        self.blocks = nn.ModuleList([_ViTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

        g = torch.Generator().manual_seed(
            (torch.initial_seed() if init_seed is None else init_seed) % 2**63)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, std=0.02, generator=g)
                nn.init.zeros_(mod.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02, generator=g)
        nn.init.trunc_normal_(self.pos_embed, std=0.02, generator=g)
        nn.init.xavier_uniform_(self.patch_embed.proj.weight, generator=g)
        nn.init.zeros_(self.patch_embed.proj.bias)
        if pretrained:
            self._load(pretrained)

    def _load(self, pretrained: dict[str, str]) -> None:
        states = {}
        for m in self.modalities:
            if m not in pretrained:
                raise ValueError(f"no pretrained checkpoint for modality {m!r}")
            st = torch.load(resolve_weights(pretrained[m]), map_location="cpu", weights_only=True)
            states[m] = st.get("state_dict", st)
        kernels = [ssl4eo_kernel(states[m], m) for m in self.modalities]
        first = states[self.modalities[0]]
        sd = {k: v for k, v in first.items()
              if not k.startswith(("patch_embed.", "pos_embed", "decoder", "mask_token"))}
        sd["pos_embed"] = resize_pos_embed(first["pos_embed"], self.grid)
        scale = 1.0 / len(kernels)
        sd["patch_embed.proj.weight"] = torch.cat([k * scale for k in kernels], 1)
        sd["patch_embed.proj.bias"] = first["patch_embed.proj.bias"]
        self.load_state_dict(sd)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = nn.functional.interpolate(x, size=(self.img_size, self.img_size),
                                          mode="bilinear", align_corners=False)
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)  # (B, g*g, D)
        t = t + self.pos_embed[:, 1:]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(t.shape[0], -1, -1)
        t = torch.cat([cls, t], 1)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)[:, 1:]
        return t.transpose(1, 2).reshape(t.shape[0], -1, self.grid, self.grid)
