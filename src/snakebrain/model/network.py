"""Réseaux acteur-critique : `cnn_ac_v1` (historique) et `resnet_ac_v2` (pleine résolution)."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _init(layer: nn.Conv2d | nn.Linear, std: float = math.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class CnnActorCriticV1(nn.Module):
    id = "cnn_ac_v1"

    def __init__(
        self,
        window: int,
        conv: Sequence[int] = (32, 64, 64, 128),
        hidden: int = 512,
        in_channels: int = 4,
        n_scalars: int = 4,
        n_actions: int = 3,
    ) -> None:
        super().__init__()
        self.window = window
        self.conv_sizes = list(conv)
        self.hidden = hidden
        layers: list[nn.Module] = []
        c = in_channels
        for i, out in enumerate(conv):
            stride = 1 if i == 0 else 2
            layers += [_init(nn.Conv2d(c, out, 3, stride=stride, padding=1)), nn.ReLU()]
            c = out
        layers.append(nn.Flatten())
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, in_channels, window, window)).shape[1]
        self.trunk = nn.Sequential(_init(nn.Linear(flat + n_scalars, hidden)), nn.ReLU())
        self.policy = _init(nn.Linear(hidden, n_actions), std=0.01)
        self.value = _init(nn.Linear(hidden, 1), std=1.0)

    def manifest(self) -> dict[str, object]:
        return {"id": self.id, "conv": self.conv_sizes, "hidden": self.hidden}

    def forward(self, obs: Tensor, scalars: Tensor) -> tuple[Tensor, Tensor]:
        x = self.conv(obs)
        h = self.trunk(torch.cat([x, scalars.to(x.dtype)], dim=1))
        return self.policy(h), self.value(h).squeeze(-1)


class ResBlockV2(nn.Module):
    """Bloc résiduel (2× conv 3×3 + contexte global masqué FiLM/SE optionnel)."""

    def __init__(
        self,
        channels: int,
        dilation: int = 1,
        n_scalars: int = 9,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = _init(nn.Conv2d(channels, channels, 3, padding=1))
        self.conv2 = _init(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation), std=0.25
        )
        self.se: nn.Sequential | None = None
        if use_se:
            mid = max(channels // 2, 32)
            self.se = nn.Sequential(
                _init(nn.Linear(2 * channels + n_scalars, mid)),
                nn.SiLU(),
                _init(nn.Linear(mid, 2 * channels), std=0.1),
            )

    def forward(self, x: Tensor, mask: Tensor, area: Tensor, scalars: Tensor) -> Tensor:
        h = F.silu(self.conv1(x)) * mask
        h = self.conv2(h) * mask
        if self.se is not None:
            g_mean = h.sum(dim=(2, 3)) / area
            g_max = F.adaptive_max_pool2d(h.masked_fill(mask == 0, -1e4), 1).flatten(1)
            gam_bet = self.se(torch.cat([g_mean, g_max, scalars], dim=1))
            scale, shift = gam_bet.chunk(2, dim=1)
            h = h * (1.0 + 0.5 * torch.tanh(scale[:, :, None, None])) + shift[:, :, None, None]
        return F.silu(x + h) * mask


def _pad_even(x: Tensor) -> Tensor:
    h, w = x.shape[-2], x.shape[-1]
    ph, pw = h & 1, w & 1
    return F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x


def _up2(x: Tensor, h: int, w: int) -> Tensor:
    return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[..., :h, :w]


class ResNetActorCriticV2(nn.Module):
    """Réseau `resnet_ac_v2` : U-Net résiduel entièrement convolutionnel à 3 échelles.

    - Niveau 1× (pleine résolution) : préserve la géométrie exacte au pixel près (couloirs 1 case).
    - Niveau 1/2 et 1/4 + modulation globale (FiLM/SE) : vision globale de tout le plateau
      (champ réceptif > 50×50) à coût GPU réduit (4–5× plus rapide qu'une tour 1× seule).
    - Strictement invariant au padding (tenseur serré = tenseur paddé) et compatible avec
      n'importe quelle taille de grille ≥ 5×5 à l'inférence.
    """

    id = "resnet_ac_v2"

    def __init__(
        self,
        channels: int = 64,
        dilations: Sequence[int] = (2, 2, 3, 1, 2),
        hidden: int = 256,
        in_channels: int = 12,
        n_scalars: int = 9,
        n_actions: int = 3,
        se_every: int = 1,
    ) -> None:
        super().__init__()
        # `dilations` encode ici les profondeurs [enc1, enc2, mid, dec2, dec1]
        depths = list(dilations) if len(dilations) == 5 else [2, 2, 3, 1, 2]
        n_e1, n_e2, n_mid, n_d2, n_d1 = depths
        c1 = channels
        c2 = (channels * 3) // 2
        c3 = channels * 2
        self.channels = channels
        self.dilations = depths
        self.hidden = hidden
        self.in_channels = in_channels
        self.n_scalars = n_scalars
        self.se_every = se_every
        use_se = se_every > 0

        self.stem = _init(nn.Conv2d(in_channels, c1, 3, padding=1))
        self.enc1 = nn.ModuleList([ResBlockV2(c1, 1, n_scalars, use_se=False) for _ in range(n_e1)])

        self.down1 = _init(nn.Conv2d(c1, c2, 2, stride=2))
        self.enc2 = nn.ModuleList(
            [ResBlockV2(c2, 1, n_scalars, use_se=(use_se and i == n_e2 - 1)) for i in range(n_e2)]
        )

        self.down2 = _init(nn.Conv2d(c2, c3, 2, stride=2))
        self.mid = nn.ModuleList(
            [ResBlockV2(c3, 1, n_scalars, use_se=use_se) for _ in range(n_mid)]
        )

        self.up2_proj = _init(nn.Conv2d(c3, c2, 1))
        self.dec2 = nn.ModuleList(
            [ResBlockV2(c2, 1, n_scalars, use_se=use_se) for _ in range(n_d2)]
        )

        self.up1_proj = _init(nn.Conv2d(c2, c1, 1))
        self.dec1 = nn.ModuleList(
            [ResBlockV2(c1, 1, n_scalars, use_se=(use_se and i == n_d1 - 1)) for i in range(n_d1)]
        )

        read_dim = 8 * c1 + n_scalars
        self.read_norm = nn.LayerNorm(read_dim)
        self.policy_head = nn.Sequential(
            _init(nn.Linear(read_dim, hidden)),
            nn.SiLU(),
            _init(nn.Linear(hidden, n_actions), std=0.01),
        )
        self.value_head = nn.Sequential(
            _init(nn.Linear(read_dim, hidden)),
            nn.SiLU(),
            _init(nn.Linear(hidden, 1), std=1.0),
        )

    def manifest(self) -> dict[str, object]:
        return {
            "id": self.id,
            "channels": self.channels,
            "dilations": self.dilations,
            "hidden": self.hidden,
            "in_channels": self.in_channels,
            "n_scalars": self.n_scalars,
            "se_every": self.se_every,
        }

    def forward(self, obs: Tensor, scalars: Tensor) -> tuple[Tensor, Tensor]:
        h1, w1 = obs.shape[-2], obs.shape[-1]
        x1 = self.stem(obs)
        dt = x1.dtype
        m1 = obs[:, 0:1].to(dt)
        x1 = F.silu(x1) * m1
        sc = scalars.to(dt)
        a1 = m1.sum(dim=(2, 3)).clamp(min=1.0)

        for blk in self.enc1:
            x1 = blk(x1, m1, a1, sc)

        m2 = F.max_pool2d(_pad_even(m1), 2, stride=2)
        a2 = m2.sum(dim=(2, 3)).clamp(min=1.0)
        x2 = F.silu(self.down1(_pad_even(x1))) * m2
        h2, w2 = x2.shape[-2], x2.shape[-1]
        for blk in self.enc2:
            x2 = blk(x2, m2, a2, sc)

        m3 = F.max_pool2d(_pad_even(m2), 2, stride=2)
        a3 = m3.sum(dim=(2, 3)).clamp(min=1.0)
        x3 = F.silu(self.down2(_pad_even(x2))) * m3
        for blk in self.mid:
            x3 = blk(x3, m3, a3, sc)

        u2 = (self.up2_proj(_up2(x3, h2, w2)) + x2) * m2
        for blk in self.dec2:
            u2 = blk(u2, m2, a2, sc)

        u1 = (self.up1_proj(_up2(u2, h1, w1)) + x1) * m1
        for blk in self.dec1:
            u1 = blk(u1, m1, a1, sc)

        head_m = obs[:, 1:2].to(dt)
        tail_m = obs[:, 2:3].to(dt)
        food_m = obs[:, 10:11].to(dt)
        food_norm = food_m / food_m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        left_m = F.pad(head_m[:, :, :, 1:], (0, 1, 0, 0))
        straight_m = F.pad(head_m[:, :, 1:, :], (0, 0, 0, 1))
        right_m = F.pad(head_m[:, :, :, :-1], (1, 0, 0, 0))

        w_read = torch.cat(
            [head_m, left_m, straight_m, right_m, tail_m, food_norm], dim=1
        ).flatten(2)  # [B, 6, HW]
        picked = torch.bmm(u1.flatten(2), w_read.transpose(1, 2)).flatten(1)

        g_mean = u1.sum(dim=(2, 3)) / a1
        g_max = F.adaptive_max_pool2d(u1.masked_fill(m1 == 0, -1e4), 1).flatten(1)
        feats = self.read_norm(torch.cat([picked, g_mean, g_max, sc], dim=1))
        return self.policy_head(feats), self.value_head(feats).squeeze(-1)
