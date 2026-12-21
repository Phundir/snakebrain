"""Lecture / écriture des fichiers `.snk` (ZIP : manifest.json, weights.safetensors,
training.json). Aucun pickle : poids en safetensors, métadonnées en JSON ; le
fichier déclare quels composants instancier, le runtime les prend dans son registre.
"""

import io
import json
import os
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from torch import Tensor, nn

from snakebrain.errors import SnakeBrainError
from snakebrain.model.encoder import (
    CHANNELS,
    CHANNELS_V2,
    SCALARS,
    SCALARS_V2,
    BoardEncoderV2,
    EgocentricEncoderV1,
)
from snakebrain.model.network import CnnActorCriticV1, ResNetActorCriticV2

FORMAT_VERSION = 1
API_VERSION = 1
MEMBERS = ("manifest.json", "weights.safetensors", "training.json")

Encoder = EgocentricEncoderV1 | BoardEncoderV2
ENCODERS: dict[str, type[EgocentricEncoderV1] | type[BoardEncoderV2]] = {
    EgocentricEncoderV1.id: EgocentricEncoderV1,
    BoardEncoderV2.id: BoardEncoderV2,
}
NETWORKS: dict[str, type[CnnActorCriticV1] | type[ResNetActorCriticV2]] = {
    CnnActorCriticV1.id: CnnActorCriticV1,
    ResNetActorCriticV2.id: ResNetActorCriticV2,
}


def make_manifest(
    *,
    name: str,
    max_size: int,
    conv: list[int] | None = None,
    hidden: int = 512,
    min_size: int = 5,
    starve_factor: int = 2,
    encoder_id: str = EgocentricEncoderV1.id,
    network_id: str = CnnActorCriticV1.id,
    channels: int = 64,
    dilations: list[int] | None = None,
    se_every: int = 1,
) -> dict[str, Any]:
    unlimited = encoder_id == BoardEncoderV2.id and network_id == ResNetActorCriticV2.id
    size_max: int | None = None if unlimited else max_size
    if encoder_id == BoardEncoderV2.id:
        enc_spec: dict[str, Any] = {
            "id": BoardEncoderV2.id,
            "max_size": None,
            "channels": list(CHANNELS_V2),
            "scalars": list(SCALARS_V2),
        }
    else:
        enc_spec = {
            "id": EgocentricEncoderV1.id,
            "window": 2 * max_size - 1,
            "channels": list(CHANNELS),
            "scalars": list(SCALARS),
        }
    if network_id == ResNetActorCriticV2.id:
        net_spec: dict[str, Any] = {
            "id": ResNetActorCriticV2.id,
            "channels": channels,
            "dilations": list(dilations or (2, 2, 3, 1, 2)),
            "hidden": hidden,
            "in_channels": len(CHANNELS_V2),
            "n_scalars": len(SCALARS_V2),
            "se_every": se_every,
        }
    else:
        net_spec = {
            "id": CnnActorCriticV1.id,
            "conv": list(conv if conv is not None else [32, 64, 64, 128]),
            "hidden": hidden,
        }
    return {
        "format_version": FORMAT_VERSION,
        "api_version": API_VERSION,
        "game": "snake",
        "name": name,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "init_schema": {
            "width": {"type": "int", "min": min_size, "max": size_max, "required": True},
            "height": {"type": "int", "min": min_size, "max": size_max, "required": True},
            "wrap": {"type": "bool", "default": False, "supported": [False]},
        },
        "state_schema": {
            "snake": "list[[x,y]] tête en premier, segments adjacents",
            "food": "list[[x,y]], 1 ou plusieurs éléments",
            "direction": "up|down|left|right, optionnel si len(snake) >= 2",
            "steps_since_food": "int, optionnel, défaut 0",
        },
        "actions": {"space": "relative", "values": ["left", "straight", "right"]},
        "encoder": enc_spec,
        "network": net_spec,
        "starve_limit": f"{starve_factor} * width * height",
    }


@dataclass
class SnkFile:
    manifest: dict[str, Any]
    weights: dict[str, Tensor]
    training: dict[str, Any]

    @property
    def max_size(self) -> int | None:
        mx = self.manifest["init_schema"]["width"]["max"]
        return int(mx) if mx is not None else None

    def build(self, device: str | torch.device = "cpu") -> tuple[nn.Module, Encoder]:
        """Instancie l'encodeur et le réseau déclarés et charge les poids."""
        enc_spec = self.manifest["encoder"]
        net_spec = self.manifest["network"]
        enc_id = enc_spec["id"]
        net_id = net_spec["id"]
        if enc_id == BoardEncoderV2.id:
            encoder: Encoder = BoardEncoderV2(self.max_size, device)
        else:
            assert self.max_size is not None
            encoder = EgocentricEncoderV1(self.max_size, device)
        if net_id == ResNetActorCriticV2.id:
            net: nn.Module = ResNetActorCriticV2(
                channels=int(net_spec["channels"]),
                dilations=net_spec["dilations"],
                hidden=int(net_spec["hidden"]),
                in_channels=int(net_spec.get("in_channels", len(CHANNELS_V2))),
                n_scalars=int(net_spec.get("n_scalars", len(SCALARS_V2))),
                se_every=int(net_spec.get("se_every", 2)),
            )
        else:
            net = CnnActorCriticV1(
                window=encoder.window,
                conv=net_spec["conv"],
                hidden=net_spec["hidden"],
            )
        net.load_state_dict(self.weights)
        net.to(device).eval()
        return net, encoder


def save_snk(
    path: str | Path,
    manifest: dict[str, Any],
    weights: dict[str, Tensor],
    training: dict[str, Any],
    *,
    fp16: bool = False,
) -> None:
    """Écrit un `.snk` de façon atomique (fichier temporaire puis renommage)."""
    path = Path(path)
    tensors = {}
    for k, v in weights.items():
        t = v.detach().to("cpu").contiguous()
        if fp16 and t.is_floating_point():
            t = t.half()
        tensors[k] = t
    blob = safetensors.torch.save(tensors)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(
            "manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        z.writestr("weights.safetensors", blob, compress_type=zipfile.ZIP_STORED)
        z.writestr(
            "training.json",
            json.dumps(training, indent=2, ensure_ascii=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    os.replace(tmp, path)


def check_manifest(manifest: dict[str, Any]) -> None:
    for key in ("format_version", "api_version"):
        version = manifest.get(key)
        known = FORMAT_VERSION if key == "format_version" else API_VERSION
        if not isinstance(version, int):
            raise SnakeBrainError("bad_request", f"{key} manquant ou invalide")
        if version > known:
            raise SnakeBrainError("unsupported_version", f"{key}={version} > {known}")
    enc = manifest.get("encoder", {}).get("id")
    net = manifest.get("network", {}).get("id")
    if enc not in ENCODERS:
        raise SnakeBrainError("unknown_component", f"encodeur inconnu : {enc!r}")
    if net not in NETWORKS:
        raise SnakeBrainError("unknown_component", f"réseau inconnu : {net!r}")


def read_snk(path: str | Path) -> SnkFile:
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            missing = [m for m in MEMBERS if m not in names]
            if missing:
                raise SnakeBrainError("bad_request", f"membres manquants : {missing}")
            manifest = json.loads(z.read("manifest.json"))
            check_manifest(manifest)
            weights = safetensors.torch.load(z.read("weights.safetensors"))
            training = json.loads(z.read("training.json"))
    except (zipfile.BadZipFile, json.JSONDecodeError) as e:
        raise SnakeBrainError("bad_request", f"fichier .snk illisible : {e}") from e
    return SnkFile(manifest, weights, training)


def save_tensors_file(path: Path, tensors: dict[str, Tensor], metadata: dict[str, str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    buf = io.BytesIO(
        safetensors.torch.save(
            {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, metadata=metadata
        )
    )
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)
