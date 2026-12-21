import json
import zipfile
from pathlib import Path

import pytest
import torch

from snakebrain.errors import SnakeBrainError
from snakebrain.model.network import CnnActorCriticV1
from snakebrain.model.snk_format import make_manifest, read_snk, save_snk


def _save(path: Path, **manifest_changes: object) -> CnnActorCriticV1:
    torch.manual_seed(0)
    net = CnnActorCriticV1(2 * 8 - 1, [16, 32, 32, 32], 64)
    manifest = make_manifest(name="t", max_size=8, conv=[16, 32, 32, 32], hidden=64)
    manifest.update(manifest_changes)
    save_snk(path, manifest, net.state_dict(), {"global_step": 0})
    return net


def test_roundtrip_identical_outputs(tmp_path: Path) -> None:
    net = _save(tmp_path / "m.snk").eval()
    loaded, encoder = read_snk(tmp_path / "m.snk").build("cpu")
    obs, sc = torch.rand(5, 4, 15, 15), torch.rand(5, 4)
    a, b = net(obs, sc), loaded(obs, sc)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert encoder.window == 15


def test_full_size_default_network_params(tmp_path: Path) -> None:
    net = CnnActorCriticV1(39)
    n = sum(p.numel() for p in net.parameters())
    assert 1.7e6 < n < 2.0e6


@pytest.mark.parametrize("key", ["format_version", "api_version"])
def test_newer_version_rejected(tmp_path: Path, key: str) -> None:
    _save(tmp_path / "m.snk", **{key: 99})
    with pytest.raises(SnakeBrainError) as e:
        read_snk(tmp_path / "m.snk")
    assert e.value.code == "unsupported_version"


@pytest.mark.parametrize("part", ["encoder", "network"])
def test_unknown_component_rejected(tmp_path: Path, part: str) -> None:
    m = make_manifest(name="t", max_size=8, conv=[16], hidden=8)
    _save(tmp_path / "m.snk", **{part: {**m[part], "id": "mystery_v9"}})
    with pytest.raises(SnakeBrainError) as e:
        read_snk(tmp_path / "m.snk")
    assert e.value.code == "unknown_component"


def test_no_pickle_in_archive(tmp_path: Path) -> None:
    _save(tmp_path / "m.snk")
    with zipfile.ZipFile(tmp_path / "m.snk") as z:
        assert sorted(z.namelist()) == ["manifest.json", "training.json", "weights.safetensors"]
        json.loads(z.read("manifest.json"))
        json.loads(z.read("training.json"))
        blob = z.read("weights.safetensors")
        header_len = int.from_bytes(blob[:8], "little")
        json.loads(blob[8 : 8 + header_len])  # en-tête safetensors = JSON
        for name in z.namelist():
            data = z.read(name)
            assert not data.startswith(b"\x80")  # signature pickle
            assert b"torch._utils" not in data


def test_fp16_export(tmp_path: Path) -> None:
    net = CnnActorCriticV1(15, [16, 32, 32, 32], 64)
    m = make_manifest(name="t", max_size=8, conv=[16, 32, 32, 32], hidden=64)
    save_snk(tmp_path / "h.snk", m, net.state_dict(), {}, fp16=True)
    snk = read_snk(tmp_path / "h.snk")
    assert all(t.dtype == torch.float16 for t in snk.weights.values())
    loaded, _ = snk.build()
    assert next(loaded.parameters()).dtype == torch.float32
