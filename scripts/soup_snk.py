"""Moyenne uniforme (Model Soup / SWA) de plusieurs checkpoints `.snk`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from snakebrain.model.snk_format import read_snk, save_snk


def make_soup(output: Path, inputs: list[Path]) -> None:
    """Charge une liste de `.snk`, moyenne les tenseurs flottants en float32 et sauvegarde."""
    if not inputs:
        raise ValueError("Au moins un checkpoint d'entrée est requis.")

    base = read_snk(inputs[0])
    accum: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    for key, tensor in base.weights.items():
        dtypes[key] = tensor.dtype
        if tensor.is_floating_point():
            accum[key] = tensor.detach().to(torch.float32).clone()
        else:
            accum[key] = tensor.detach().clone()

    for path in inputs[1:]:
        snk = read_snk(path)
        for key, tensor in snk.weights.items():
            if tensor.is_floating_point():
                accum[key] += tensor.detach().to(torch.float32)

    n = float(len(inputs))
    merged = {
        key: (val / n).to(dtypes[key]) if val.is_floating_point() else val
        for key, val in accum.items()
    }
    training = dict(base.training)
    training["soup_sources"] = [p.name for p in inputs]
    save_snk(output, base.manifest, merged, training)


def main() -> None:
    parser = argparse.ArgumentParser(description="Moyenne plusieurs checkpoints .snk.")
    parser.add_argument("output", type=Path, help="Chemin du fichier .snk de sortie")
    parser.add_argument("inputs", type=Path, nargs="+", help="Checkpoints .snk à moyenner")
    args = parser.parse_args()
    make_soup(args.output, args.inputs)
    print(f"Soup écrit : {args.output} ({len(args.inputs)} checkpoints)")


if __name__ == "__main__":
    main()
