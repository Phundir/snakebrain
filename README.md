# SnakeBrain

Un modèle d'IA **100 % Reinforcement Learning pur** pour Snake (PPO + GAE + Hard-Negative Failure Replay + ancrage KL), autonome dans un fichier `.snk` portable et compatible avec n'importe quelle taille de grille (`>= 5x5`), avec ou sans faim, et avec n'importe quelle API externe (stdio, WebSocket ou extension navigateur).

## Poids pré-entraînés

Les modèles entraînés sont disponibles sur Hugging Face :
- **[Phundir/snakebrain-v5-universal](https://huggingface.co/Phundir/snakebrain-v5-universal)** (`resnet_ac_v2`, 2,38M paramètres, encodeur `board_v2`)
  - **Mode Standard (avec faim)** : `96,71 %` (`T=0.0`) / `97,14 %` (`T=0.15`) sur 1 400 parties (14 tailles `5×5` à `24×24`)
  - **API Universelle (`--no-starve --random-start`)** : `97,43 %` (`T=0.0`) / `97,57 %` (`T=0.15`)
  - **Hors-distribution (`28×28` et `30×20`)** : `100,00 %` (`T=0.0`)
  - **Variante `snakebrain-v5-streak200.snk`** : validée **200/200 victoires d'affilée** sur grilles aléatoires `[5..24]` (`97,50 %` API Universelle à `T=0.0`)
  - **Latence CPU** : `2,02 ms` (`10×9`) à `3,79 ms` (`30×20`)

## Installation

```bash
uv sync
```

## Utilisation rapide

### Inférence Python

```python
from snakebrain.model.brain import SnakeBrain

brain = SnakeBrain.load("snakebrain-v5-universal.snk", device="cpu")
session = brain.init(width=17, height=15)

state = {
    "snake": [[8, 7], [8, 8], [8, 9]],
    "food": [[3, 4]],
    "direction": "UP",
}
action = session.act(state, greedy=True, temperature=0.15)
```

### Évaluation & Entraînement

```bash
# Évaluer un modèle sur 14 tailles
uv run python scripts/eval_universal.py chemin/vers/modele.snk --episodes 100

# Mode API Universelle (sans faim, départ aléatoire)
uv run python scripts/eval_universal.py chemin/vers/modele.snk --episodes 100 --no-starve --random-start --temperature 0.15

# Entraîner avec une config YAML
uv run snakebrain train --config configs/v5-polish.yaml --run mon-run

# Lancer les tests et le lint
uv run pytest -q
uv run ruff check
```

## Licence

[MIT](LICENSE)
