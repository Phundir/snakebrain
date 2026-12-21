"""SnakeBrain : modèle Snake appris par renforcement, autonome dans un fichier `.snk`."""

__version__ = "0.1.0"

__all__ = ["SnakeBrain", "__version__"]


def __getattr__(name: str) -> object:
    if name == "SnakeBrain":
        from snakebrain.model.brain import SnakeBrain

        return SnakeBrain
    raise AttributeError(name)
