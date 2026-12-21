class SnakeBrainError(Exception):
    """Erreur de l'API du modèle, avec un code stable (cf. cahier des charges)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
