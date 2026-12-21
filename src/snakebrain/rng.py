"""Générateur pseudo-aléatoire sans état, basé sur un compteur.

Toute décision aléatoire d'une partie (direction de départ, placement de la
nourriture) est `mix(graine_partie, TAG, compteur) % n`. Le hash n'utilise que des
opérations entières sur 32 bits (xor, décalage, multiplication masquée), ce qui
permet d'en écrire une version torch int64 bit-à-bit identique pour `vec_env`.
C'est ce qui rend possible le test « même graine + mêmes actions = mêmes
trajectoires » entre `reference.py` et l'environnement GPU.
"""

MASK32 = 0xFFFFFFFF
MIX_INIT = 0x9E3779B9
M1 = 0x7FEB352D
M2 = 0x846CA68B

TAG_DIRECTION = 1
TAG_FOOD = 2
TAG_EPISODE = 3
TAG_SIZE = 4
TAG_REPLAY = 5
TAG_START = 6


def hash32(x: int) -> int:
    """Hash 32 bits « lowbias32 » (bijectif sur [0, 2^32))."""
    x &= MASK32
    x ^= x >> 16
    x = (x * M1) & MASK32
    x ^= x >> 15
    x = (x * M2) & MASK32
    x ^= x >> 16
    return x


def mix(*values: int) -> int:
    """Combine plusieurs entiers en un hash 32 bits."""
    h = MIX_INIT
    for v in values:
        h = hash32(h ^ (v & MASK32))
    return h


def episode_seed(run_seed: int, env_index: int, episode_index: int) -> int:
    """Graine d'une partie, dérivée de la graine du run, de l'env et du numéro de partie."""
    return mix(run_seed, TAG_EPISODE, env_index, episode_index)
