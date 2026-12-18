"""Normalización de texto en español, común a búsqueda y sentimiento."""

import re
import unicodedata


def tokenize(text: str) -> list[str]:
    """Palabras y números en minúscula y sin acentos."""
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain)
