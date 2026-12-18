"""Configuración leída de variables de entorno."""

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

VARIABLES: dict[str, str] = {
    "model": "OPENAI_MODEL",
    "max_steps": "MAX_STEPS",
    "max_revisions": "MAX_REVISIONS",
    "recursion_limit": "RECURSION_LIMIT",
}


class Settings(BaseModel):
    """Parámetros del orquestador."""

    model: str = "gpt-6-luna"
    max_steps: int = Field(default=8, ge=3)
    max_revisions: int = Field(default=2, ge=0)
    recursion_limit: int = Field(default=25, ge=1)

    @model_validator(mode="after")
    def steps_fit_in_recursion_limit(self) -> "Settings":
        """El tope propio debe actuar antes que el `GraphRecursionError` de LangGraph."""
        needed = 3 * self.max_steps + 1  # peor caso: supervisor, agente y validación por paso
        if self.recursion_limit < needed:
            raise ValueError(
                f"MAX_STEPS={self.max_steps} necesita RECURSION_LIMIT de {needed} o más."
            )
        return self


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Construye la configuración. Sin argumentos, lee el archivo `.env` y el entorno."""
    if environ is None:
        load_dotenv()
        environ = os.environ
    values = {field: environ[var] for field, var in VARIABLES.items() if environ.get(var)}
    return Settings.model_validate(values)
