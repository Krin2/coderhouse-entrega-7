"""Modelo falso con respuestas guionadas, para probar sin costo."""

from itertools import count

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count()


class ScriptedModel(GenericFakeChatModel):
    """Devuelve los mensajes en orden y guarda lo que recibió."""

    received: list = []
    tool_names: list = []

    def bind_tools(self, tools, **kwargs):
        self.tool_names = [
            t.__name__ if isinstance(t, type) else getattr(t, "name", None) or t["function"]["name"]
            for t in tools
        ]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.received = [*self.received, messages]
        return super()._generate(messages, *args, **kwargs)


def call(name: str, **args) -> AIMessage:
    """Mensaje del modelo que pide una herramienta."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{next(_ids)}"}])


def report(summary: str, sources: list[str], missing: str = "") -> AIMessage:
    return call("SpecialistReport", summary=summary, sources=sources, missing=missing)


def scripted(*messages: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(messages))
