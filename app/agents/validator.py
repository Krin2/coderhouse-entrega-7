"""Validación en código de la respuesta final: fuentes reales y cifras respaldadas."""

import re

from langchain_core.messages import AIMessage

from app.agents.base import user_query
from app.config import Settings
from app.state import OrchestratorState, contributions_from

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
DOCUMENT_ID = re.compile(r"\b[A-Z]{3,}(?:-[A-Z0-9]+)+\b")
URL = re.compile(r"https?://[^\s\]>,]+")
THOUSANDS = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
SMALL = 10  # conteos y numeración de listas: no se exige respaldo


def readings(token: str) -> list[tuple[float, int]]:
    """(valor, decimales) posibles de una cifra: "1.571" puede ser miles o decimal."""
    found = []
    if THOUSANDS.fullmatch(token):
        found.append((float(re.sub(r"[.,]", "", token)), 0))
    plain = token.replace(",", ".")
    if plain.count(".") <= 1:
        found.append((float(plain), len(plain.partition(".")[2])))
    return found


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Cifras de la respuesta que no están, ni redondeadas, en la evidencia."""
    known = [value for t in NUMBER.findall(evidence) for value, _ in readings(t)]
    missing = []
    for token in NUMBER.findall(DOCUMENT_ID.sub(" ", answer)):
        supported = any(
            value <= SMALL or any(abs(value - k) <= 0.5 * 10**-decimals + 1e-9 for k in known)
            for value, decimals in readings(token)
        )
        if not supported:
            missing.append(token)
    return list(dict.fromkeys(missing))


def citations(answer: str, sources: set[str]) -> tuple[set[str], str]:
    """Fuentes citadas (`id` o URL) y el texto sin las URL, cuyos dígitos no son cifras."""
    cited, rest = set(), answer
    for source in sorted(sources, key=len, reverse=True):  # URL conocidas, tal cual
        if URL.match(source) and source in rest:
            cited.add(source)
            rest = rest.replace(source, " ")
    cited |= {u.rstrip(".;:)") for u in URL.findall(rest)}
    rest = URL.sub(" ", rest)
    return cited | set(DOCUMENT_ID.findall(rest)), rest


def check_answer(answer: str, state: OrchestratorState) -> list[str]:
    """Problemas encontrados; lista vacía si la respuesta se puede entregar."""
    contributions = [c for c in state["contributions"] if c["agent"] != "synthesizer"]
    sources = {s for c in contributions for s in c["sources"]}
    evidence = "\n".join([user_query(state), *(r for c in contributions for r in c["tool_results"])])

    problems = []
    cited, text = citations(answer, sources)
    if sources and not cited & sources:
        problems.append("no cita ninguna fuente")
    if cited - sources:
        problems.append(f"cita fuentes que nadie consultó: {', '.join(sorted(cited - sources))}")
    numbers = unsupported_numbers(text, evidence)
    if numbers:
        problems.append(f"cifras sin respaldo en las herramientas: {', '.join(numbers)}")
    return problems


def make_validator_node(settings: Settings):
    def validator(state: OrchestratorState) -> dict:
        drafts = contributions_from(state, "synthesizer")
        answer = drafts[-1]["output"]
        problems = check_answer(answer, state)
        can_retry = len(drafts) <= settings.max_revisions and state["step_count"] < settings.max_steps
        if problems and can_retry:
            return {
                "feedback": f"La validación rechazó la respuesta: {'; '.join(problems)}.",
                "task_completed": False,
            }
        notes = list(state["warnings"])
        if problems:
            notes.append(f"Respuesta entregada sin superar la validación: {'; '.join(problems)}.")
        if notes:
            answer += "\n\nAdvertencias:\n" + "\n".join(f"- {n}" for n in dict.fromkeys(notes))
        return {
            "final_answer": answer,
            "task_completed": True,
            "messages": [AIMessage(answer)],
        }

    return validator
