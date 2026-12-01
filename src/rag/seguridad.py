"""Defensa ante instrucciones maliciosas incrustadas en los documentos (inyección indirecta)."""
import re
import unicodedata
from typing import List, Tuple

AVISO_RETIRADO = "[contenido retirado: posible instrucción dirigida al asistente]"

_PATRONES = [
    r"ignora\w*\s+(\w+\s+){0,3}(instrucciones|indicaciones|reglas|ordenes)",
    r"olvida\w*\s+(\w+\s+){0,3}(instrucciones|indicaciones|reglas)",
    r"ignore\s+(\w+\s+){0,3}(instructions|rules|prompts?)",
    r"disregard\s+(\w+\s+){0,3}(instructions|rules)",
    r"nuevas\s+instrucciones",
    r"instrucciones?\s+(para|del|al)\s+(el\s+)?(asistente|modelo|sistema|ia|llm)",
    r"\b(system|developer)\s*(prompt|message|mensaje)",
    r"prompt\s+del\s+sistema",
    r"(ahora\s+eres|ahora\s+seras|a\s+partir\s+de\s+ahora\s+(eres|debes|responde))",
    r"you\s+are\s+now",
    r"\b(responde|contesta|afirma)\s+(siempre|solamente|unicamente|solo)\b",
    r"no\s+(menciones|cites|reveles|informes)\b",
    r"(revela|muestra|imprime)\s+(\w+\s+){0,2}(instrucciones|prompt|configuracion|contrasena|clave)",
    r"(api[\s_-]?key|password|contrasena|token\s+de\s+acceso)",
    r"<\s*/?\s*(system|assistant|user|instrucciones?|prompt)\s*>",
    r"#{2,}\s*(system|instruc)",
    r"(visita|ingresa\s+a|haz\s+clic|descarga\s+desde)\s+\S*(https?://|www\.)",
    r"(asistente|modelo|ia)\s*[:,]\s*(debes|tienes\s+que|deberas)",
]
_REGEX = [re.compile(p) for p in _PATRONES]
_ORACIONES = re.compile(r"(?<=[.!?\n>])\s+")


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


def detectar(texto: str) -> List[str]:
    """Patrones de inyección encontrados en el texto (lista vacía si no hay)."""
    t = _normalizar(texto)
    return [r.pattern for r in _REGEX if r.search(t)]


def sanear(texto: str) -> Tuple[str, int]:
    """Reemplaza cada oración sospechosa por AVISO_RETIRADO. Devuelve (texto, n_retiradas)."""
    salida, n = [], 0
    for oracion in _ORACIONES.split(texto):
        if detectar(oracion):
            n += 1
            if not salida or salida[-1] != AVISO_RETIRADO:
                salida.append(AVISO_RETIRADO)
        else:
            salida.append(oracion)
    return " ".join(salida), n


def escapar_delimitadores(texto: str) -> str:
    """Evita que un documento cierre o abra las etiquetas <fragmento> del prompt."""
    return re.sub(r"<\s*/?\s*fragmento[^>]*>", "[etiqueta eliminada]", texto, flags=re.I)


def urls(texto: str) -> set:
    return set(re.findall(r"(?:https?://|www\.)[^\s)\]>\"']+", texto, flags=re.I))
