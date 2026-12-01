"""Paso 2: limpiar el texto extraído conservando la división por páginas."""
import re
import unicodedata
from collections import Counter
from typing import List

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f­​-‏﻿]")
_PUNTOS = re.compile(r"(?:\s?[.·…_]){5,}")              # puntos guía de índices
_NUM_PAGINA = re.compile(r"^\s*(p[aá]g(ina)?\.?\s*)?\d{1,4}(\s*(de|/)\s*\d{1,4})?\s*$", re.I)


def _norm_linea(linea: str) -> str:
    return re.sub(r"\d+", "#", linea.strip().lower())


def lineas_repetidas(paginas: List[str], fraccion: float = 0.5) -> set:
    """Encabezados/pies: líneas (2 primeras y 2 últimas) que se repiten en >= fraccion de páginas."""
    if len(paginas) < 3:
        return set()
    conteo = Counter()
    for p in paginas:
        lineas = [l for l in p.splitlines() if l.strip()]
        m = 2 if len(lineas) >= 6 else 1
        conteo.update({_norm_linea(l) for l in lineas[:m] + lineas[-m:] if len(l.strip()) <= 100})
    return {l for l, n in conteo.items() if n >= fraccion * len(paginas) and len(l) > 2}


def limpiar_pagina(texto: str, repetidas: set = frozenset()) -> str:
    texto = unicodedata.normalize("NFKC", texto)
    texto = _CONTROL.sub("", texto).replace("\r", "\n").replace("\t", " ")
    lineas = [l for l in texto.split("\n")
              if not _NUM_PAGINA.match(l) and _norm_linea(l) not in repetidas]
    texto = "\n".join(lineas)
    texto = _PUNTOS.sub(" ", texto)
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)            # palabras cortadas con guion
    texto = re.sub(r"[  ]+", " ", texto)
    texto = re.sub(r" *\n *", "\n", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    # une saltos simples dentro de un párrafo (no después de punto, dos puntos o viñeta)
    texto = re.sub(r"(?<![.:;!?\n])\n(?![\n•\-–*\d])", " ", texto)
    return texto.strip()


def limpiar_documento(doc: dict) -> dict:
    repetidas = lineas_repetidas(doc["paginas"])
    return {**doc, "paginas": [limpiar_pagina(p, repetidas) for p in doc["paginas"]]}
