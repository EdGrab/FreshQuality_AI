"""Paso 8: preparar el contexto para el LLM y validar en código su respuesta y sus citas."""
import re
from typing import List, Tuple

from . import config as C
from .schemas import Cita, Fragmento, RespuestaLLM
from .seguridad import escapar_delimitadores, sanear, urls

_CITA = re.compile(r"\[(\d{1,2})\]")
_CIFRA = re.compile(r"\d+(?:[.,]\d+)?")


def preparar_contexto(fragmentos: List[Fragmento]) -> Tuple[str, List[str], set]:
    """Formatea los fragmentos numerados y retira oraciones con instrucciones sospechosas.
    Devuelve (contexto, avisos, números de fragmento saneados)."""
    bloques, avisos, saneados = [], [], set()
    for f in fragmentos:
        texto, n = sanear(escapar_delimitadores(f.texto))
        if n:
            saneados.add(f.n)
            avisos.append(f"Se retiraron {n} oración(es) con posibles instrucciones maliciosas del "
                          f"fragmento [{f.n}] ({f.doc_id}, p. {f.pagina})")
        bloques.append(f'<fragmento n="{f.n}" documento="{f.titulo}" pagina="{f.pagina}">\n'
                       f"{texto}\n</fragmento>")
    return "\n\n".join(bloques), avisos, saneados


def _cifras(texto: str) -> set:
    return {c.replace(",", ".") for c in _CIFRA.findall(texto)}


def validar_respuesta(r: RespuestaLLM, fragmentos: List[Fragmento]) -> Tuple[str, List[Cita], List[str], bool]:
    """Comprueba citas, cifras y enlaces. Devuelve (texto, citas, advertencias, requiere_revision)."""
    por_n = {f.n: f for f in fragmentos}
    texto = r.respuesta.strip()
    advertencias, revision = [], False

    en_texto = [int(n) for n in _CITA.findall(texto)]
    invalidas = sorted({n for n in en_texto + list(r.citas) if n not in por_n})
    if invalidas:
        advertencias.append(f"Se eliminaron citas a fragmentos inexistentes: {invalidas}")
        texto = _CITA.sub(lambda m: m.group(0) if int(m.group(1)) in por_n else "", texto)
        revision = True
    usadas = sorted({n for n in en_texto + list(r.citas) if n in por_n})

    if not usadas:
        advertencias.append("La respuesta no cita ningún fragmento: no es verificable")
        revision = True
    elif not _CITA.search(texto):
        texto += " " + "".join(f"[{n}]" for n in usadas)     # citas solo en el campo estructurado

    fuente = " ".join(por_n[n].texto for n in usadas) if usadas else ""
    sin_respaldo = sorted(_cifras(_CITA.sub("", texto)) - _cifras(fuente))
    if sin_respaldo:
        advertencias.append(f"Cifras que no aparecen en los fragmentos citados: {sin_respaldo}")
        revision = True

    urls_extra = urls(texto) - urls(" ".join(f.texto for f in fragmentos))
    if urls_extra:
        advertencias.append("La respuesta incluía enlaces que no están en los documentos; se retiraron")
        for u in urls_extra:
            texto = texto.replace(u, "[enlace retirado]")
        revision = True

    citas = [Cita(n=n, fragmento_id=por_n[n].fragmento_id, doc_id=por_n[n].doc_id,
                  titulo=por_n[n].titulo, pagina=por_n[n].pagina, tipo=por_n[n].tipo, url=por_n[n].url,
                  extracto=por_n[n].texto[:C.MAX_CHARS_CITA]) for n in usadas]
    return texto, citas, advertencias, revision
