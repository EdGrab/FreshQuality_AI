"""Pasos 3 y 4: dividir en fragmentos sin cruzar páginas, con identificadores estables."""
from typing import List

from . import config as C

SEPARADORES = ["\n\n", "\n", ". ", "; ", ", ", " "]


def _partir(texto: str, tam: int, seps=SEPARADORES) -> List[str]:
    """Divide recursivamente por el separador más grueso posible hasta que cada pieza quepa en tam."""
    if len(texto) <= tam:
        return [texto]
    for i, sep in enumerate(seps):
        if sep in texto:
            partes = texto.split(sep)
            piezas = [p + sep for p in partes[:-1]] + [partes[-1]]
            salida = []
            for p in piezas:
                salida.extend(_partir(p, tam, seps[i + 1:]) if len(p) > tam else [p])
            return salida
    return [texto[i:i + tam] for i in range(0, len(texto), tam)]


def dividir_texto(texto: str, tam: int = C.TAM_FRAGMENTO, solape: int = C.SOLAPE) -> List[str]:
    """Agrupa piezas hasta tam caracteres; cada fragmento repite ~solape caracteres del anterior."""
    piezas = [p for p in _partir(texto, tam) if p.strip()]
    fragmentos, actual = [], ""
    for p in piezas:
        if actual and len(actual) + len(p) > tam:
            fragmentos.append(actual.strip())
            cola = actual[-solape:] if solape else ""
            corte = cola.find(" ")
            actual = (cola[corte + 1:] if corte >= 0 else cola) + p
            if len(actual) > tam:                      # el solape no debe exceder el tamaño
                actual = p
        else:
            actual += p
    if actual.strip():
        fragmentos.append(actual.strip())
    return fragmentos


def fragmentar_documento(doc: dict) -> List[dict]:
    """Devuelve fragmentos con id '<doc_id>-p<pag>-c<n>' y la página real (base 1)."""
    salida = []
    for num, texto in enumerate(doc["paginas"], start=1):
        for i, frag in enumerate(f for f in dividir_texto(texto) if len(f) >= C.MIN_FRAGMENTO):
            salida.append({
                "id": f"{doc['doc_id']}-p{num:03d}-c{i:02d}",
                "texto": frag,
                "doc_id": doc["doc_id"], "titulo": doc["titulo"], "pagina": num,
                "tipo": doc["tipo"], "archivo": doc["archivo"],
                "url": doc.get("url", ""), "licencia": doc.get("licencia", ""),
            })
    return salida
