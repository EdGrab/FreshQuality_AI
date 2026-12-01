"""Paso 1: extraer texto por página y metadatos (PDF con PyMuPDF; .md/.txt como una sola página)."""
import csv
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

from . import config as C

CAMPOS_FUENTE = ("archivo", "doc_id", "titulo", "tipo", "url", "licencia")
TIPOS = {"publico", "interno_ficticio", "prueba"}


def _slug(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:40] or "doc"


def leer_fuentes(dir_docs: Path) -> Dict[str, dict]:
    """Lee fuentes.csv (archivo, doc_id, titulo, tipo, url, licencia) indexado por nombre de archivo."""
    ruta = Path(dir_docs) / C.ARCHIVO_FUENTES
    if not ruta.is_file():
        return {}
    with ruta.open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    fuentes = {}
    for fila in filas:
        fila = {k: (fila.get(k) or "").strip() for k in CAMPOS_FUENTE}
        if fila["archivo"]:
            fuentes[fila["archivo"]] = fila
    return fuentes


def _hash(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()[:16]


def _paginas_pdf(ruta: Path) -> Tuple[List[str], dict]:
    import fitz  # PyMuPDF
    with fitz.open(ruta) as doc:
        paginas = [p.get_text("text", sort=True) for p in doc]
        meta = doc.metadata or {}
    return paginas, meta


def _secciones_md(texto: str) -> List[str]:
    """En Markdown cada sección '## ' cuenta como una 'página', para citar la sección exacta."""
    partes = [p.strip() for p in re.split(r"(?m)^(?=## )", texto)]
    partes = [p for p in partes if p]
    if len(partes) > 1 and not partes[0].startswith("## "):   # el preámbulo va con la sección 1
        partes = [partes[0] + "\n\n" + partes[1]] + partes[2:]
    return partes or [texto]


def extraer_documento(ruta: Path, fuente: dict = None) -> dict:
    """Devuelve {doc_id, titulo, tipo, url, licencia, archivo, hash, paginas: [texto por página]}."""
    ruta = Path(ruta)
    fuente = fuente or {}
    meta_pdf = {}
    if ruta.suffix.lower() == ".pdf":
        paginas, meta_pdf = _paginas_pdf(ruta)
    elif ruta.suffix.lower() == ".md":
        paginas = _secciones_md(ruta.read_text(encoding="utf-8", errors="replace"))
    else:
        paginas = [ruta.read_text(encoding="utf-8", errors="replace")]
    tipo = fuente.get("tipo") or "publico"
    if tipo not in TIPOS:
        raise ValueError(f"{ruta.name}: tipo '{tipo}' no válido; usa {sorted(TIPOS)}")
    return {
        "doc_id": fuente.get("doc_id") or _slug(ruta.stem),
        "titulo": fuente.get("titulo") or (meta_pdf.get("title") or "").strip() or ruta.stem,
        "tipo": tipo,
        "url": fuente.get("url", ""),
        "licencia": fuente.get("licencia", ""),
        "archivo": ruta.name,
        "hash": _hash(ruta),
        "paginas": paginas,
    }


def extraer_directorio(dir_docs: Path) -> Tuple[List[dict], List[str]]:
    """Extrae todos los documentos del directorio. Devuelve (documentos, avisos)."""
    dir_docs = Path(dir_docs)
    if not dir_docs.is_dir():
        raise FileNotFoundError(f"No existe el directorio de documentos: {dir_docs}")
    fuentes = leer_fuentes(dir_docs)
    docs, avisos = [], []
    for ruta in sorted(p for p in dir_docs.rglob("*") if p.suffix.lower() in C.EXTENSIONES):
        if ruta.name not in fuentes:
            avisos.append(f"{ruta.name} no está en {C.ARCHIVO_FUENTES}: se indexa sin título, URL ni licencia")
        try:
            docs.append(extraer_documento(ruta, fuentes.get(ruta.name)))
        except Exception as exc:  # un PDF dañado no detiene la indexación
            avisos.append(f"No se pudo extraer {ruta.name}: {exc}")
    ids = [d["doc_id"] for d in docs]
    repetidos = sorted({i for i in ids if ids.count(i) > 1})
    if repetidos:
        raise ValueError(f"doc_id repetidos: {repetidos}")
    for nombre in sorted(set(fuentes) - {d["archivo"] for d in docs}):
        avisos.append(f"{nombre} figura en {C.ARCHIVO_FUENTES} pero no se encontró el archivo")
    return docs, avisos
