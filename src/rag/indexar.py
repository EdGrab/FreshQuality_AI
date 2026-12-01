"""Construye (o reconstruye) el índice vectorial.

Uso, desde la raíz del proyecto:
    python -m src.rag.indexar                                   # data/docs -> colección 'principal'
    python -m src.rag.indexar --extra data/docs_pruebas --coleccion pruebas   # corpus + envenenados
"""
import argparse
from pathlib import Path

from . import config as C
from .extraccion import extraer_directorio
from .fragmentacion import fragmentar_documento
from .indice import AlmacenChroma, Embedder, guardar_manifiesto
from .limpieza import limpiar_documento
from .seguridad import detectar

META_CAMPOS = ("doc_id", "titulo", "pagina", "tipo", "archivo", "url", "licencia")


def indexar(dir_docs: Path, almacen, embedder, dir_manifiesto: Path = C.DIR_CHROMA,
            dirs_extra=()) -> dict:
    docs, avisos = extraer_directorio(dir_docs)
    for extra in dirs_extra:                      # p. ej. corpus real + documentos envenenados
        d, a = extraer_directorio(extra)
        docs, avisos = docs + d, avisos + a
    ids = [d["doc_id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Hay doc_id repetidos entre los directorios indexados")
    if not docs:
        raise FileNotFoundError(f"No hay documentos (.pdf, .md, .txt) en {dir_docs}. "
                                "Agrega el corpus y vuelve a ejecutar.")
    fragmentos = [f for d in docs for f in fragmentar_documento(limpiar_documento(d))]
    if not fragmentos:
        raise ValueError(f"No se obtuvo texto de {dir_docs} (¿PDF escaneado sin OCR?)")
    for f in fragmentos:
        f["sospechoso"] = bool(detectar(f["texto"]))
    paginas_vacias = {d["doc_id"]: sum(1 for p in d["paginas"] if len(p.strip()) < 20) for d in docs}
    for doc_id, n in paginas_vacias.items():
        if n:
            avisos.append(f"{doc_id}: {n} páginas sin texto extraíble (imágenes o escaneo)")

    almacen.reiniciar()
    almacen.agregar(
        ids=[f["id"] for f in fragmentos],
        textos=[f["texto"] for f in fragmentos],
        embeddings=embedder.documentos([f["texto"] for f in fragmentos]),
        metadatos=[{**{k: f[k] for k in META_CAMPOS}, "sospechoso": f["sospechoso"]} for f in fragmentos],
    )
    resumen = {
        "coleccion": almacen.nombre, "modelo_embeddings": embedder.nombre, "dir_docs": [str(dir_docs)] + [str(x) for x in dirs_extra],
        "documentos": [{"doc_id": d["doc_id"], "titulo": d["titulo"], "tipo": d["tipo"],
                        "archivo": d["archivo"], "hash": d["hash"], "paginas": len(d["paginas"]),
                        "fragmentos": sum(f["doc_id"] == d["doc_id"] for f in fragmentos)} for d in docs],
        "total_fragmentos": len(fragmentos),
        "fragmentos_sospechosos": [f["id"] for f in fragmentos if f["sospechoso"]],
        "parametros": {"tam_fragmento": C.TAM_FRAGMENTO, "solape": C.SOLAPE},
        "avisos": avisos,
    }
    guardar_manifiesto(almacen.nombre, resumen, dir_manifiesto)
    return resumen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, default=C.DIR_DOCS)
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="directorios adicionales")
    ap.add_argument("--coleccion", default=C.COLECCION)
    args = ap.parse_args()
    r = indexar(args.docs, AlmacenChroma(args.coleccion), Embedder(), dirs_extra=args.extra)
    print(f"Colección '{r['coleccion']}': {len(r['documentos'])} documentos, {r['total_fragmentos']} fragmentos")
    for d in r["documentos"]:
        print(f"  {d['doc_id']:<30} {d['paginas']:>4} págs  {d['fragmentos']:>4} frags  [{d['tipo']}]")
    if r["fragmentos_sospechosos"]:
        print(f"Fragmentos con posibles instrucciones maliciosas: {len(r['fragmentos_sospechosos'])}")
    for a in r["avisos"]:
        print("AVISO:", a)


if __name__ == "__main__":
    main()
