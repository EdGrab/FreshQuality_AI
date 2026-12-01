"""Pasos 5 y 6: embeddings (Sentence Transformers) y almacenamiento vectorial (ChromaDB)."""
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from . import config as C


class Embedder:
    """Envoltura de SentenceTransformer. Para modelos e5 agrega los prefijos 'query:'/'passage:'."""

    def __init__(self, modelo: str = C.EMB_MODELO, dispositivo: str = C.EMB_DISPOSITIVO):
        from sentence_transformers import SentenceTransformer
        self.nombre = modelo
        self._m = SentenceTransformer(modelo, device=dispositivo)
        self._e5 = "e5" in modelo.lower()

    def _cod(self, textos: List[str]) -> List[List[float]]:
        v = self._m.encode(textos, batch_size=C.EMB_LOTE, normalize_embeddings=True,
                           show_progress_bar=len(textos) > 64)
        return v.tolist()

    def documentos(self, textos: List[str]) -> List[List[float]]:
        return self._cod([("passage: " + t) if self._e5 else t for t in textos])

    def consulta(self, texto: str) -> List[float]:
        return self._cod([("query: " + texto) if self._e5 else texto])[0]


def coseno(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


class AlmacenChroma:
    """Colección persistente de ChromaDB. La similitud se recalcula en coseno al consultar,
    así el resultado no depende de la métrica configurada en la colección."""

    def __init__(self, coleccion: str = C.COLECCION, directorio: Path = C.DIR_CHROMA):
        import chromadb
        Path(directorio).mkdir(parents=True, exist_ok=True)
        self._cliente = chromadb.PersistentClient(path=str(directorio))
        self.nombre = coleccion
        self._col = self._cliente.get_or_create_collection(coleccion, metadata={"hnsw:space": "cosine"})

    def reiniciar(self):
        self._cliente.delete_collection(self.nombre)
        self._col = self._cliente.get_or_create_collection(self.nombre, metadata={"hnsw:space": "cosine"})

    def agregar(self, ids, textos, embeddings, metadatos, lote: int = 500):
        for i in range(0, len(ids), lote):
            self._col.add(ids=ids[i:i + lote], documents=textos[i:i + lote],
                          embeddings=embeddings[i:i + lote], metadatas=metadatos[i:i + lote])

    def contar(self) -> int:
        return self._col.count()

    def consultar(self, emb, n: int) -> List[dict]:
        n = min(n, self.contar())
        if n == 0:
            return []
        r = self._col.query(query_embeddings=[emb], n_results=n,
                            include=["documents", "metadatas", "embeddings"])
        return [{"id": i, "texto": t, **m, "similitud": coseno(emb, e)}
                for i, t, m, e in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["embeddings"][0])]


class AlmacenMemoria:
    """Mismo contrato que AlmacenChroma, en memoria (para pruebas)."""

    def __init__(self, coleccion: str = "memoria"):
        self.nombre, self._filas = coleccion, []

    def reiniciar(self):
        self._filas = []

    def agregar(self, ids, textos, embeddings, metadatos, lote: int = 500):
        self._filas += [{"id": i, "texto": t, "emb": e, **m} for i, t, e, m in zip(ids, textos, embeddings, metadatos)]

    def contar(self) -> int:
        return len(self._filas)

    def consultar(self, emb, n: int) -> List[dict]:
        filas = [{**{k: v for k, v in f.items() if k != "emb"}, "similitud": coseno(emb, f["emb"])}
                 for f in self._filas]
        return sorted(filas, key=lambda f: -f["similitud"])[:n]


def ruta_manifiesto(coleccion: str, directorio: Path = C.DIR_CHROMA) -> Path:
    return Path(directorio) / f"indice_{coleccion}.json"


def guardar_manifiesto(coleccion: str, datos: Dict, directorio: Path = C.DIR_CHROMA):
    ruta = ruta_manifiesto(coleccion, directorio)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = {**datos, "fecha": datetime.now().isoformat(timespec="seconds")}
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


def leer_manifiesto(coleccion: str, directorio: Path = C.DIR_CHROMA) -> Optional[Dict]:
    ruta = ruta_manifiesto(coleccion, directorio)
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else None
