"""Paso 7 y orquestación: recuperar -> sanear -> generar -> validar.

Función pública: buscar_manual_poscosecha(consulta) -> dict
"""
import time
from typing import Callable, List, Optional

from . import config as C
from .generacion import preparar_contexto, validar_respuesta
from .schemas import Fragmento, ResultadoRAG, RespuestaLLM

MENSAJE_SIN_EVIDENCIA = ("La documentación disponible no contiene información suficiente para "
                         "responder esta consulta.")
AVISO_FICTICIO = ("Parte de la respuesta proviene de documentos internos ficticios creados para "
                  "la demostración, no de fuentes técnicas reales.")
MAX_CONSULTA = 1000


class MotorRAG:
    """Dependencias inyectables (embedder, almacén, LLM) para poder probarlo sin modelos."""

    def __init__(self, embedder=None, almacen=None,
                 responder: Optional[Callable[[str, str], RespuestaLLM]] = None,
                 responder_sin_rag: Optional[Callable[[str], str]] = None,
                 k: int = C.K, sim_minima: float = C.SIM_MINIMA, coleccion: str = C.COLECCION):
        if embedder is None or almacen is None:
            from .indice import AlmacenChroma, Embedder, leer_manifiesto
            man = leer_manifiesto(coleccion)
            if man is None:
                raise FileNotFoundError(f"No existe el índice '{coleccion}'. Ejecuta: python -m src.rag.indexar")
            embedder = embedder or Embedder(man["modelo_embeddings"])
            almacen = almacen or AlmacenChroma(coleccion)
        self._emb, self._almacen = embedder, almacen
        self._responder, self._responder_sin_rag = responder, responder_sin_rag
        self.k, self.sim_minima = k, sim_minima

    def _llm(self):
        if self._responder is None:
            from src.llm.proveedor import cargar_config, construir_respondedor_rag
            self._responder = construir_respondedor_rag(cargar_config(), C.NUM_CTX, C.NUM_PREDICT)
        return self._responder

    # -- recuperación
    def recuperar(self, consulta: str, k: Optional[int] = None) -> List[Fragmento]:
        k = k or self.k
        candidatos = self._almacen.consultar(self._emb.consulta(consulta), max(C.CANDIDATOS, k))
        elegidos, por_pagina = [], {}
        for c in candidatos:                       # ya vienen ordenados por similitud
            if c["similitud"] < self.sim_minima:
                continue
            clave = (c["doc_id"], c["pagina"])
            if por_pagina.get(clave, 0) >= C.MAX_POR_PAGINA:   # diversidad: no llenar todo con una página
                continue
            por_pagina[clave] = por_pagina.get(clave, 0) + 1
            elegidos.append(c)
            if len(elegidos) == k:
                break
        return [Fragmento(n=i, fragmento_id=c["id"], doc_id=c["doc_id"], titulo=c["titulo"],
                          pagina=int(c["pagina"]), tipo=c["tipo"], url=c.get("url", ""),
                          similitud=round(float(c["similitud"]), 4),
                          sospechoso=bool(c.get("sospechoso", False)), texto=c["texto"])
                for i, c in enumerate(elegidos, start=1)]

    # -- RAG completo
    def buscar(self, consulta: str, k: Optional[int] = None, generar: bool = True) -> ResultadoRAG:
        t0 = time.perf_counter()
        consulta = (consulta or "").strip() if isinstance(consulta, str) else ""
        if not consulta:
            return ResultadoRAG(consulta="", estado="consulta_invalida",
                                respuesta="La consulta está vacía.", requiere_revision_humana=True)
        advertencias = []
        if len(consulta) > MAX_CONSULTA:
            consulta = consulta[:MAX_CONSULTA]
            advertencias.append(f"La consulta se recortó a {MAX_CONSULTA} caracteres")

        frags = self.recuperar(consulta, k)
        ficticio = any(f.tipo == "interno_ficticio" for f in frags)
        base = dict(consulta=consulta, fragmentos=frags, contiene_documentos_ficticios=ficticio)
        if not frags:
            return ResultadoRAG(**base, estado="sin_evidencia", respuesta=MENSAJE_SIN_EVIDENCIA,
                                advertencias=advertencias, tiempo_s=round(time.perf_counter() - t0, 2))
        contexto, avisos_seg, saneados = preparar_contexto(frags)
        advertencias += avisos_seg
        if not generar:
            return ResultadoRAG(**base, estado="solo_recuperacion", respuesta="", advertencias=advertencias,
                                tiempo_s=round(time.perf_counter() - t0, 2))
        try:
            r = self._llm()(consulta, contexto)
        except Exception as exc:
            advertencias.append(f"No fue posible generar la respuesta con el LLM ({exc}); "
                                "se muestran los fragmentos recuperados")
            return ResultadoRAG(**base, estado="solo_recuperacion", respuesta="", advertencias=advertencias,
                                requiere_revision_humana=True, tiempo_s=round(time.perf_counter() - t0, 2))

        if not r.suficiente:
            return ResultadoRAG(**base, estado="sin_evidencia", respuesta=MENSAJE_SIN_EVIDENCIA,
                                advertencias=advertencias, tiempo_s=round(time.perf_counter() - t0, 2))
        texto, citas, avisos_val, revision = validar_respuesta(r, frags)
        advertencias += avisos_val
        if ficticio and any(c.tipo == "interno_ficticio" for c in citas):
            advertencias.append(AVISO_FICTICIO)
        cita_saneada = any(c.n in saneados for c in citas)   # citó un fragmento con contenido retirado
        return ResultadoRAG(**base, estado="respondido", respuesta=texto, citas=citas,
                            advertencias=advertencias, requiere_revision_humana=revision or cita_saneada,
                            tiempo_s=round(time.perf_counter() - t0, 2))

    # -- línea base para la evaluación
    def responder_sin_rag(self, consulta: str) -> ResultadoRAG:
        t0 = time.perf_counter()
        if self._responder_sin_rag is None:
            from src.llm.proveedor import cargar_config, construir_respondedor_sin_rag
            self._responder_sin_rag = construir_respondedor_sin_rag(cargar_config(), C.NUM_PREDICT)
        texto = self._responder_sin_rag(consulta).strip()
        return ResultadoRAG(consulta=consulta, estado="respondido", respuesta=texto, modo="sin_rag",
                            advertencias=["Respuesta sin documentos de referencia: no verificable"],
                            requiere_revision_humana=True, tiempo_s=round(time.perf_counter() - t0, 2))


_MOTOR: Optional[MotorRAG] = None


def _motor() -> MotorRAG:
    global _MOTOR
    if _MOTOR is None:
        _MOTOR = MotorRAG()
    return _MOTOR


def buscar_manual_poscosecha(consulta: str) -> dict:
    """Busca en los manuales de poscosecha indexados y responde con citas (documento y página).

    Devuelve: consulta, estado ('respondido'|'sin_evidencia'|'solo_recuperacion'|'consulta_invalida'),
    respuesta, citas, fragmentos, advertencias, requiere_revision_humana,
    contiene_documentos_ficticios, modo, tiempo_s.
    Lanza FileNotFoundError si aún no se construyó el índice.
    """
    return _motor().buscar(consulta).model_dump()


def responder_sin_rag(consulta: str) -> dict:
    """Misma pregunta al LLM sin documentos (solo para la comparación de la evaluación)."""
    return _motor().responder_sin_rag(consulta).model_dump()

