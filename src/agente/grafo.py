"""Grafo LangGraph: recibir_lote -> evaluar_foto -> estimar_merma -> recuperar_protocolo
-> proponer_inspeccion -> aprobar_por_calidad -> generar_ficha_calidad.

Cualquier error o condicion de incertidumbre desvia el flujo a derivar_a_revision,
sin generar recomendacion ni ficha.
"""
import functools
import logging
import operator
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

try:
    from langgraph.errors import GraphBubbleUp  # senal interna de interrupt(); no es un error
except ImportError:
    GraphBubbleUp = ()

from .herramientas import invocar, registrar_expediente

logger = logging.getLogger(__name__)

UMBRAL_CONFIANZA_FOTO = 0.60

# Politica de inspeccion por nivel de riesgo: valores provisionales, a definir por Calidad.
POLITICA_INSPECCION = {
    "bajo": "Muestreo de rutina al ingreso.",
    "medio": "Muestreo reforzado y revision de las condiciones de almacenamiento.",
    "alto": "Inspeccion completa del lote antes de su despacho.",
}


class Estado(TypedDict, total=False):
    id_lote: str
    datos_lote: dict
    ruta_imagen: Optional[str]
    defecto: Optional[dict]
    merma: Optional[dict]
    protocolo: Optional[dict]
    inspeccion: str
    decision_calidad: Optional[dict]
    ficha: Optional[dict]
    estado_final: str
    # Listas acumulativas: cada nodo devuelve solo lo que agrega.
    errores: Annotated[list, operator.add]
    motivos_incertidumbre: Annotated[list, operator.add]
    herramientas_invocadas: Annotated[list, operator.add]
    trazas: Annotated[list, operator.add]


def _campo(obj, *nombres, default=None):
    """Lee un campo de un dict u objeto probando varios nombres posibles."""
    for n in nombres:
        if isinstance(obj, dict):
            if n in obj:
                return obj[n]
        elif hasattr(obj, n):
            return getattr(obj, n)
    return default


def nodo(fn):
    """Agrega traza por nodo y convierte excepciones inesperadas en errores del estado."""

    @functools.wraps(fn)
    def envoltura(estado):
        inicio = time.perf_counter()
        try:
            cambios = fn(estado) or {}
            ok, error = True, None
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.exception("Fallo en el nodo %s", fn.__name__)
            cambios = {"errores": [f"{fn.__name__}: {type(exc).__name__}: {exc}"]}
            ok, error = False, str(exc)
        traza = {
            "nodo": fn.__name__,
            "hora": datetime.now().isoformat(timespec="seconds"),
            "ms": round((time.perf_counter() - inicio) * 1000),
            "ok": ok and not cambios.get("errores"),
            "error": error,
            "campos_actualizados": sorted(cambios.keys()),
        }
        return {**cambios, "trazas": [traza]}

    return envoltura


# ---------------------------------------------------------------- nodos

@nodo
def recibir_lote(estado):
    errores = []
    if not str(estado.get("id_lote", "")).strip():
        errores.append("Falta id_lote.")
    if not isinstance(estado.get("datos_lote"), dict) or not estado["datos_lote"]:
        errores.append("datos_lote debe ser un diccionario no vacio.")
    ruta = estado.get("ruta_imagen")
    if ruta and not Path(ruta).is_file():
        errores.append(f"No existe la imagen indicada: {ruta}")
    return {"errores": errores}


@nodo
def evaluar_foto(estado):
    ruta = estado.get("ruta_imagen")
    if not ruta:
        return {"defecto": None}  # la foto es opcional
    res, reg = invocar("clasificar_defecto_mango", ruta_imagen=ruta)
    if not reg["ok"]:
        return {
            "herramientas_invocadas": [reg],
            "motivos_incertidumbre": [f"No se pudo clasificar la foto: {reg['error']}"],
        }
    clase = _campo(res, "clase", "etiqueta", "clase_predicha", "prediccion")
    confianza = _campo(res, "confianza", "probabilidad", "score")
    motivos = []
    if clase is None or confianza is None:
        motivos.append("El resultado de vision no incluye clase o confianza interpretables.")
    elif float(confianza) < UMBRAL_CONFIANZA_FOTO:
        motivos.append(f"Confianza de la foto insuficiente ({float(confianza):.2f} < {UMBRAL_CONFIANZA_FOTO}).")
    return {
        "defecto": {"clase": clase, "confianza": confianza},
        "herramientas_invocadas": [reg],
        "motivos_incertidumbre": motivos,
    }


@nodo
def estimar_merma(estado):
    res, reg = invocar("estimar_merma", datos_lote=estado["datos_lote"])
    if not reg["ok"]:
        # DatosInvalidos u otro fallo: se detiene y se informa al usuario
        return {"herramientas_invocadas": [reg], "errores": [f"estimar_merma: {reg['error']}"]}
    advertencias = _campo(res, "advertencias", default=[]) or []
    return {
        "merma": res,
        "herramientas_invocadas": [reg],
        "motivos_incertidumbre": [f"Estimacion de merma poco confiable: {a}" for a in advertencias],
    }


@nodo
def recuperar_protocolo(estado):
    clase = (estado.get("defecto") or {}).get("clase")
    nivel = _campo(estado["merma"], "nivel_riesgo", default="desconocido")
    consulta = "Protocolo de inspeccion y manejo de mangos"
    consulta += f" con {clase}" if clase else ""
    consulta += f" y riesgo de merma {nivel}"
    res, reg = invocar("buscar_manual_poscosecha", consulta=consulta)
    if not reg["ok"]:
        return {"herramientas_invocadas": [reg], "errores": [f"buscar_manual_poscosecha: {reg['error']}"]}
    texto = _campo(res, "respuesta", "texto", default="") or ""
    citas = _campo(res, "citas", "fuentes", default=[]) or []
    hay_evidencia = bool(texto) and bool(citas) and bool(_campo(res, "hay_evidencia", default=True))
    motivos = [] if hay_evidencia else ["Sin evidencia documental para respaldar un protocolo."]
    return {
        "protocolo": {"consulta": consulta, "texto": texto, "citas": citas},
        "herramientas_invocadas": [reg],
        "motivos_incertidumbre": motivos,
    }


@nodo
def proponer_inspeccion(estado):
    nivel = str(_campo(estado["merma"], "nivel_riesgo", default="")).lower()
    base = POLITICA_INSPECCION.get(nivel)
    if base is None:
        return {"motivos_incertidumbre": [f"Nivel de riesgo no reconocido: '{nivel}'."]}
    pasos = [base]
    clase = (estado.get("defecto") or {}).get("clase")
    if clase and not str(clase).lower().startswith("sin da"):
        pasos.append(f"Verificar en el lote el defecto detectado en la foto: {clase}.")
    pasos.append("Aplicar el protocolo documental recuperado (ver fuentes citadas).")
    return {"inspeccion": " ".join(pasos)}


@nodo
def aprobar_por_calidad(estado):
    """Intervencion humana: el grafo se pausa hasta recibir la decision del revisor."""
    propuesta = {
        "id_lote": estado["id_lote"],
        "defecto": estado.get("defecto"),
        "merma": estado.get("merma"),
        "inspeccion": estado.get("inspeccion"),
        "protocolo": estado.get("protocolo"),
        "pregunta": "Aprobar la inspeccion propuesta?",
    }
    decision = interrupt(propuesta)
    return {
        "decision_calidad": {
            "aprobado": bool(_campo(decision, "aprobado", default=False)),
            "revisor": _campo(decision, "revisor", default="sin_identificar"),
            "comentario": _campo(decision, "comentario", default=""),
        }
    }


@nodo
def generar_ficha_calidad(estado):
    registrar_expediente(
        estado["id_lote"],
        {k: estado.get(k) for k in (
            "datos_lote", "defecto", "merma", "protocolo", "inspeccion",
            "decision_calidad", "herramientas_invocadas")},
    )
    res, reg = invocar("generar_ficha_calidad", id_lote=estado["id_lote"])
    if not reg["ok"]:
        return {"herramientas_invocadas": [reg], "errores": [f"generar_ficha_calidad: {reg['error']}"],
                "estado_final": "detenido_por_error"}
    return {"ficha": res, "herramientas_invocadas": [reg], "estado_final": "completado"}


@nodo
def derivar_a_revision(estado):
    decision = estado.get("decision_calidad")
    if estado.get("errores"):
        final = "detenido_por_error"
    elif decision and not decision["aprobado"]:
        final = "rechazado_por_calidad"
    else:
        final = "derivado_a_revision_humana"
    return {"estado_final": final}


# ---------------------------------------------------------------- rutas

def _seguir_o_derivar(estado):
    return "derivar" if estado.get("errores") or estado.get("motivos_incertidumbre") else "continuar"


def _tras_aprobacion(estado):
    if estado.get("errores"):
        return "derivar"
    return "aprobado" if (estado.get("decision_calidad") or {}).get("aprobado") else "derivar"


def construir_grafo(checkpointer=None):
    g = StateGraph(Estado)
    cadena = [recibir_lote, evaluar_foto, estimar_merma, recuperar_protocolo,
              proponer_inspeccion, aprobar_por_calidad]
    for f in (*cadena, generar_ficha_calidad, derivar_a_revision):
        g.add_node(f.__name__, f)

    g.add_edge(START, "recibir_lote")
    for actual, siguiente in zip(cadena[:-2], cadena[1:-1]):
        g.add_conditional_edges(
            actual.__name__, _seguir_o_derivar,
            {"continuar": siguiente.__name__, "derivar": "derivar_a_revision"},
        )
    g.add_conditional_edges(
        "proponer_inspeccion", _seguir_o_derivar,
        {"continuar": "aprobar_por_calidad", "derivar": "derivar_a_revision"},
    )
    g.add_conditional_edges(
        "aprobar_por_calidad", _tras_aprobacion,
        {"aprobado": "generar_ficha_calidad", "derivar": "derivar_a_revision"},
    )
    g.add_edge("generar_ficha_calidad", END)
    g.add_edge("derivar_a_revision", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


# ---------------------------------------------------------------- uso

def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def _resultado(grafo, thread_id):
    snap = grafo.get_state(_config(thread_id))
    valores = dict(snap.values)
    propuesta = None
    for tarea in snap.tasks:
        for pausa in getattr(tarea, "interrupts", ()):
            propuesta = pausa.value
    pendiente = propuesta is not None
    final = valores.get("estado_final") or (
        "pendiente_aprobacion" if pendiente else "detenido_por_error" if valores.get("errores") else "indefinido"
    )
    return {"thread_id": thread_id, "estado_final": final, "pendiente_aprobacion": pendiente,
            "propuesta": propuesta, "estado": valores}


def procesar_lote(grafo, id_lote, datos_lote, ruta_imagen=None):
    """Ejecuta el agente hasta terminar o hasta quedar pendiente de aprobacion de Calidad."""
    thread_id = f"{id_lote}-{uuid.uuid4().hex[:8]}"
    grafo.invoke(
        {"id_lote": id_lote, "datos_lote": datos_lote, "ruta_imagen": ruta_imagen,
         "errores": [], "motivos_incertidumbre": [], "herramientas_invocadas": [], "trazas": []},
        _config(thread_id),
    )
    return _resultado(grafo, thread_id)


def resolver_aprobacion(grafo, thread_id, aprobado, revisor, comentario=""):
    """Reanuda un lote pausado con la decision del revisor de Calidad."""
    grafo.invoke(
        Command(resume={"aprobado": aprobado, "revisor": revisor, "comentario": comentario}),
        _config(thread_id),
    )
    return _resultado(grafo, thread_id)
