"""Herramientas del agente.

Las tres primeras reutilizan las implementaciones existentes (sin reescribirlas).
Si alguna ruta de importacion difiere en el proyecto, ajustar solo estas lineas.
"""
import re
import time
from datetime import datetime
from pathlib import Path

from src.ml.prediction import estimar_merma
from src.vision.prediction import clasificar_defecto_mango

try:
    from src.rag import buscar_manual_poscosecha
except ImportError:
    from src.rag.consultar import buscar_manual_poscosecha

DIR_FICHAS = Path(__file__).resolve().parents[2] / "reports" / "fichas"
EXPEDIENTES = {}


def registrar_expediente(id_lote, expediente):
    """Guarda lo producido por el agente para que generar_ficha_calidad(id_lote) lo use."""
    EXPEDIENTES[id_lote] = expediente


def _formatear_ficha(id_lote, e):
    d = e.get("defecto")
    m = e.get("merma") or {}
    p = e.get("protocolo") or {}
    dec = e.get("decision_calidad") or {}
    lineas = [
        f"# Ficha de calidad - Lote {id_lote}",
        f"Generada: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Datos del lote",
        *[f"- {k}: {v}" for k, v in (e.get("datos_lote") or {}).items()],
        "",
        "## Evaluacion de la foto",
        f"- Clase: {d['clase']} (confianza {d['confianza']})" if d else "- No se proporciono foto",
        "",
        "## Estimacion de merma",
        f"- Merma estimada: {m.get('merma_estimada')}",
        f"- Intervalo: {m.get('intervalo')}",
        f"- Nivel de riesgo: {m.get('nivel_riesgo')}",
        "- Nota: el modelo se entreno con datos sinteticos.",
        "",
        "## Inspeccion propuesta",
        e.get("inspeccion", ""),
        "",
        "## Protocolo documental",
        p.get("texto", ""),
        "Fuentes: " + "; ".join(str(c) for c in p.get("citas", [])),
        "",
        "## Decision de calidad",
        f"- Aprobado: {dec.get('aprobado')}",
        f"- Revisor: {dec.get('revisor')}",
        f"- Comentario: {dec.get('comentario')}",
        "",
        "## Herramientas invocadas",
        *[f"- {h['herramienta']} ({'ok' if h['ok'] else 'error'}, {h['ms']} ms)"
          for h in e.get("herramientas_invocadas", [])],
    ]
    return "\n".join(lineas)


def generar_ficha_calidad(id_lote):
    """Genera la ficha de calidad del lote a partir de su expediente y la guarda en reports/fichas."""
    expediente = EXPEDIENTES.get(id_lote)
    if expediente is None:
        raise LookupError(f"No hay expediente registrado para el lote {id_lote}")
    texto = _formatear_ficha(id_lote, expediente)
    DIR_FICHAS.mkdir(parents=True, exist_ok=True)
    ruta = DIR_FICHAS / f"ficha_{re.sub(r'[^A-Za-z0-9_-]', '_', id_lote)}.md"
    ruta.write_text(texto, encoding="utf-8")
    return {"ruta": str(ruta), "contenido": texto}


HERRAMIENTAS = {
    "clasificar_defecto_mango": clasificar_defecto_mango,
    "estimar_merma": estimar_merma,
    "buscar_manual_poscosecha": buscar_manual_poscosecha,
    "generar_ficha_calidad": generar_ficha_calidad,
}


def invocar(nombre, **kwargs):
    """Ejecuta una herramienta y devuelve (resultado, registro). Nunca lanza:
    si falla, resultado es None y el registro lleva ok=False y el error."""
    inicio = time.perf_counter()
    registro = {
        "herramienta": nombre,
        "argumentos": {k: str(v)[:200] for k, v in kwargs.items()},
        "hora": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        resultado = HERRAMIENTAS[nombre](**kwargs)
        registro.update(ok=True, error=None)
    except Exception as exc:
        resultado = None
        registro.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    registro["ms"] = round((time.perf_counter() - inicio) * 1000)
    return resultado, registro
