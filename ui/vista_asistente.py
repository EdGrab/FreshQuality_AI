"""Pantalla del asistente: chat sobre src.llm.asistente.

La interfaz solo llama a la funcion publica responder(); no accede directamente
a Ollama, al RAG ni a ChromaDB. El asistente no guarda memoria entre consultas,
por lo que el historial vive unicamente en st.session_state.
"""
import re

import streamlit as st

from src.llm.asistente import MENSAJE_INDICE_NO_DISPONIBLE, responder
from src.llm.schemas import RespuestaAsistente

SIN_CITAS = RespuestaAsistente.model_fields["evidencia_documental"].default

ETIQUETAS = {
    "respuesta": "Respuesta",
    "aclaracion": "Se necesitan más datos",
    "sin_evidencia": "Sin evidencia documental suficiente",
}
# Textos con los que el asistente avisa que el LLM no respondio.
MARCAS_LLM = ("modelo de lenguaje", "El LLM no pudo", "con el LLM")
# El asistente usa esta frase cuando solo entrega los fragmentos recuperados.
MARCA_RECUPERACION = "se muestran los fragmentos recuperados"
_RE_FRAGMENTO = re.compile(r"^(.+?, p\. \d+): (.*)$", re.DOTALL)
EJEMPLOS = (
    "¿Qué condiciones se recomiendan para almacenar mango?",
    "¿Qué criterios de calidad debe cumplir el mango?",
    "Estima la merma a 20 °C, 80 % de humedad, 5 días, en caja.",
)


# ---------------------------------------------------------------- estado

def _iniciar_estado():
    st.session_state.setdefault("chat_historial", [])
    st.session_state.setdefault("chat_aclaracion", None)


def _limpiar():
    st.session_state["chat_historial"] = []
    st.session_state["chat_aclaracion"] = None


def _volver():
    st.session_state["vista"] = "inicio"


def _reintentar():
    """Quita el error (y la pregunta asociada) y deja la consulta pendiente."""
    historial = st.session_state["chat_historial"]
    if historial and historial[-1]["rol"] == "error":
        consulta = historial.pop()["consulta"]
        if historial and historial[-1]["rol"] == "usuario":
            historial.pop()
        st.session_state["chat_pendiente"] = consulta


# ---------------------------------------------------------------- presentacion

def _fuentes(respuesta):
    texto = (respuesta.evidencia_documental or "").strip()
    if not texto or texto == SIN_CITAS:
        return []
    return [linea.strip() for linea in texto.splitlines() if linea.strip()]


def _mostrar_merma(merma):
    c1, c2, c3 = st.columns(3)
    c1.metric("Merma estimada", f"{merma.merma_estimada:.2f} %")
    if len(merma.intervalo) == 2:
        c2.metric("Intervalo aproximado", f"{merma.intervalo[0]:.2f} a {merma.intervalo[1]:.2f} %")
    c3.metric("Nivel de riesgo", str(merma.nivel_riesgo).capitalize())


def _es_recuperacion(r):
    return r.tipo == "respuesta" and any(MARCA_RECUPERACION in a for a in r.advertencias)


def _fragmentos(resumen):
    """Separa el texto 'titulo, p. N: extracto' que arma el asistente en [(referencia, texto)].
    Devuelve [] si el formato no coincide, y entonces se muestra el texto tal cual."""
    salida = []
    for bloque in resumen.split("\n\n"):
        m = _RE_FRAGMENTO.match(bloque.strip())
        if m:
            salida.append([m.group(1), m.group(2).strip()])
        elif salida:
            salida[-1][1] += "\n\n" + bloque.strip()
        else:
            return []
    return salida


def _mostrar_pasajes(fragmentos):
    st.caption("Pasajes recuperados (sin respuesta redactada)")
    st.markdown("El asistente no pudo redactar una respuesta. Estos son los pasajes del manual más "
                "relacionados con la consulta; no constituyen una respuesta verificada.")
    st.caption("Fuentes documentales")
    st.markdown("\n".join(f"- {ref}" for ref in dict.fromkeys(f[0] for f in fragmentos)))
    for ref, texto in fragmentos:
        with st.expander(ref):
            st.text(texto)


def _mostrar_respuesta(r):
    fragmentos = _fragmentos(r.resumen) if _es_recuperacion(r) else []
    if r.resumen == MENSAJE_INDICE_NO_DISPONIBLE:
        st.error(r.resumen)
    elif fragmentos:
        _mostrar_pasajes(fragmentos)
    else:
        st.caption(ETIQUETAS.get(r.tipo, "Respuesta"))
        st.markdown(r.resumen)

    if r.interpretacion:
        st.markdown(r.interpretacion)
    if r.preguntas_aclaracion:
        st.markdown("\n".join(f"- {p}" for p in r.preguntas_aclaracion))
    if r.resultados_calculados.merma:
        _mostrar_merma(r.resultados_calculados.merma)

    if any(marca in a for a in r.advertencias for marca in MARCAS_LLM):
        st.warning("No se generó una respuesta con el modelo de lenguaje. Revisa las advertencias "
                   "y que Ollama esté en ejecución.")

    fuentes = _fuentes(r)
    if fuentes:
        st.caption("Fuentes documentales")
        st.markdown("\n".join(f"- {f}" for f in fuentes))
    elif r.tipo == "respuesta" and not r.resultados_calculados.merma and not fragmentos:
        st.caption("Esta respuesta no tiene fuentes documentales asociadas.")

    if r.requiere_revision_humana:
        st.markdown("**Requiere revisión humana antes de usar este resultado.**")
    if r.limitaciones:
        with st.expander("Limitaciones"):
            st.markdown("\n".join(f"- {x}" for x in r.limitaciones))
    if r.advertencias:
        with st.expander("Advertencias"):
            st.markdown("\n".join(f"- {x}" for x in r.advertencias))


def _mostrar_error(mensaje, con_boton):
    st.error("No fue posible obtener respuesta del asistente. Verifica que Ollama esté en "
             "ejecución y que el índice documental exista.")
    with st.expander("Detalle técnico"):
        st.code(mensaje["detalle"])
    if con_boton:
        st.button("Reintentar", key="chat_reintentar", on_click=_reintentar)


# ---------------------------------------------------------------- consulta

def _consultar(texto):
    # El asistente no recuerda turnos previos: si la ultima respuesta pidio datos,
    # se envia junto con ellos lo que el usuario ya habia escrito.
    previo = st.session_state["chat_aclaracion"]
    enviada = f"{previo}. {texto}" if previo else texto

    historial = st.session_state["chat_historial"]
    historial.append({"rol": "usuario", "texto": texto})
    with st.chat_message("user"):
        st.markdown(texto)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Consultando los documentos y generando la respuesta..."):
                respuesta = responder(enviada)
        except Exception as exc:
            error = {"rol": "error", "consulta": texto, "detalle": f"{type(exc).__name__}: {exc}"}
            historial.append(error)
            _mostrar_error(error, con_boton=True)
            return
        historial.append({"rol": "asistente", "respuesta": respuesta})
        st.session_state["chat_aclaracion"] = enviada if respuesta.tipo == "aclaracion" else None
        _mostrar_respuesta(respuesta)


def pantalla_asistente():
    _iniciar_estado()

    izquierda, derecha = st.columns([3, 1])
    izquierda.button("Volver al inicio", on_click=_volver)
    derecha.button("Limpiar conversación", on_click=_limpiar, width="stretch")

    with st.container(key="cabecera"):
        st.title("ASISTENTE")
        st.caption("FreshQuality AI — Asistente especializado en conservación y calidad de mangos")
    st.divider()

    historial = st.session_state["chat_historial"]
    if not historial:
        with st.container(key="ejemplos"):
            st.caption("Ejemplos de consulta")
            st.markdown("\n".join(f"- {e}" for e in EJEMPLOS))

    for i, mensaje in enumerate(historial):
        if mensaje["rol"] == "usuario":
            with st.chat_message("user"):
                st.markdown(mensaje["texto"])
        elif mensaje["rol"] == "asistente":
            with st.chat_message("assistant"):
                _mostrar_respuesta(mensaje["respuesta"])
        else:
            with st.chat_message("assistant"):
                _mostrar_error(mensaje, con_boton=(i == len(historial) - 1))

    pendiente = st.session_state.pop("chat_pendiente", None)
    texto = st.chat_input("Escribe tu consulta...", max_chars=1000) or pendiente
    if texto and texto.strip():
        _consultar(texto.strip())