"""Interfaz Streamlit para el agente de inspección basado en LangGraph.

La vista utiliza la API pública de src.agente.grafo:
- construir_grafo()
- procesar_lote()
- resolver_aprobacion()

La aprobación humana reanuda el grafo mediante Command(resume=...), no modifica
únicamente el estado visual de Streamlit.
"""
from datetime import datetime
from pathlib import Path
import uuid

import streamlit as st

from src.agente.grafo import construir_grafo, procesar_lote, resolver_aprobacion


EMPAQUES = ["Caja", "Malla", "Granel"]
DIRECTORIO_FOTOS = Path(__file__).resolve().parents[1] / "data" / "inspecciones_agente"

ETAPAS = [
    ("recibir_lote", "Recepción"),
    ("evaluar_foto", "Visión"),
    ("estimar_merma", "ML"),
    ("recuperar_protocolo", "RAG"),
    ("proponer_inspeccion", "Análisis"),
    ("aprobar_por_calidad", "Aprobación"),
    ("generar_ficha_calidad", "Resultado"),
]


def _iniciar_estado():
    st.session_state.setdefault("agente_grafo", None)
    st.session_state.setdefault("agente_resultado", None)
    st.session_state.setdefault("agente_foto", None)


def _grafo():
    # El mismo checkpointer debe conservarse entre reruns para poder reanudar
    # exactamente el thread que quedó pausado en interrupt().
    if st.session_state["agente_grafo"] is None:
        st.session_state["agente_grafo"] = construir_grafo()
    return st.session_state["agente_grafo"]


def _guardar_fotografia(archivo, id_lote):
    if archivo is None:
        return None
    extension = Path(archivo.name).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("La fotografía debe estar en formato JPG, JPEG o PNG.")
    DIRECTORIO_FOTOS.mkdir(parents=True, exist_ok=True)
    nombre_seguro = "".join(c if c.isalnum() or c in "-_" else "_" for c in id_lote)
    ruta = DIRECTORIO_FOTOS / f"{nombre_seguro}_{uuid.uuid4().hex[:8]}{extension}"
    ruta.write_bytes(archivo.getvalue())
    return str(ruta)


def _valor(obj, clave, predeterminado=None):
    if isinstance(obj, dict):
        return obj.get(clave, predeterminado)
    return getattr(obj, clave, predeterminado)


def _mostrar_estado_etapas(resultado):
    estado = resultado.get("estado") or {}
    trazas = {t.get("nodo"): t for t in estado.get("trazas", [])}
    pendiente = resultado.get("pendiente_aprobacion", False)
    final = resultado.get("estado_final")

    st.subheader("Procesamiento del agente")
    for nodo, etiqueta in ETAPAS:
        traza = trazas.get(nodo)
        if traza:
            if traza.get("ok"):
                marca = "Completada"
            else:
                marca = "Ejecutada con incidencias"
            detalle = f"{marca} · {traza.get('ms', 0)} ms"
        elif nodo == "aprobar_por_calidad" and pendiente:
            detalle = "Pendiente de decisión humana"
        elif nodo == "generar_ficha_calidad" and final == "completado":
            detalle = "Ficha generada"
        elif final in {"detenido_por_error", "derivado_a_revision_humana",
                       "rechazado_por_calidad"}:
            detalle = "No ejecutada por derivación del flujo"
        else:
            detalle = "Pendiente"
        st.markdown(f"**{etiqueta}**  \n{detalle}")


def _mostrar_datos_y_resultados(estado):
    datos = estado.get("datos_lote") or {}
    defecto = estado.get("defecto")
    merma = estado.get("merma")
    protocolo = estado.get("protocolo") or {}

    with st.container(border=True):
        st.caption("DATOS RECIBIDOS")
        st.markdown(f"**Lote:** {estado.get('id_lote', 'No disponible')}")
        if datos:
            columnas = st.columns(2)
            campos = [
                ("Temperatura", "temperatura_c", " °C"),
                ("Humedad relativa", "humedad_relativa", " %"),
                ("Almacenamiento", "dias_almacenamiento", " días"),
                ("Empaque", "tipo_empaque", ""),
            ]
            for i, (etiqueta, clave, unidad) in enumerate(campos):
                columnas[i % 2].write(f"**{etiqueta}:** {datos.get(clave, 'No disponible')}{unidad}")

    c_vision, c_ml = st.columns(2)
    with c_vision:
        with st.container(border=True):
            st.caption("VISIÓN COMPUTACIONAL")
            if defecto:
                st.metric("Clase detectada", str(defecto.get("clase", "No disponible")))
                confianza = defecto.get("confianza")
                if confianza is not None:
                    st.metric("Confianza", f"{float(confianza) * 100:.1f} %")
            else:
                st.info("No se obtuvo una clasificación visual.")
    with c_ml:
        with st.container(border=True):
            st.caption("ESTIMACIÓN DE MERMA")
            if merma:
                valor = _valor(merma, "merma_estimada")
                riesgo = _valor(merma, "nivel_riesgo", "No disponible")
                if valor is not None:
                    st.metric("Merma estimada", f"{float(valor):.1f} %")
                intervalo = _valor(merma, "intervalo") or []
                if len(intervalo) == 2:
                    st.caption(f"Intervalo: {intervalo[0]}–{intervalo[1]} %")
                st.write(f"**Nivel de riesgo:** {riesgo}")
                if _valor(merma, "advertencias"):
                    for aviso in _valor(merma, "advertencias"):
                        st.warning(str(aviso))
            else:
                st.info("No se obtuvo una estimación de merma.")

    with st.container(border=True):
        st.caption("DOCUMENTOS RECUPERADOS · RAG")
        if protocolo:
            st.write(protocolo.get("texto") or "No se recuperó contenido documental.")
            citas = protocolo.get("citas") or []
            if citas:
                st.markdown("**Fuentes consultadas**")
                for cita in citas:
                    st.write(f"- {cita}")
        else:
            st.info("No se recuperó un protocolo documental.")


def _mostrar_aprobacion(resultado):
    propuesta = resultado.get("propuesta") or {}
    estado = resultado.get("estado") or {}
    st.subheader("Revisión de Calidad")
    st.info("El flujo está pausado. La ficha final se generará únicamente después de aprobar la propuesta.")

    with st.container(border=True):
        st.caption("PROPUESTA GENERADA")
        st.write(propuesta.get("inspeccion") or estado.get("inspeccion") or "No disponible")

        st.caption("JUSTIFICACIÓN Y RESULTADOS UTILIZADOS")
        st.write("La propuesta se construyó con la estimación de merma, la clasificación visual "
                 "cuando estuvo disponible y el protocolo documental recuperado.")
        merma = propuesta.get("merma") or estado.get("merma") or {}
        defecto = propuesta.get("defecto") or estado.get("defecto")
        protocolo = propuesta.get("protocolo") or estado.get("protocolo") or {}
        if merma:
            st.write(f"- Merma: {_valor(merma, 'merma_estimada', 'No disponible')} %")
            st.write(f"- Riesgo: {_valor(merma, 'nivel_riesgo', 'No disponible')}")
        if defecto:
            st.write(f"- Visión: {defecto.get('clase')} (confianza {defecto.get('confianza')})")
        if protocolo.get("citas"):
            st.write("- Documentos: " + "; ".join(str(x) for x in protocolo["citas"]))

        advertencias = (estado.get("errores") or []) + (estado.get("motivos_incertidumbre") or [])
        if advertencias:
            st.caption("ADVERTENCIAS")
            for aviso in advertencias:
                st.warning(aviso)

        with st.form("form_decision_calidad"):
            revisor = st.text_input("Responsable de Calidad", placeholder="Nombre del revisor")
            comentario = st.text_area("Comentario de revisión", height=90)
            aprobar, rechazar = st.columns(2)
            aceptar = aprobar.form_submit_button("Aprobar propuesta", type="primary",
                                                 use_container_width=True)
            denegar = rechazar.form_submit_button("Rechazar propuesta", use_container_width=True)

        if aceptar or denegar:
            if not revisor.strip():
                st.error("Ingrese el nombre del responsable de Calidad.")
            else:
                try:
                    with st.spinner("Registrando decisión y reanudando el grafo..."):
                        actualizado = resolver_aprobacion(
                            _grafo(),
                            resultado["thread_id"],
                            aprobado=bool(aceptar),
                            revisor=revisor.strip(),
                            comentario=comentario.strip(),
                        )
                    st.session_state["agente_resultado"] = actualizado
                    st.rerun()
                except Exception as exc:
                    st.error("No fue posible reanudar el flujo de LangGraph.")
                    with st.expander("Detalle técnico"):
                        st.code(f"{type(exc).__name__}: {exc}")


def _mostrar_ficha(resultado):
    estado = resultado.get("estado") or {}
    ficha = estado.get("ficha")
    final = resultado.get("estado_final")

    if final == "completado" and ficha:
        st.subheader("Ficha final del lote")
        contenido = ficha.get("contenido") if isinstance(ficha, dict) else None
        ruta = ficha.get("ruta") if isinstance(ficha, dict) else None
        if contenido:
            st.markdown(contenido)
        elif ruta and Path(ruta).is_file():
            st.markdown(Path(ruta).read_text(encoding="utf-8"))
        else:
            st.json(ficha)
        if ruta:
            st.caption(f"Ficha guardada en: `{ruta}`")
            if Path(ruta).is_file():
                st.download_button(
                    "Descargar ficha",
                    data=Path(ruta).read_bytes(),
                    file_name=Path(ruta).name,
                    mime="text/markdown",
                )
    elif final == "rechazado_por_calidad":
        st.warning("La propuesta fue rechazada por Calidad. No se generó una ficha final.")
    elif final == "derivado_a_revision_humana":
        st.warning("El agente derivó el lote a revisión humana. No se generó una ficha final.")
    elif final == "detenido_por_error":
        st.error("El flujo se detuvo por un error. Revisa los detalles del estado.")
    if estado.get("errores"):
        with st.expander("Errores del procesamiento"):
            for error in estado["errores"]:
                st.error(error)
    if estado.get("motivos_incertidumbre"):
        with st.expander("Motivos de incertidumbre"):
            for motivo in estado["motivos_incertidumbre"]:
                st.warning(motivo)


def pantalla_agente():
    _iniciar_estado()
    st.title("AGENTE DE INSPECCIÓN")
    st.caption("Procesamiento orquestado con LangGraph y aprobación humana de Calidad")
    st.divider()

    if st.button("Volver al inicio", key="agente_volver"):
        st.session_state["vista"] = "inicio"
        st.rerun()

    resultado = st.session_state.get("agente_resultado")
    if resultado is None:
        st.caption("01 / DATOS DEL LOTE")
        with st.form("form_agente_lote", clear_on_submit=False):
            id_lote = st.text_input("Código del lote", placeholder="Ej. L-0231")
            c1, c2 = st.columns(2)
            temperatura = c1.number_input("Temperatura (°C)", min_value=-50.0,
                                          max_value=80.0, value=12.0, step=0.5)
            humedad = c2.number_input("Humedad relativa (%)", min_value=0.0,
                                      max_value=100.0, value=85.0, step=1.0)
            dias = c1.number_input("Días de almacenamiento", min_value=0.0,
                                   max_value=3650.0, value=7.0, step=1.0)
            empaque = c2.selectbox("Tipo de empaque", EMPAQUES)
            fotografia = st.file_uploader("Fotografía del lote (JPG/PNG)",
                                          type=["jpg", "jpeg", "png"])
            ejecutar = st.form_submit_button("Ejecutar inspección inteligente",
                                             type="primary", use_container_width=True)

        if ejecutar:
            if not id_lote.strip():
                st.error("Ingrese el código del lote.")
            else:
                datos = {
                    "temperatura_c": float(temperatura),
                    "humedad_relativa": float(humedad),
                    "dias_almacenamiento": float(dias),
                    "tipo_empaque": empaque,
                }
                try:
                    ruta = _guardar_fotografia(fotografia, id_lote.strip())
                    with st.spinner("LangGraph está procesando el lote..."):
                        resultado = procesar_lote(
                            _grafo(), id_lote.strip(), datos, ruta_imagen=ruta
                        )
                    st.session_state["agente_resultado"] = resultado
                    st.session_state["agente_foto"] = ruta
                    st.rerun()
                except Exception as exc:
                    st.error("No fue posible iniciar el agente.")
                    with st.expander("Detalle técnico"):
                        st.code(f"{type(exc).__name__}: {exc}")
        return

    estado = resultado.get("estado") or {}
    _mostrar_estado_etapas(resultado)
    _mostrar_datos_y_resultados(estado)

    if resultado.get("pendiente_aprobacion"):
        _mostrar_aprobacion(resultado)
    else:
        _mostrar_ficha(resultado)

    if st.button("Nueva inspección", key="agente_nueva", type="secondary"):
        st.session_state["agente_resultado"] = None
        st.session_state["agente_foto"] = None
        st.rerun()