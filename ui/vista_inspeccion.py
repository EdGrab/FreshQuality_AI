"""Interfaz Streamlit para registrar e inspeccionar lotes de mango."""

import hashlib
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.ml.prediction import DatosInvalidos, META, estimar_merma
from src.vision.prediction import clasificar_defecto_mango
from src.inspeccion.almacen import guardar_inspeccion


EMPAQUES = ["Caja", "Malla", "Granel"]


def _iniciar_estado():
    st.session_state.setdefault("insp", None)
    st.session_state.setdefault("insp_ultima_huella", None)


def _huella(datos, foto_bytes):
    contenido = json.dumps(datos, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(contenido + foto_bytes).hexdigest()


def _rangos():
    return META["rangos"]


def _texto_rango(campo, unidad):
    minimo, maximo = _rangos()[campo]
    return f"Rango de entrenamiento: {minimo:g}–{maximo:g} {unidad}."


def _ejecutar(datos, foto_bytes, nombre_foto, huella):
    estado = {
        "datos": datos,
        "nombre_foto": nombre_foto,
        "foto_bytes": foto_bytes,
        "huella": huella,
        "ml_estado": "pendiente",
        "vision_estado": "pendiente",
        "ml": None,
        "vision": None,
        "error_formulario": None,
        "ruta": None,
    }
    # Se conserva la extensión real para que la foto almacenada sea legible.
    carpeta = guardar_inspeccion(
        datos["codigo_lote"], datos, foto_bytes,
        resultado={"ml": {"estado": "pendiente"}, "vision": {"estado": "pendiente"}},
        nombre_foto=nombre_foto,
    )
    extension = Path(nombre_foto).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png"}:
        extension = ".jpg"
    ruta_foto = carpeta / f"fotografia_original{extension}"
    estado["ruta"] = str(carpeta)
    estado["ruta_foto"] = str(ruta_foto)

    with st.status("Ejecutando análisis del lote…", expanded=True) as status:
        st.write("**1 / 2 · Estimación de merma**")
        estado["ml_estado"] = "ejecutando"
        try:
            entrada_ml = {k: datos[k] for k in (
                "temperatura_c", "humedad_relativa", "dias_almacenamiento", "tipo_empaque"
            )}
            estado["ml"] = estimar_merma(entrada_ml)
            estado["ml_estado"] = "ok"
            st.write("Estimación de merma completada.")
        except DatosInvalidos as exc:
            estado["ml_estado"] = "error"
            estado["error_formulario"] = str(exc)
            st.error(f"Datos del formulario: {exc}")
        except Exception as exc:
            estado["ml_estado"] = "error"
            estado["ml_error"] = f"{type(exc).__name__}: {exc}"
            st.error("No fue posible ejecutar la estimación de merma.")

        st.write("**2 / 2 · Clasificación visual**")
        estado["vision_estado"] = "ejecutando"
        try:
            estado["vision"] = clasificar_defecto_mango(estado["ruta_foto"])
            estado["vision_estado"] = "ok"
            st.write("Análisis de fotografía completado.")
        except Exception as exc:
            estado["vision_estado"] = "error"
            estado["vision_error"] = f"{type(exc).__name__}: {exc}"
            st.error("No fue posible ejecutar la clasificación visual.")

        estado_json = {
            "ml": {"estado": estado["ml_estado"], "resultado": estado["ml"],
                   "error": estado.get("ml_error") or estado.get("error_formulario")},
            "vision": {"estado": estado["vision_estado"], "resultado": estado["vision"],
                       "error": estado.get("vision_error")},
            "huella": huella,
        }
        guardar_inspeccion(datos["codigo_lote"], datos, resultado=estado_json, carpeta=carpeta,
                           nombre_foto=nombre_foto)
        status.update(label="Análisis finalizado", state="complete", expanded=False)
    return estado


def _porcentaje(valor):
    return f"{float(valor):.1f} %".replace(".", ",")


def _numero(valor):
    return f"{float(valor):.1f}".replace(".", ",")


def _requiere_revision(insp):
    vision = insp.get("vision") or {}
    ml = insp.get("ml") or {}
    advertencias_ml = ml.get("advertencias", [])
    advertencias_vision = vision.get("advertencias", [])
    fuera_rango = any("fuera del rango" in str(x).lower() for x in advertencias_ml)
    return (
        insp.get("ml_estado") != "ok"
        or insp.get("vision_estado") != "ok"
        or vision.get("estado") == "no_evaluable"
        or fuera_rango
    )


def _resultado_general(insp):
    datos = insp["datos"]
    ml = insp.get("ml")
    vision = insp.get("vision")
    with st.container(border=True):
        st.caption("RESULTADO GENERAL")
        partes = [f"Lote **{datos['codigo_lote']}**"]
        if ml:
            intervalo = ml.get("intervalo") or []
            if len(intervalo) == 2:
                partes.append(
                    f"merma estimada **{_porcentaje(ml['merma_estimada'])}** "
                    f"(intervalo {_numero(intervalo[0])}–{_numero(intervalo[1])} %)"
                )
            else:
                partes.append(f"merma estimada **{_porcentaje(ml['merma_estimada'])}**")
            partes.append(f"riesgo **{str(ml.get('nivel_riesgo', 'no disponible')).lower()}**")
        else:
            partes.append("predicción de merma no disponible")
        st.markdown(" · ".join(partes))

        if vision and vision.get("estado") == "evaluable" and vision.get("defecto"):
            st.markdown(
                f"Fotografía: **posible {vision['defecto']}** · "
                f"confianza del clasificador **{_numero(vision.get('confianza', 0) * 100)} %**"
            )
        elif vision and vision.get("estado") == "no_evaluable":
            st.markdown("Fotografía no evaluable: se requiere una nueva fotografía o revisión humana")
        else:
            st.markdown("Clasificación visual no disponible")

        if _requiere_revision(insp):
            st.warning("Revisión humana requerida")


def _grafico_intervalo(ml):
    intervalo = ml.get("intervalo") or [0, 100]
    estimacion = float(ml.get("merma_estimada", 0))
    riesgo = str(ml.get("nivel_riesgo", "bajo")).lower()
    # Los umbrales proceden de los metadatos del modelo, no de reglas nuevas.
    umbrales = META["umbrales_riesgo"]
    maximo = max(100.0, float(intervalo[1]) * 1.1)
    zonas = pd.DataFrame([
        {"inicio": 0, "fin": umbrales["bajo_hasta"], "zona": "Bajo"},
        {"inicio": umbrales["bajo_hasta"], "fin": umbrales["medio_hasta"], "zona": "Medio"},
        {"inicio": umbrales["medio_hasta"], "fin": maximo, "zona": "Alto"},
    ])
    fondo = alt.Chart(zonas).mark_rect(opacity=0.17).encode(
        x=alt.X("inicio:Q", title="Merma (%)", scale=alt.Scale(domain=[0, maximo])),
        x2="fin:Q", color=alt.Color("zona:N", scale=alt.Scale(
            domain=["Bajo", "Medio", "Alto"], range=["#8db9a4", "#fbad63", "#fb6c3a"]
        ), legend=alt.Legend(title="Zonas de riesgo")),
    )
    franja = alt.Chart(pd.DataFrame([{"inicio": intervalo[0], "fin": intervalo[1], "y": "Estimación"}])).mark_bar(
        size=18, color="#8bc7dc", opacity=0.9
    ).encode(x="inicio:Q", x2="fin:Q", y=alt.Y("y:N", title=None, axis=None))
    punto = alt.Chart(pd.DataFrame([{"estimacion": estimacion, "y": "Estimación"}])).mark_tick(
        color="#fefffe", thickness=3, size=30
    ).encode(x="estimacion:Q", y=alt.Y("y:N", axis=None))
    return (fondo + franja + punto).properties(height=105).configure(
        background="#141514", font="Roboto", padding=8
    ).configure_axis(labelColor="#d6d6d1", titleColor="#d6d6d1", gridColor="#343734").configure_legend(
        labelColor="#d6d6d1", titleColor="#fefffe"
    )


def _bloque_merma(insp):
    st.subheader("A. Predicción de merma")
    ml = insp.get("ml")
    if not ml:
        st.error("La predicción de merma no está disponible.")
        if insp.get("ml_error"):
            st.caption(insp["ml_error"])
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Merma estimada", _porcentaje(ml["merma_estimada"]))
    c2.metric("Incertidumbre ±", _porcentaje(ml["incertidumbre"]))
    c3.metric("Riesgo", str(ml["nivel_riesgo"]).capitalize())
    st.caption("Intervalo predictivo y zonas de riesgo")
    st.altair_chart(_grafico_intervalo(ml), use_container_width=True)
    if ml.get("advertencias"):
        st.warning("Advertencias\n\n" + "\n".join(f"- {x}" for x in ml["advertencias"]))


def _bloque_vision(insp):
    st.subheader("B. Visión computacional")
    st.image(insp["ruta_foto"], use_container_width=True)
    vision = insp.get("vision")
    if not vision:
        st.error("La clasificación visual no está disponible.")
        if insp.get("vision_error"):
            st.caption(insp["vision_error"])
        return
    if vision.get("estado") == "evaluable" and vision.get("defecto"):
        st.markdown(f"**Defecto:** {vision['defecto']}")
    else:
        st.markdown("**Defecto:** No determinado")
    confianza = vision.get("confianza")
    st.metric("Confianza", _porcentaje(confianza * 100) if confianza is not None else "No disponible")
    st.caption("Confianza del modelo en la clase asignada. No indica si el mango es apto para consumo.")
    st.markdown(f"**Estado:** `{vision.get('estado', 'no disponible')}`")
    if vision.get("advertencias"):
        st.warning("Advertencias\n\n" + "\n".join(f"- {x}" for x in vision["advertencias"]))


def pantalla_inspeccion():
    _iniciar_estado()
    with st.container(key="cabecera_inspeccion"):
        st.title("INSPECCIÓN DE LOTES")
        st.caption("Registro de condiciones, análisis predictivo y evaluación visual")
    st.divider()

    with st.container(border=True):
        st.caption("01 / REGISTRO Y FOTOGRAFÍA")
        with st.form("form_inspeccion", clear_on_submit=False):
            izquierda, derecha = st.columns([3, 2], gap="large")
            with izquierda:
                codigo = st.text_input("Código del lote", placeholder="Ej. L-0231")
                c_temp, c_hum = st.columns(2)
                temperatura = c_temp.number_input(
                    "Temperatura (°C)", min_value=-50.0, max_value=80.0, value=12.0, step=0.5,
                    help=_texto_rango("temperatura_c", "°C"),
                )
                humedad = c_hum.number_input(
                    "Humedad relativa (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0,
                    help=_texto_rango("humedad_relativa", "%"),
                )
                dias = st.number_input(
                    "Días de almacenamiento", min_value=0.0, max_value=3650.0, value=7.0, step=1.0,
                    help=_texto_rango("dias_almacenamiento", "días"),
                )
                empaque = st.segmented_control("Tipo de empaque", options=EMPAQUES, default="Caja")
            with derecha:
                archivo = st.file_uploader("Fotografía del mango", type=["jpg", "jpeg", "png"])
                if archivo is not None:
                    st.image(archivo, caption=archivo.name, use_container_width=True)
                else:
                    st.caption("Formatos admitidos: JPG y PNG")
            enviar = st.form_submit_button("Ejecutar análisis")

    if enviar:
        if not codigo.strip():
            st.error("Ingrese el código del lote.")
        elif archivo is None:
            st.error("Debe cargar una fotografía JPG, JPEG o PNG.")
        elif empaque is None:
            st.error("Seleccione el tipo de empaque.")
        else:
            datos = {
                "codigo_lote": codigo.strip(),
                "temperatura_c": float(temperatura),
                "humedad_relativa": float(humedad),
                "dias_almacenamiento": float(dias),
                "tipo_empaque": empaque,
            }
            foto_bytes = archivo.getvalue()
            huella = _huella(datos, foto_bytes)
            if huella == st.session_state["insp_ultima_huella"] and st.session_state["insp"]:
                st.session_state["insp"] = dict(st.session_state["insp"])
                st.info("Los datos y la fotografía coinciden con la última inspección. Se reutilizan sus resultados.")
            else:
                st.session_state["insp"] = _ejecutar(datos, foto_bytes, archivo.name, huella)
                st.session_state["insp_ultima_huella"] = huella

    insp = st.session_state.get("insp")
    if not insp:
        return

    st.divider()
    _resultado_general(insp)
    st.write("")
    ancho, angosto = st.columns([3, 2], gap="large")
    with ancho:
        with st.container(border=True):
            _bloque_merma(insp)
    with angosto:
        with st.container(border=True):
            _bloque_vision(insp)

    st.caption(f"Inspección guardada en: `{insp.get('ruta', 'ruta no disponible')}`")
    if st.button("Nueva inspección", type="secondary"):
        st.session_state["insp"] = None
        st.session_state["insp_ultima_huella"] = None
        st.rerun()
