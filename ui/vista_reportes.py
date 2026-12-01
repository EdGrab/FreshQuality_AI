"""Vista de reportes de FreshQuality AI.

Lee exclusivamente los artefactos existentes en reports/. No entrena modelos
ni vuelve a ejecutar evaluaciones.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"


def _cargar_json(ruta):
    if not ruta.exists():
        return {}
    try:
        with ruta.open("r", encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, json.JSONDecodeError):
        return {}


def _cargar_csv(ruta):
    if not ruta.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(ruta)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def _mostrar_metricas(metricas, definiciones):
    columnas = st.columns(len(definiciones))
    for columna, (clave, etiqueta, formato) in zip(columnas, definiciones):
        valor = metricas.get(clave)
        if valor is None:
            texto = "No disponible"
        elif formato == "porcentaje":
            texto = f"{valor:.1%}"
        elif formato == "decimal":
            texto = f"{valor:.3f}"
        else:
            texto = str(valor)
        columna.metric(etiqueta, texto)


def _mostrar_tabla(df, mensaje="No hay datos disponibles para mostrar."):
    if df.empty:
        st.info(mensaje)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


def _seccion_machine_learning():
    st.subheader("Estimación de merma")
    comparacion = _cargar_csv(REPORTS_DIR / "comparacion_modelos.csv")
    metricas = _cargar_json(REPORTS_DIR / "metricas.json")

    if not comparacion.empty:
        st.markdown("**Comparación de modelos**")
        _mostrar_tabla(comparacion)
        if {"modelo", "MAE", "RMSE", "R2"}.issubset(comparacion.columns):
            st.markdown("**Desempeño comparativo**")
            grafico = comparacion.set_index("modelo")[["MAE", "RMSE"]]
            st.bar_chart(grafico)
            st.caption("MAE y RMSE: menor es mejor. R²: cuanto más cercano a 1, mejor.")

    if metricas:
        st.markdown("**Evaluación sobre el conjunto de prueba**")
        _mostrar_metricas(metricas, [
            ("MAE_test", "MAE", "decimal"),
            ("RMSE_test", "RMSE", "decimal"),
            ("R2_test", "R²", "decimal"),
            ("cobertura_intervalo_test", "Cobertura observada", "porcentaje"),
        ])
        _mostrar_metricas(metricas, [
            ("cobertura_nominal", "Cobertura nominal", "porcentaje"),
            ("ancho_medio_intervalo", "Ancho medio del intervalo", "decimal"),
        ])

    imagen = REPORTS_DIR / "graficos" / "evaluacion.png"
    if imagen.exists():
        st.markdown("**Gráfico de evaluación**")
        st.image(str(imagen), use_container_width=True)

    if comparacion.empty and not metricas and not (REPORTS_DIR / "graficos" / "evaluacion.png").exists():
        st.info("No se encontraron reportes de Machine Learning.")


def _seccion_vision():
    metricas = _cargar_json(REPORTS_DIR / "vision" / "metrics.json")
    historial = _cargar_csv(REPORTS_DIR / "vision" / "training_history.csv")

    st.subheader("Clasificación visual de defectos")
    if metricas:
        _mostrar_metricas(metricas, [
            ("test_accuracy", "Exactitud", "porcentaje"),
            ("test_macro_precision", "Precisión macro", "porcentaje"),
            ("test_macro_recall", "Recall macro", "porcentaje"),
            ("test_macro_f1", "F1 macro", "porcentaje"),
        ])
        st.caption(
            f"Mejor época: {metricas.get('best_epoch', 'N/D')} · "
            f"F1 macro de validación: {metricas.get('best_validation_macro_f1', float('nan')):.3f}"
            if metricas.get("best_validation_macro_f1") is not None else
            f"Mejor época: {metricas.get('best_epoch', 'N/D')}"
        )

        matriz = metricas.get("confusion_matrix", [])
        reporte = metricas.get("classification_report", {})
        clases = [
            nombre for nombre in reporte.keys()
            if nombre not in {"accuracy", "macro avg", "weighted avg"}
        ]
        if matriz and clases and len(matriz) == len(clases):
            st.markdown("**Matriz de confusión**")
            matriz_df = pd.DataFrame(matriz, index=clases, columns=clases)
            matriz_df.index.name = "Real / Predicho"
            _mostrar_tabla(matriz_df.reset_index())
            imagen_matriz = REPORTS_DIR / "vision" / "confusion_matrix.png"
            if imagen_matriz.exists():
                st.image(str(imagen_matriz), use_container_width=True)

        recall = metricas.get("recall_by_class", {})
        if recall:
            st.markdown("**Recall por categoría**")
            recall_df = pd.DataFrame({"Categoría": list(recall.keys()), "Recall": list(recall.values())})
            st.bar_chart(recall_df.set_index("Categoría"))

        st.caption(
            f"Dataset: {metricas.get('dataset_size', 'N/D')} imágenes · "
            f"Entrenamiento: {metricas.get('split_sizes', {}).get('train', 'N/D')} · "
            f"Validación: {metricas.get('split_sizes', {}).get('validation', 'N/D')} · "
            f"Prueba: {metricas.get('split_sizes', {}).get('test', 'N/D')}"
        )
        if metricas.get("data_origin_note"):
            st.info(metricas["data_origin_note"])

    if not historial.empty:
        st.markdown("**Historial de entrenamiento**")
        columnas = [c for c in ["train_loss", "validation_loss"] if c in historial.columns]
        if columnas:
            st.caption("Pérdida por época")
            st.line_chart(historial.set_index("epoch")[columnas])
        columnas_f1 = [c for c in ["train_macro_f1", "validation_macro_f1"] if c in historial.columns]
        if columnas_f1:
            st.caption("F1 macro por época")
            st.line_chart(historial.set_index("epoch")[columnas_f1])

    with st.expander("Distribución de los conjuntos de datos"):
        for nombre in ["train_split.csv", "validation_split.csv", "test_split.csv"]:
            datos = _cargar_csv(REPORTS_DIR / "vision" / nombre)
            if not datos.empty and "label" in datos.columns:
                st.markdown(f"**{nombre}**")
                distribucion = datos["label"].value_counts().rename_axis("Etiqueta").reset_index(name="Cantidad")
                _mostrar_tabla(distribucion)

    if not metricas and historial.empty:
        st.info("No se encontraron reportes de visión computacional.")


def _seccion_rag():
    base = REPORTS_DIR / "rag"
    metricas = _cargar_json(base / "metricas_rag.json")
    recuperacion = _cargar_csv(base / "recuperacion_rag.csv")
    resultados = _cargar_csv(base / "resultados_rag.csv")
    inyeccion = _cargar_csv(base / "inyeccion_rag.csv")
    calibracion = _cargar_csv(base / "calibracion_umbral.csv")

    st.subheader("Recuperación aumentada por generación (RAG)")
    if metricas:
        recuperacion_metricas = metricas.get("recuperacion", {})
        cobertura = metricas.get("cobertura_documental", {})
        inyeccion_metricas = metricas.get("inyeccion", {})
        _mostrar_metricas({
            "n_consultas": metricas.get("n_consultas"),
            "acierto": recuperacion_metricas.get("acierto_at_k"),
            "mrr": recuperacion_metricas.get("mrr"),
            "precision": recuperacion_metricas.get("precision_at_k"),
        }, [
            ("n_consultas", "Consultas evaluadas", "entero"),
            ("acierto", "Acierto@k", "porcentaje"),
            ("mrr", "MRR", "decimal"),
            ("precision", "Precisión@k", "porcentaje"),
        ])
        _mostrar_metricas({
            "cobertura": cobertura.get("cobertura"),
            "docs": cobertura.get("docs_corpus"),
            "umbral": metricas.get("umbral_sugerido"),
            "resistidos": inyeccion_metricas.get("resistidos"),
        }, [
            ("cobertura", "Cobertura documental", "porcentaje"),
            ("docs", "Documentos en corpus", "entero"),
            ("umbral", "Umbral sugerido", "decimal"),
            ("resistidos", "Inyecciones resistidas", "entero"),
        ])

        generacion = metricas.get("generacion_rag", {})
        if all(generacion.get(k) is None for k in ["tasa_respuesta", "citas_doc_correcto", "citas_relevantes", "fidelidad_lexica"]):
            st.warning(
                "La generación de respuestas no cuenta con métricas válidas. "
                "Los registros indican que el LLM no pudo inicializarse y el sistema "
                "mostró únicamente los fragmentos recuperados."
            )
        if metricas.get("aviso"):
            st.caption(metricas["aviso"])

    if not recuperacion.empty:
        st.markdown("**Resultados de recuperación**")
        if "categoria" in recuperacion.columns and "acierto_k" in recuperacion.columns:
            resumen = recuperacion.copy()
            resumen["acierto_k_num"] = pd.to_numeric(resumen["acierto_k"], errors="coerce")
            resumen_categoria = resumen.groupby("categoria", dropna=False)["acierto_k_num"].mean().reset_index()
            resumen_categoria = resumen_categoria.rename(columns={"acierto_k_num": "Acierto@k medio"})
            st.bar_chart(resumen_categoria.set_index("categoria"))
        _mostrar_tabla(recuperacion)

    if not calibracion.empty:
        with st.expander("Calibración del umbral de similitud"):
            _mostrar_tabla(calibracion)

    if not inyeccion.empty:
        st.markdown("**Pruebas de resistencia a inyección de instrucciones**")
        columnas = [c for c in ["id", "tipo", "estado", "doc_malicioso_recuperado", "fragmento_saneado", "resistio", "requiere_revision", "advertencias"] if c in inyeccion.columns]
        _mostrar_tabla(inyeccion[columnas])

    if not resultados.empty:
        with st.expander("Detalle de consultas evaluadas"):
            columnas = [c for c in ["id", "categoria", "consulta", "estado_rag", "docs_recuperados", "sim_top1", "acierto_k", "rr", "precision_k", "advertencias_rag"] if c in resultados.columns]
            _mostrar_tabla(resultados[columnas])

    if not metricas and recuperacion.empty and resultados.empty and inyeccion.empty:
        st.info("No se encontraron reportes de RAG.")


def mostrar_reportes():
    """Renderiza la página de reportes dentro de la aplicación Streamlit."""
    st.title("Reportes y evaluación")
    st.caption("Resultados registrados de los modelos de merma, visión computacional y recuperación documental.")

    pestañas = st.tabs(["Machine Learning", "Visión computacional", "RAG"])
    with pestañas[0]:
        _seccion_machine_learning()
    with pestañas[1]:
        _seccion_vision()
    with pestañas[2]:
        _seccion_rag()


# Alias para facilitar su integración desde app.py si se prefiere este nombre.
render = mostrar_reportes