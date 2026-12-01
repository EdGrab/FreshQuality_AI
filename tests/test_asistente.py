"""Pruebas del asistente con LLM y modelos simulados. Ejecutar desde la raiz:  pytest -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm.asistente import Asistente  # noqa: E402
from src.llm.schemas import ConsultaExtraida, TextoRespuesta  # noqa: E402

LOTE = {"temperatura_c": 12.5, "humedad_relativa": 85.0, "dias_almacenamiento": 7, "tipo_empaque": "Caja"}
CONSULTA = "Lote en Caja a 12.5 C, humedad 85 %, 7 dias de almacenamiento. Cual es la merma?"


def merma_ok(lote):
    return {"merma_estimada": 9.72, "incertidumbre": 4.1, "intervalo": [5.6, 13.8],
            "nivel_riesgo": "bajo", "advertencias": []}


def merma_fuera_de_rango(lote):
    r = merma_ok(lote)
    r["advertencias"] = ["temperatura_c=45 fuera del rango de entrenamiento [8.1, 30.0]"]
    return r


def vision_ok(ruta):
    return {"defecto": "Magulladura", "confianza": 0.9123, "estado": "evaluable", "advertencias": []}


def vision_no_evaluable(ruta):
    return {"defecto": None, "confianza": None, "estado": "no_evaluable",
            "advertencias": ["La imagen esta demasiado oscura."]}


def extraer_completo(consulta):
    return ConsultaExtraida(pide_estimacion=True, temperatura_c=12.5, humedad_relativa=85,
                            dias_almacenamiento=7, tipo_empaque="Caja")


def redactar_ok(consulta, resultados):
    return TextoRespuesta(resumen="El modelo estima una merma de 9.72 % con riesgo bajo.",
                          interpretacion="Es una estimacion del modelo.")


def construir(**kw):
    base = dict(extraer=extraer_completo, redactar=redactar_ok, estimar=merma_ok, clasificar=vision_ok)
    base.update(kw)
    return Asistente(**base)


def test_respuesta_completa_copia_resultados_y_marca_ausencia_documental():
    r = construir().responder(CONSULTA)
    assert r.tipo == "respuesta"
    assert r.resultados_calculados.merma.merma_estimada == 9.72
    assert "No se recuperaron citas documentales." in r.evidencia_documental
    assert any("sinteticos" in x for x in r.limitaciones)
    assert not r.requiere_revision_humana


def test_faltan_datos_pide_aclaracion_y_no_calcula():
    def extraer(c):
        return ConsultaExtraida(pide_estimacion=True, temperatura_c=12.5)

    def no_debe_llamarse(lote):
        raise AssertionError("no se debe estimar con datos incompletos")

    r = construir(extraer=extraer, estimar=no_debe_llamarse).responder("Tengo mangos a 12.5 C, cual es la merma?")
    assert r.tipo == "aclaracion"
    assert len(r.preguntas_aclaracion) == 3
    assert r.resultados_calculados.merma is None


def test_valor_inventado_por_el_llm_se_descarta():
    def extraer(c):  # humedad 85 no aparece en el texto
        return ConsultaExtraida(pide_estimacion=True, temperatura_c=12.5, humedad_relativa=85,
                                dias_almacenamiento=7, tipo_empaque="Caja")

    r = construir(extraer=extraer).responder("Lote en Caja a 12.5 C por 7 dias, cual es la merma?")
    assert r.tipo == "aclaracion"
    assert any("humedad" in p for p in r.preguntas_aclaracion)


def test_cifra_inventada_en_la_redaccion_usa_texto_determinista():
    def redactar(c, r):
        return TextoRespuesta(resumen="La merma sera de 37.5 %.", interpretacion="Seguro.")

    r = construir(redactar=redactar).responder(CONSULTA)
    assert "37.5" not in r.resumen
    assert "9.72" in r.resumen


def test_fallo_del_llm_de_redaccion_usa_texto_determinista():
    def redactar(c, r):
        raise RuntimeError("ollama no responde")

    r = construir(redactar=redactar).responder(CONSULTA)
    assert r.tipo == "respuesta"
    assert "9.72" in r.resumen


def test_fallo_del_llm_de_extraccion_sin_datos_es_sin_evidencia():
    def extraer(c):
        raise RuntimeError("ollama no responde")

    r = construir(extraer=extraer).responder("Cual es la merma?")
    assert r.tipo == "sin_evidencia"
    assert r.advertencias


def test_fuera_de_rango_requiere_revision_humana():
    r = construir(estimar=merma_fuera_de_rango).responder(CONSULTA)
    assert r.requiere_revision_humana
    assert r.advertencias


def test_empaque_no_reconocido_pide_aclaracion():
    def extraer(c):
        return ConsultaExtraida(pide_estimacion=True, temperatura_c=12.5, humedad_relativa=85,
                                dias_almacenamiento=7, tipo_empaque="bolsa")

    r = construir(extraer=extraer).responder("Bolsa a 12.5 C, humedad 85, 7 dias: merma?")
    assert r.tipo == "aclaracion"
    assert any("empaque" in p for p in r.preguntas_aclaracion)
    assert any("bolsa" in a for a in r.advertencias)


def test_dato_invalido_del_predictor_pide_aclaracion():
    def estimar(lote):
        raise ValueError("tipo_empaque debe ser uno de ['Caja', 'Granel', 'Malla']")

    r = construir(estimar=estimar).responder(lote=LOTE)
    assert r.tipo == "aclaracion"


def test_consulta_general_sin_datos_consulta_rag_y_no_usa_modelos():
    llamadas = []

    def extraer(c):
        return ConsultaExtraida(pide_estimacion=False)

    def buscar(c):
        llamadas.append(c)
        return {
            "estado": "sin_evidencia",
            "respuesta": "",
            "citas": [],
            "fragmentos": [],
            "advertencias": [],
            "requiere_revision_humana": False,
        }

    def prohibido(x):
        raise AssertionError("no debe usarse")

    r = construir(
        extraer=extraer,
        estimar=prohibido,
        clasificar=prohibido,
        buscar=buscar,
    ).responder("A que temperatura debo guardar los mangos?")

    assert r.tipo == "sin_evidencia"
    assert "No se encontro evidencia suficiente" in r.resumen
    assert len(llamadas) == 1


def test_imagen_no_evaluable_no_inventa_categoria_y_pide_revision():
    r = construir(clasificar=vision_no_evaluable).responder(ruta_imagen="x.jpg")
    assert r.resultados_calculados.vision.defecto is None
    assert r.requiere_revision_humana
    assert "no pudo evaluarse" in r.resumen


def test_imagen_y_lote_juntos():
    def redactar(c, r):
        return TextoRespuesta(resumen="Merma estimada de 9.72 % y categoria Magulladura.",
                              interpretacion="Resultados del modelo.")

    r = construir(redactar=redactar).responder(lote=LOTE, ruta_imagen="x.jpg")
    assert r.resultados_calculados.merma is not None
    assert r.resultados_calculados.vision.defecto == "Magulladura"


def test_lote_explicito_no_llama_al_extractor():
    def extraer(c):
        raise AssertionError("no debe llamarse con el lote completo")

    r = construir(extraer=extraer).responder("Estima la merma", lote=LOTE)
    assert r.tipo == "respuesta"


def test_empaque_se_detecta_en_el_texto_aunque_el_llm_lo_devuelva_mal():
    def extraer(c):
        return ConsultaExtraida(pide_estimacion=False, temperatura_c=12.5, humedad_relativa=85,
                                dias_almacenamiento=7,
                                tipo_empaque="a 12.5 C, humedad 85 %, a caja, 7 dias, pide estimacion")

    r = construir(extraer=extraer).responder(CONSULTA)
    assert r.tipo == "respuesta"
    assert r.resultados_calculados.merma is not None