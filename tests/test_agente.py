import pytest

from src.agente import herramientas as h
from src.agente.grafo import construir_grafo, procesar_lote, resolver_aprobacion

LOTE = {"temperatura_c": 20, "humedad_relativa": 80, "dias_almacenamiento": 5, "tipo_empaque": "Caja"}
ORDEN_COMPLETO = [
    "recibir_lote", "evaluar_foto", "estimar_merma", "recuperar_protocolo",
    "proponer_inspeccion", "aprobar_por_calidad", "generar_ficha_calidad",
]


class DatosInvalidos(ValueError):
    pass


@pytest.fixture
def entorno(monkeypatch, tmp_path):
    llamadas = []

    def vision(ruta_imagen):
        llamadas.append("clasificar_defecto_mango")
        return {"clase": "Magulladura", "confianza": 0.9}

    def merma(datos_lote):
        llamadas.append("estimar_merma")
        return {"merma_estimada": 12.0, "incertidumbre": 3.0, "intervalo": [9.0, 15.0],
                "nivel_riesgo": "medio", "advertencias": []}

    def rag(consulta):
        llamadas.append("buscar_manual_poscosecha")
        return {"respuesta": "Inspeccionar los frutos afectados [1].", "citas": ["manual, p. 3"],
                "hay_evidencia": True}

    monkeypatch.setitem(h.HERRAMIENTAS, "clasificar_defecto_mango", vision)
    monkeypatch.setitem(h.HERRAMIENTAS, "estimar_merma", merma)
    monkeypatch.setitem(h.HERRAMIENTAS, "buscar_manual_poscosecha", rag)
    monkeypatch.setattr(h, "DIR_FICHAS", tmp_path / "fichas")
    foto = tmp_path / "foto.jpg"
    foto.write_bytes(b"x")
    return {"llamadas": llamadas, "foto": str(foto), "grafo": construir_grafo()}


def nodos(res):
    return [t["nodo"] for t in res["estado"]["trazas"]]


def test_flujo_completo_con_aprobacion(entorno):
    g = entorno["grafo"]
    res = procesar_lote(g, "L-001", LOTE, entorno["foto"])
    assert res["pendiente_aprobacion"] and res["estado_final"] == "pendiente_aprobacion"
    assert res["propuesta"]["id_lote"] == "L-001"

    fin = resolver_aprobacion(g, res["thread_id"], True, "calidad1", "ok")
    assert fin["estado_final"] == "completado"
    assert nodos(fin) == ORDEN_COMPLETO
    assert [x["herramienta"] for x in fin["estado"]["herramientas_invocadas"]] == [
        "clasificar_defecto_mango", "estimar_merma", "buscar_manual_poscosecha", "generar_ficha_calidad"]
    assert "Magulladura" in fin["estado"]["ficha"]["contenido"]


def test_rechazo_de_calidad_no_genera_ficha(entorno):
    g = entorno["grafo"]
    res = procesar_lote(g, "L-002", LOTE, entorno["foto"])
    fin = resolver_aprobacion(g, res["thread_id"], False, "calidad1")
    assert fin["estado_final"] == "rechazado_por_calidad"
    assert fin["estado"].get("ficha") is None


def test_sin_foto_continua(entorno):
    res = procesar_lote(entorno["grafo"], "L-003", LOTE)
    assert res["pendiente_aprobacion"]
    assert "clasificar_defecto_mango" not in entorno["llamadas"]


def test_foto_con_baja_confianza_deriva(entorno, monkeypatch):
    monkeypatch.setitem(h.HERRAMIENTAS, "clasificar_defecto_mango",
                        lambda ruta_imagen: {"clase": "Mancha superficial", "confianza": 0.3})
    res = procesar_lote(entorno["grafo"], "L-004", LOTE, entorno["foto"])
    assert res["estado_final"] == "derivado_a_revision_humana"
    assert not res["pendiente_aprobacion"]
    assert "estimar_merma" not in entorno["llamadas"]


def test_datos_invalidos_detiene(entorno, monkeypatch):
    def falla(datos_lote):
        raise DatosInvalidos("falta humedad_relativa")

    monkeypatch.setitem(h.HERRAMIENTAS, "estimar_merma", falla)
    res = procesar_lote(entorno["grafo"], "L-005", LOTE)
    assert res["estado_final"] == "detenido_por_error"
    assert "DatosInvalidos" in res["estado"]["errores"][0]


def test_advertencias_de_rango_derivan(entorno, monkeypatch):
    monkeypatch.setitem(h.HERRAMIENTAS, "estimar_merma", lambda datos_lote: {
        "merma_estimada": 30.0, "nivel_riesgo": "alto", "advertencias": ["temperatura fuera de rango"]})
    res = procesar_lote(entorno["grafo"], "L-006", LOTE)
    assert res["estado_final"] == "derivado_a_revision_humana"
    assert "buscar_manual_poscosecha" not in entorno["llamadas"]


def test_sin_evidencia_documental_deriva(entorno, monkeypatch):
    monkeypatch.setitem(h.HERRAMIENTAS, "buscar_manual_poscosecha",
                        lambda consulta: {"respuesta": "Sin evidencia.", "citas": [], "hay_evidencia": False})
    res = procesar_lote(entorno["grafo"], "L-007", LOTE)
    assert res["estado_final"] == "derivado_a_revision_humana"
    assert not res["pendiente_aprobacion"]


def test_entrada_invalida_detiene(entorno):
    res = procesar_lote(entorno["grafo"], "L-008", {})
    assert res["estado_final"] == "detenido_por_error"
