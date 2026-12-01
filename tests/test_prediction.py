"""Pruebas del módulo de ML. Ejecutar desde la raíz:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ml.prediction import DatosInvalidos, estimar_merma  # noqa: E402

LOTE = {"temperatura_c": 12.5, "humedad_relativa": 85.0,
        "dias_almacenamiento": 7, "tipo_empaque": "Caja"}


def merma_teorica(t, h, d, e):
    """Misma fórmula que src/generar_datos.py (mantener sincronizadas)."""
    tasa = 0.012 * 2 ** ((t - 10) / 10)
    fh = 1 + 0.012 * (85 - h) if h < 85 else 1 + 0.02 * (h - 85)
    fe = {"Caja": 0.8, "Malla": 1.0, "Granel": 1.3}[e]
    return 100 * (1 - np.exp(-tasa * fh * fe * d))


def test_contrato_de_salida():
    r = estimar_merma(LOTE)
    assert set(r) == {"merma_estimada", "incertidumbre", "intervalo", "nivel_riesgo", "advertencias"}
    assert 0 <= r["intervalo"][0] <= r["merma_estimada"] <= r["intervalo"][1] <= 100
    assert r["nivel_riesgo"] in {"bajo", "medio", "alto"}


@pytest.mark.parametrize("t,h,d,e", [(12.5, 85, 7, "Caja"), (25, 70, 20, "Granel"),
                                     (15, 90, 10, "Malla"), (28, 60, 5, "Caja")])
def test_modelo_coincide_con_la_formula(t, h, d, e):
    """Detecta un model.pkl viejo o sin reentrenar (error enorme frente a la teoría)."""
    r = estimar_merma({"temperatura_c": t, "humedad_relativa": h,
                       "dias_almacenamiento": d, "tipo_empaque": e})
    assert abs(r["merma_estimada"] - merma_teorica(t, h, d, e)) < 8


def test_mas_dias_mas_merma():
    a = estimar_merma({**LOTE, "dias_almacenamiento": 3})["merma_estimada"]
    b = estimar_merma({**LOTE, "dias_almacenamiento": 25})["merma_estimada"]
    assert b > a


def test_mas_calor_mas_merma():
    a = estimar_merma({**LOTE, "temperatura_c": 9})["merma_estimada"]
    b = estimar_merma({**LOTE, "temperatura_c": 29})["merma_estimada"]
    assert b > a


def test_fuera_de_rango_advierte():
    assert estimar_merma({**LOTE, "temperatura_c": 45})["advertencias"]


@pytest.mark.parametrize("malo", [{"temperatura_c": "caliente"}, {"tipo_empaque": "Bolsa"},
                                  {"dias_almacenamiento": float("nan")}])
def test_entradas_invalidas(malo):
    with pytest.raises(DatosInvalidos):
        estimar_merma({**LOTE, **malo})


def test_faltan_campos():
    with pytest.raises(DatosInvalidos):
        estimar_merma({"temperatura_c": 10})