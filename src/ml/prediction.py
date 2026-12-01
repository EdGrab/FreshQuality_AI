"""Función pública del módulo de ML: estimar_merma(datos_lote)."""
import json
import math
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

BASE = Path(__file__).resolve().parent
_MODELOS = joblib.load(BASE / "model.pkl")          # si falla, que falle ya y con claridad
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))

if META["sklearn_version"] != sklearn.__version__:
    warnings.warn(
        f"model.pkl se entrenó con scikit-learn {META['sklearn_version']} "
        f"y tienes {sklearn.__version__}; reentrena con training.py si hay errores."
    )

NUM = ["temperatura_c", "humedad_relativa", "dias_almacenamiento"]
CAMPOS = NUM + ["tipo_empaque"]


class DatosInvalidos(ValueError):
    """Los datos del lote no cumplen el contrato."""


def _validar(d: dict) -> list:
    """Lanza DatosInvalidos si el dato es inválido; devuelve advertencias si está fuera de rango."""
    if not isinstance(d, dict):
        raise DatosInvalidos("datos_lote debe ser un diccionario")
    faltan = [c for c in CAMPOS if c not in d]
    if faltan:
        raise DatosInvalidos(f"Faltan campos: {faltan}")
    for c in NUM:
        v = d[c]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise DatosInvalidos(f"{c} debe ser un número finito, recibido: {v!r}")
    if d["tipo_empaque"] not in META["empaques"]:
        raise DatosInvalidos(f"tipo_empaque debe ser uno de {META['empaques']}")
    avisos = []
    for c in NUM:
        lo, hi = META["rangos"][c]
        if not lo <= d[c] <= hi:
            avisos.append(f"{c}={d[c]} fuera del rango de entrenamiento [{lo}, {hi}]: "
                          "la estimación no es confiable")
    return avisos


def estimar_merma(datos_lote: dict) -> dict:
    """Entrada: temperatura_c, humedad_relativa, dias_almacenamiento, tipo_empaque.
    Salida: merma_estimada (%), incertidumbre (± %), intervalo [min, max],
            nivel_riesgo ('bajo'|'medio'|'alto') y advertencias (lista de textos)."""
    advertencias = _validar(datos_lote)
    X = pd.DataFrame([{c: datos_lote[c] for c in CAMPOS}])
    pred = min(max(float(_MODELOS["central"].predict(X)[0]), 0.0), 100.0)
    lo = min(max(float(_MODELOS["bajo"].predict(X)[0]), 0.0), pred)
    hi = max(min(float(_MODELOS["alto"].predict(X)[0]), 100.0), pred)
    u = META["umbrales_riesgo"]
    nivel = "bajo" if pred < u["bajo_hasta"] else "medio" if pred < u["medio_hasta"] else "alto"
    return {
        "merma_estimada": round(pred, 2),
        "incertidumbre": round((hi - lo) / 2, 2),
        "intervalo": [round(lo, 2), round(hi, 2)],
        "nivel_riesgo": nivel,
        "advertencias": advertencias,
    }


if __name__ == "__main__":
    print(estimar_merma({"temperatura_c": 12.5, "humedad_relativa": 85.0,
                         "dias_almacenamiento": 7, "tipo_empaque": "Caja"}))