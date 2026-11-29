import json
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
modelo = joblib.load(os.path.join(BASE_DIR, "model.pkl")) 

with open(os.path.join(BASE_DIR, "model_meta.json"), encoding="utf-8") as f:
    META = json.load(f)

CAMPOS = ["temperatura_c", "humedad_relativa", "dias_almacenamiento", "tipo_empaque"]

def estimar_merma(datos_lote: dict) -> dict:
    # 1. Validar campos faltantes
    faltan = [c for c in CAMPOS if c not in datos_lote]
    if faltan:
        raise ValueError(f"Faltan campos en los datos: {faltan}")
        
    # 2. Validar opciones de empaque
    if datos_lote["tipo_empaque"] not in META["empaques"]:
        raise ValueError(f"tipo_empaque debe ser uno de {META['empaques']}")

    # 3. Validar rangos (y generar advertencias)
    advertencias = []
    for campo, (lo, hi) in META["rangos"].items():
        if not lo <= datos_lote[campo] <= hi:
            advertencias.append(f"{campo}={datos_lote[campo]} fuera del rango de entrenamiento [{lo}, {hi}]")

    # 4. Predecir
    X = pd.DataFrame([{c: datos_lote[c] for c in CAMPOS}])
    pred = min(max(float(modelo.predict(X)[0]), 0.0), 100.0)
    margen = META["margen_error_p90"]

    # 5. Definir nivel de riesgo
    nivel = "bajo" if pred < 20 else "medio" if pred < 45 else "alto"
    
    return {
        "merma_estimada": round(pred, 2),
        "incertidumbre": margen,   # ± puntos porcentuales
        "intervalo": [round(max(pred - margen, 0), 2), round(min(pred + margen, 100), 2)],
        "nivel_riesgo": nivel,
        "advertencias": advertencias,
    }

if __name__ == "__main__":
    lote_prueba = {
        "temperatura_c": 12.5,
        "humedad_relativa": 85.0,
        "dias_almacenamiento": 7,
        "tipo_empaque": "Caja"
    }
    print("Probando con el lote:", lote_prueba)
    resultado = estimar_merma(lote_prueba)
    print("Resultado:", resultado)