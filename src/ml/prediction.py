import joblib
import pandas as pd
import numpy as np
import os

# Obtener la ruta absoluta de donde está este archivo
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(BASE_DIR, 'model.pkl')

# Cargar el modelo al iniciar
try:
    modelo = joblib.load(RUTA_MODELO)
except Exception as e:
    print(f"Error cargando el modelo: {e}")

def estimar_merma(datos_lote: dict) -> dict:
    """
    Recibe un diccionario con los datos del lote y devuelve la estimación.
    Ejemplo de entrada:
    {"temperatura_c": 15.0, "humedad_relativa": 80.0, "dias_almacenamiento": 5, "tipo_empaque": "Caja"}
    """
    # 1. Convertir el diccionario a un DataFrame (el formato que espera el modelo)
    df_entrada = pd.DataFrame([datos_lote])
    
    # 2. Predecir
    prediccion = modelo.predict(df_entrada)[0]
    
    # 3. Calcular la incertidumbre (usando la desviación de los árboles del modelo)
    # Como usamos un Pipeline, accedemos al paso 'model' y sacamos la predicción de cada árbol
    if hasattr(modelo.named_steps['model'], 'estimators_'):
        # Gradient Boosting o Random Forest
        preds_arboles = [tree.predict(modelo.named_steps['preprocessor'].transform(df_entrada))[0] 
                         for tree in modelo.named_steps['model'].estimators_.ravel()]
        incertidumbre = float(np.std(preds_arboles))
    else:
        incertidumbre = 2.0 # Valor por defecto si no se puede calcular
        
    # 4. Determinar nivel de riesgo
    if prediccion < 20:
        nivel = "bajo"
    elif prediccion < 45:
        nivel = "medio"
    else:
        nivel = "alto"
        
    # 5. Retornar el resultado estructurado (tal como lo acordamos)
    return {
        "merma_estimada": round(float(prediccion), 2),
        "incertidumbre": round(incertidumbre, 2),
        "nivel_riesgo": nivel
    }

# --- ZONA DE PRUEBAS ---
if __name__ == "__main__":
    # Prueba de funcionamiento
    lote_prueba = {
        "temperatura_c": 12.5,
        "humedad_relativa": 85.0,
        "dias_almacenamiento": 7,
        "tipo_empaque": "Caja"
    }
    print("Probando con el lote:", lote_prueba)
    resultado = estimar_merma(lote_prueba)
    print("Resultado:", resultado)