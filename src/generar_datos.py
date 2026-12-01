from pathlib import Path
import numpy as np
import pandas as pd

# Semilla para reproducibilidad
rng = np.random.default_rng(42)
N = 500 # Aumentamos a 500 registros para mejor entrenamiento

temperatura = rng.uniform(8, 30, N)
humedad = rng.uniform(50, 95, N)
dias = rng.integers(1, 30, N)
empaque = rng.choice(["Caja", "Malla", "Granel"], N)

# Tasa diaria de deterioro: se duplica cada 10 °C (tipo Q10)
Q10, T_REF, TASA_BASE = 2.0, 10.0, 0.012
tasa = TASA_BASE * Q10 ** ((temperatura - T_REF) / 10)

# Humedad: óptimo cerca de 85 %; muy baja deshidrata, muy alta favorece hongos
f_hum = np.where(humedad < 85, 1 + 0.012 * (85 - humedad), 1 + 0.02 * (humedad - 85))

# Empaque: protege más o menos
f_emp = pd.Series(empaque).map({"Caja": 0.8, "Malla": 1.0, "Granel": 1.3}).to_numpy()

# Merma saturante (0-100 %) y ruido que crece con la merma
merma = 100 * (1 - np.exp(-tasa * f_hum * f_emp * dias))
merma = merma + rng.normal(0, 1 + 0.06 * merma)
merma = np.clip(merma, 0, 100)

df = pd.DataFrame({
    "temperatura_c": temperatura.round(1),
    "humedad_relativa": humedad.round(1),
    "dias_almacenamiento": dias,
    "tipo_empaque": empaque,
    "merma_porcentaje": merma.round(1),
})

# Ruta relativa al archivo: funciona desde cualquier carpeta
ruta = Path(__file__).resolve().parents[1] / "data" / "tabular" / "dataset_mangos.csv"
ruta.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(ruta, index=False)
print(f"Dataset creado: {ruta}")
print(df.describe())