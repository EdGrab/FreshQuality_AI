import pandas as pd
import numpy as np

# Fijamos una semilla para que los datos sean siempre los mismos
np.random.seed(42)

# 1. Generamos 300 registros (el documento pide al menos 200)
n_registros = 300

# 2. Creamos las variables simulando condiciones reales de un almacén
temperatura = np.random.uniform(8, 30, n_registros) # Entre 8 y 30 grados
humedad = np.random.uniform(50, 95, n_registros)    # Entre 50% y 95%
dias_almacenamiento = np.random.randint(1, 30, n_registros) # De 1 a 30 días
tipo_empaque = np.random.choice(['Caja', 'Malla', 'Granel'], n_registros)

# 3. Calculamos la "merma" (porcentaje de daño) usando una fórmula lógica
# A mayor temperatura, más días y menor humedad, mayor es la merma.
# Usamos algo de "ruido" aleatorio para que no sea perfecto y parezca real.
merma = (dias_almacenamiento * 1.5) + (temperatura * 0.8) + np.random.normal(0, 3, n_registros)
# Ajustamos para que la merma quede entre 0% y 100%
merma = np.clip(merma, 0, 100) 

# 4. Creamos la tabla (DataFrame) con Pandas
df = pd.DataFrame({
    'temperatura_c': np.round(temperatura, 1),
    'humedad_relativa': np.round(humedad, 1),
    'dias_almacenamiento': dias_almacenamiento,
    'tipo_empaque': tipo_empaque,
    'merma_porcentaje': np.round(merma, 1)
})

# 5. Guardamos el archivo en formato CSV en la carpeta data/tabular
ruta_guardado = '../data/tabular/dataset_mangos.csv'
df.to_csv(ruta_guardado, index=False)

print("¡Dataset creado con éxito!")
print(df.head()) # Muestra los primeros 5 registros en pantalla