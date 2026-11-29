# FreshQuality AI
Sistema inteligente para inspección visual de mangos y estimación de riesgo de merma.

Este proyecto integra módulos de Machine Learning, Visión Computacional, RAG (LLM) y agentes inteligentes (LangGraph) para evaluar la calidad de lotes de mangos.

## Módulo de Machine Learning
Este repositorio contiene la implementación del módulo predictivo de merma.
- **Generación de datos:** `src/generar_datos.py` (Simulación basada en relaciones no lineales y factores de almacenamiento).
- **Entrenamiento:** `notebooks/02_training.ipynb` (Comparación de modelos y validación cruzada).
- **Inferencia:** `src/ml/prediction.py` (Función `estimar_merma`).

## 🛠️ Instalación y Uso
1. Clona el repositorio e instala las dependencias:
   ```bash
   pip install -r requirements.txt
## 🧪 Pruebas
El módulo cuenta con pruebas automatizadas para garantizar la integridad del contrato y la coherencia física del modelo.
Para ejecutarlas:
```bash
pip install pytest
pytest -q
