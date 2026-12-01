"""Configuración del RAG. Todo se puede sobrescribir con variables de entorno."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parents[1]

DIR_DOCS = Path(os.getenv("RAG_DIR_DOCS", RAIZ / "data" / "docs"))
DIR_DOCS_PRUEBAS = Path(os.getenv("RAG_DIR_DOCS_PRUEBAS", RAIZ / "data" / "docs_pruebas"))
DIR_CHROMA = Path(os.getenv("RAG_DIR_CHROMA", RAIZ / "data" / "chroma"))
COLECCION = os.getenv("RAG_COLECCION", "principal")
ARCHIVO_FUENTES = "fuentes.csv"
EXTENSIONES = {".pdf", ".md", ".txt"}

# Embeddings: multilingüe, corre en CPU para no competir con Ollama por la VRAM de la GTX 1060
EMB_MODELO = os.getenv("RAG_EMB_MODELO", "intfloat/multilingual-e5-small")
EMB_DISPOSITIVO = os.getenv("RAG_EMB_DISPOSITIVO", "cpu")
EMB_LOTE = int(os.getenv("RAG_EMB_LOTE", "32"))

# Fragmentación (caracteres)
TAM_FRAGMENTO = int(os.getenv("RAG_TAM_FRAGMENTO", "900"))
SOLAPE = int(os.getenv("RAG_SOLAPE", "150"))
MIN_FRAGMENTO = 80

# Recuperación
K = int(os.getenv("RAG_K", "4"))
CANDIDATOS = int(os.getenv("RAG_CANDIDATOS", "12"))
# e5 da similitudes coseno altas (~0.75-0.90); otros modelos, más bajas. Se calibra en la etapa de evaluación.
SIM_MINIMA = float(os.getenv("RAG_SIM_MINIMA", "0.80" if "e5" in EMB_MODELO.lower() else "0.35"))
MAX_POR_PAGINA = 2

# Generación
NUM_CTX = int(os.getenv("RAG_NUM_CTX", "4096"))
NUM_PREDICT = int(os.getenv("RAG_NUM_PREDICT", "400"))
MAX_CHARS_CITA = 300
