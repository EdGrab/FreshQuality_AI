"""Consulta rápida por terminal: python -m src.rag.consultar "pregunta" [--sin-rag]"""
import json
import sys

from .motor import buscar_manual_poscosecha, responder_sin_rag

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--sin-rag"]
    funcion = responder_sin_rag if "--sin-rag" in sys.argv else buscar_manual_poscosecha
    print(json.dumps(funcion(" ".join(args)), indent=2, ensure_ascii=False))
