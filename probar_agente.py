"""Prueba manual del agente LangGraph con aprobacion de Calidad por consola.

Uso:  python probar_agente.py [ruta_imagen]
"""
import json
import sys

from src.agente import construir_grafo, procesar_lote, resolver_aprobacion

LOTE = {"temperatura_c": 22, "humedad_relativa": 80, "dias_almacenamiento": 8, "tipo_empaque": "Caja"}


def main():
    ruta_imagen = sys.argv[1] if len(sys.argv) > 1 else None
    grafo = construir_grafo()
    res = procesar_lote(grafo, "LOTE-DEMO-001", LOTE, ruta_imagen)

    if res["pendiente_aprobacion"]:
        print(json.dumps(res["propuesta"], ensure_ascii=False, indent=2, default=str))
        respuesta = input("Aprobar la inspeccion propuesta? [s/n]: ").strip().lower()
        res = resolver_aprobacion(grafo, res["thread_id"], respuesta == "s", "calidad_demo")

    print("\nEstado final:", res["estado_final"])
    for motivo in res["estado"].get("motivos_incertidumbre", []) + res["estado"].get("errores", []):
        print(" -", motivo)
    print("\nTrazas:")
    for t in res["estado"]["trazas"]:
        print(f"  {t['nodo']:22s} ok={t['ok']} {t['ms']} ms")
    print("\nHerramientas invocadas:")
    for h in res["estado"]["herramientas_invocadas"]:
        print(f"  {h['herramienta']:26s} ok={h['ok']} {h['ms']} ms")
    if res["estado"].get("ficha"):
        print("\nFicha:", res["estado"]["ficha"]["ruta"])


if __name__ == "__main__":
    main()
