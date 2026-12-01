"""Persistencia local de inspecciones, fotografías y resultados."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DIRECTORIO_INSPECCIONES = ROOT / "data" / "inspecciones"


def _nombre_seguro(codigo: str) -> str:
    nombre = re.sub(r"[^A-Za-z0-9_-]+", "_", str(codigo).strip()).strip("_-")
    return nombre or "lote_sin_codigo"


def guardar_inspeccion(
    codigo: str,
    datos: dict[str, Any],
    foto_bytes: bytes | None = None,
    resultado: dict[str, Any] | None = None,
    carpeta: str | Path | None = None,
    nombre_foto: str | None = None,
) -> Path:
    """Crea/actualiza una inspección y devuelve su directorio.

    La primera llamada guarda la fotografía y un resultado pendiente antes de
    ejecutar visión. Una segunda llamada puede completar resultado.json pasando
    el mismo argumento ``carpeta``.
    """
    if carpeta is None:
        marca = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destino = DIRECTORIO_INSPECCIONES / f"{_nombre_seguro(codigo)}_{marca}"
    else:
        destino = Path(carpeta)

    destino.mkdir(parents=True, exist_ok=True)
    extension = Path(nombre_foto or "fotografia.jpg").suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png"}:
        extension = ".jpg"
    ruta_foto = destino / f"fotografia_original{extension}"
    if foto_bytes is not None and not ruta_foto.exists():
        ruta_foto.write_bytes(foto_bytes)

    documento = {
        "codigo_lote": codigo,
        "fecha_inspeccion": datetime.now().isoformat(timespec="seconds"),
        "datos": datos,
        "fotografia": str(ruta_foto.relative_to(ROOT)) if ruta_foto.exists() else None,
        "resultados": resultado or {"ml": {"estado": "pendiente"}, "vision": {"estado": "pendiente"}},
    }
    temporal = destino / "resultado.tmp"
    temporal.write_text(json.dumps(documento, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporal.replace(destino / "resultado.json")
    return destino


def listar_inspecciones() -> list[dict[str, Any]]:
    """Devuelve las inspecciones guardadas, de más reciente a más antigua."""
    if not DIRECTORIO_INSPECCIONES.exists():
        return []
    registros = []
    for archivo in DIRECTORIO_INSPECCIONES.glob("*/resultado.json"):
        try:
            registro = json.loads(archivo.read_text(encoding="utf-8"))
            registro["ruta_directorio"] = str(archivo.parent)
            registros.append(registro)
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(registros, key=lambda x: x.get("fecha_inspeccion", ""), reverse=True)
