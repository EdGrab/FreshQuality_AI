"""Prepara MangoDHDS para FreshQuality AI.

Uso desde la raiz del proyecto:
    python preparar_dataset_mangodhds.py --zip MangoDHDS.zip

Extrae las cinco clases originales, elimina duplicados binarios y genera
 data/images/manifest.csv con las cuatro etiquetas de FreshQuality AI.

IMPORTANTE: MangoDHDS no proporciona identificadores de fruto/lote. El campo
 group_id generado agrupa copias binarias identicas (SHA-256), pero NO garantiza
 separar fotografias distintas del mismo fruto. Esto debe documentarse.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

SOURCE_ROOT_NAME = "MangoDHDS A Dataset of Diseased and Healthy Mangoe"
INNER_ROOT = f"{SOURCE_ROOT_NAME}/ZIP-FILES_IMAGES/"
OUTPUT_DIR = Path("data/images/MangoDHDS")
MANIFEST_PATH = Path("data/images/manifest.csv")

# Nombre exacto de los ZIP internos -> etiqueta de FreshQuality AI.
CLASS_MAPPING = {
    "Healthy.zip": ("Healthy", "sin_dano"),
    "Stem End Rot.zip": ("Stem_End_Rot", "magulladura"),
    "Anthracnose.zip": ("Anthracnose", "mancha"),
    "Bacterial Canker.zip": ("Bacterial_Canker", "deterioro"),
    "Scab.zip": ("Scab", "deterioro"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_inner_zip(outer: zipfile.ZipFile, filename: str) -> str:
    matches = [name for name in outer.namelist() if name.endswith(INNER_ROOT + filename)]
    if len(matches) != 1:
        raise ValueError(f"Se esperaba encontrar un ZIP interno llamado {filename}; encontrados: {len(matches)}")
    return matches[0]


def prepare(zip_path: Path, output_root: Path, source_reference: str) -> None:
    image_root = output_root / OUTPUT_DIR
    manifest_path = output_root / MANIFEST_PATH
    image_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    duplicates = 0

    with zipfile.ZipFile(zip_path) as outer:
        for inner_name, (folder_name, target_label) in CLASS_MAPPING.items():
            nested_path = find_inner_zip(outer, inner_name)
            nested_bytes = outer.read(nested_path)
            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as inner:
                image_names = [
                    name for name in inner.namelist()
                    if not name.endswith("/") and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
                accepted = 0
                for image_name in sorted(image_names):
                    raw = inner.read(image_name)
                    digest = sha256(raw)
                    if digest in seen_hashes:
                        duplicates += 1
                        continue

                    try:
                        with Image.open(io.BytesIO(raw)) as source_image:
                            image = ImageOps.exif_transpose(source_image).convert("RGB")
                            image.load()
                    except Exception as exc:
                        print(f"[OMITIDA] Imagen no valida: {image_name}: {exc}")
                        continue

                    # Se conserva una copia JPG normalizada y se evita depender
                    # de nombres/rutas internas del archivo comprimido.
                    output_name = f"{folder_name}_{digest[:16]}.jpg"
                    destination = image_root / folder_name / output_name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    image.save(destination, format="JPEG", quality=95)

                    relative_path = destination.relative_to(output_root).as_posix()
                    group_id = f"sha256_{digest}"
                    seen_hashes[digest] = relative_path
                    rows.append({
                        "image_path": relative_path,
                        "label": target_label,
                        "fruit_id": "",
                        "batch_id": "",
                        "group_id": group_id,
                        "source": source_reference,
                        "license": "VERIFICAR_LICENCIA_EN_FICHA_ORIGINAL",
                        "original_category": folder_name,
                        "original_filename": Path(image_name).name,
                    })
                    accepted += 1
                counts[folder_name] = accepted

    fieldnames = [
        "image_path", "label", "fruit_id", "batch_id", "group_id",
        "source", "license", "original_category", "original_filename",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nPreparacion completada")
    print(f"Manifiesto: {manifest_path}")
    print(f"Imagenes unicas validas: {len(rows)}")
    print(f"Duplicados binarios omitidos: {duplicates}")
    print("\nConteo por categoria original:")
    for category, count in counts.items():
        print(f"  {category}: {count}")
    print("\nConteo por etiqueta FreshQuality AI:")
    for label in ("sin_dano", "magulladura", "mancha", "deterioro"):
        print(f"  {label}: {sum(row['label'] == label for row in rows)}")
    print("\nAVISO: group_id solo agrupa imagenes identicas por SHA-256.")
    print("No equivale a una identificacion real de fruto o lote.")
    print("Verifica la licencia antes de redistribuir o publicar el dataset.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preparar dataset MangoDHDS para FreshQuality AI")
    parser.add_argument("--zip", dest="zip_path", required=True, type=Path, help="Ruta al archivo MangoDHDS.zip")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Raiz del proyecto FreshQuality AI")
    parser.add_argument(
        "--source-reference",
        default="MangoDHDS - Mendeley Data (registrar URL/version exacta)",
        help="Referencia de procedencia para el manifiesto",
    )
    args = parser.parse_args()

    if not args.zip_path.is_file():
        raise FileNotFoundError(f"No existe el ZIP: {args.zip_path}")
    prepare(args.zip_path.resolve(), args.project_root.resolve(), args.source_reference)


if __name__ == "__main__":
    main()
