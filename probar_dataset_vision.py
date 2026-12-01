"""Genera imágenes sintéticas y comprueba el manifiesto y la división del dataset.

Ejecutar desde la raíz de FreshQuality_AI:
    python probar_dataset_vision.py

No entrena EfficientNet ni crea imágenes reales de mangos.
"""

from pathlib import Path
import csv
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images" / "synthetic_test"
MANIFEST_PATH = ROOT / "data" / "images" / "manifest.test.csv"

# Se crean 20 grupos independientes por clase para probar la división.
SAMPLES_PER_CLASS = 20
IMAGE_SIZE = (224, 224)

CLASSES = ("sin_dano", "magulladura", "mancha", "deterioro")


def create_synthetic_image(path: Path, label: str, index: int) -> None:
    """Crea una imagen artificial con patrones distintos por etiqueta."""
    base_colors = {
        "sin_dano": (105, 170, 65),
        "magulladura": (95, 115, 55),
        "mancha": (125, 155, 70),
        "deterioro": (125, 105, 45),
    }
    image = Image.new("RGB", IMAGE_SIZE, base_colors[label])
    draw = ImageDraw.Draw(image)

    # Variación determinista para que las imágenes no sean idénticas.
    offset = (index * 7) % 45
    draw.ellipse((45 + offset // 3, 25, 180, 205), fill=base_colors[label])

    if label == "magulladura":
        draw.ellipse((85 + offset, 85, 135 + offset, 135), fill=(75, 65, 45))
    elif label == "mancha":
        draw.ellipse((60, 55 + offset, 100, 90 + offset), fill=(185, 145, 45))
        draw.ellipse((130, 125, 160, 155), fill=(190, 155, 55))
    elif label == "deterioro":
        draw.ellipse((65, 70, 160, 165), fill=(65, 75, 35))
        draw.line((70, 100, 155, 145), fill=(45, 55, 25), width=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=90)


def main() -> int:
    # Importación desde el paquete existente del proyecto.
    try:
        from src.vision.dataset import CLASSES as PROJECT_CLASSES
        from src.vision.dataset import load_manifest, split_by_group
    except Exception as exc:
        print("ERROR: no se pudo importar src.vision.dataset.")
        print("Comprueba que ejecutas este script desde la raíz del proyecto y que")
        print("ya copiaste src/vision/ desde el paquete de visión.")
        print(f"Detalle: {exc}")
        return 1

    if set(CLASSES) != set(PROJECT_CLASSES):
        print("ERROR: las etiquetas del script no coinciden con src/vision/dataset.py")
        return 1

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for label in CLASSES:
        for index in range(SAMPLES_PER_CLASS):
            filename = f"{label}_{index:03d}.jpg"
            image_path = IMAGE_DIR / filename
            create_synthetic_image(image_path, label, index)
            rows.append({
                "image_path": image_path.relative_to(ROOT).as_posix(),
                "label": label,
                "fruit_id": f"{label}_fruit_{index:03d}",
                "batch_id": f"{label}_batch_{index:03d}",
                "source": "generada_sinteticamente_para_prueba",
                "license": "contenido_sintetico_generado_por_el_proyecto",
            })

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifiesto de prueba creado: {MANIFEST_PATH.relative_to(ROOT)}")
    print(f"Imágenes sintéticas generadas: {len(rows)}")

    dataframe = load_manifest(MANIFEST_PATH, root_dir=ROOT)
    train_df, validation_df, test_df = split_by_group(dataframe)

    partitions = {
        "Entrenamiento": train_df,
        "Validación": validation_df,
        "Prueba": test_df,
    }
    group_sets = [set(part["group_id"]) for part in partitions.values()]

    print("\nRESULTADO DE LA VALIDACIÓN")
    print(f"Total de registros válidos: {len(dataframe)}")
    for name, part in partitions.items():
        counts = part["label"].value_counts().to_dict()
        print(f"{name}: {len(part)} imágenes | clases: {counts}")

    overlap = any(
        group_sets[i] & group_sets[j]
        for i in range(len(group_sets))
        for j in range(i + 1, len(group_sets))
    )
    if overlap:
        print("ERROR: se detectó un grupo repetido entre particiones.")
        return 1

    print("Sin fuga de grupos: correcto.")
    print("Prueba completada. No se entrenó ningún modelo.")
    print("IMPORTANTE: estas imágenes no representan defectos reales de mangos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
