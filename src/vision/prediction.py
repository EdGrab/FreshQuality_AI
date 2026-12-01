"""Inferencias reutilizables y rechazo de fotografias no evaluables."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.models import efficientnet_b0
from torch import nn

from .dataset import CLASSES
from .preprocessing import get_eval_transform

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "model"


def _image_quality_warnings(image):
    warnings = []
    width, height = image.size
    if min(width, height) < 128:
        warnings.append("La imagen tiene una resolucion demasiado baja.")

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    brightness = float(gray.mean())
    if brightness < 25:
        warnings.append("La imagen esta demasiado oscura.")
    elif brightness > 230:
        warnings.append("La imagen esta sobreexpuesta.")

    try:
        import cv2
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_score < 25:
            warnings.append("La imagen podria estar desenfocada.")
    except ImportError:
        pass

    return warnings


@lru_cache(maxsize=2)
def _load_model(model_dir_string):
    model_dir = Path(model_dir_string)
    metadata_path = model_dir / "model_meta.json"
    checkpoint_path = model_dir / "best_model.pth"
    if not metadata_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("No existe un modelo visual entrenado. Ejecuta primero training.py.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, metadata, device


def clasificar_defecto_mango(ruta_imagen):
    """Clasifica una imagen. Devuelve no_evaluable si la calidad/confianza es insuficiente."""
    path = Path(ruta_imagen)
    if not path.is_file():
        return {"defecto": None, "confianza": None, "estado": "no_evaluable",
                "advertencias": ["No se encontro el archivo de imagen."]}

    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return {"defecto": None, "confianza": None, "estado": "no_evaluable",
                "advertencias": ["El archivo no contiene una imagen valida o compatible."]}

    warnings = _image_quality_warnings(image)
    if warnings:
        return {"defecto": None, "confianza": None, "estado": "no_evaluable",
                "advertencias": warnings}

    try:
        model, metadata, device = _load_model(str(DEFAULT_MODEL_DIR.resolve()))
    except Exception as exc:
        return {"defecto": None, "confianza": None, "estado": "no_evaluable",
                "advertencias": [f"No fue posible cargar el modelo visual: {exc}"]}

    transform = get_eval_transform(int(metadata.get("image_size", 224)))
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    order = np.argsort(probabilities)[::-1]
    best_index = int(order[0])
    confidence = float(probabilities[best_index])
    margin = confidence - float(probabilities[int(order[1])])
    class_key = list(CLASSES)[best_index]
    confidence_threshold = float(metadata.get("confidence_threshold", 0.65))
    margin_threshold = float(metadata.get("margin_threshold", 0.15))

    if confidence < confidence_threshold or margin < margin_threshold:
        warnings.append("La prediccion es incierta; requiere revision humana.")
        return {"defecto": None, "confianza": round(confidence, 4),
                "estado": "no_evaluable", "advertencias": warnings}

    return {
        "defecto": CLASSES[class_key],
        "confianza": round(confidence, 4),
        "estado": "evaluable",
        "advertencias": warnings,
    }
