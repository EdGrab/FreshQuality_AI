from pathlib import Path

from src.vision.prediction import clasificar_defecto_mango


def test_missing_image_returns_not_evaluable():
    result = clasificar_defecto_mango(Path("archivo_que_no_existe.jpg"))
    assert result["estado"] == "no_evaluable"
    assert result["defecto"] is None
    assert result["advertencias"]
