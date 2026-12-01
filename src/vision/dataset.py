"""Carga, validacion y division sin fuga de grupos del dataset de mangos."""

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

CLASSES = {
    "sin_dano": "Sin daño visible",
    "magulladura": "Magulladura",
    "mancha": "Mancha superficial",
    "deterioro": "Deterioro aparente",
}

REQUIRED_COLUMNS = {"image_path", "label", "source", "license"}


class MangoImageDataset(Dataset):
    """Dataset PyTorch construido desde un manifiesto CSV."""

    def __init__(self, dataframe, transform=None, root_dir="."):
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.transform = transform
        self.root_dir = Path(root_dir).resolve()
        self.class_to_idx = {name: index for index, name in enumerate(CLASSES)}

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = self.root_dir / image_path

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[row["label"]]
        return image, label


def _select_group_column(dataframe):
    """Prioriza lote/fruto reales y usa group_id como alternativa."""
    for column in ("batch_id", "fruit_id", "group_id"):
        if column in dataframe.columns:
            values = dataframe[column].astype("string").str.strip()
            if values.notna().all() and values.ne("").all():
                return column

    raise ValueError(
        "No hay una columna de agrupacion completa. Se requiere batch_id, "
        "fruit_id o group_id sin valores vacios."
    )


def load_manifest(csv_path, root_dir="."):
    """Lee y valida el manifiesto. Las rutas relativas usan root_dir."""
    csv_path = Path(csv_path)
    dataframe = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en el manifiesto: {sorted(missing)}"
        )

    for column in REQUIRED_COLUMNS:
        values = dataframe[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(
                f"La columna obligatoria {column} contiene valores vacios."
            )

    group_column = _select_group_column(dataframe)

    unknown_labels = set(dataframe["label"].unique()) - set(CLASSES)
    if unknown_labels:
        raise ValueError(f"Etiquetas no reconocidas: {sorted(unknown_labels)}")

    missing_classes = set(CLASSES) - set(dataframe["label"].unique())
    if missing_classes:
        raise ValueError(
            f"El manifiesto no contiene estas clases: {sorted(missing_classes)}"
        )

    root = Path(root_dir).resolve()
    resolved_paths = []

    for value in dataframe["image_path"]:
        path = Path(str(value))
        if not path.is_absolute():
            path = root / path
        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(f"No se encuentra la imagen: {path}")

        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(
                f"Imagen dañada o no compatible: {path}"
            ) from exc

        resolved_paths.append(str(path))

    dataframe["image_path"] = resolved_paths
    dataframe["group_id"] = (
        dataframe[group_column].astype(str).str.strip()
    )

    if dataframe["image_path"].duplicated().any():
        raise ValueError("El manifiesto contiene rutas de imagen duplicadas.")

    labels_per_group = dataframe.groupby("group_id")["label"].nunique()
    if (labels_per_group > 1).any():
        raise ValueError(
            "Un mismo grupo aparece asociado a mas de una etiqueta."
        )

    return dataframe


def split_by_group(
    dataframe,
    test_size=0.15,
    validation_size=0.15,
    random_state=42,
):
    """Divide por grupo y exige las cuatro clases en las tres particiones."""
    if (
        not 0 < test_size < 1
        or not 0 < validation_size < 1
        or test_size + validation_size >= 1
    ):
        raise ValueError(
            "Las proporciones de test y validation deben ser positivas "
            "y sumar menos de 1."
        )

    required_columns = {"group_id", "label"}
    missing = required_columns - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"Faltan columnas para dividir el dataset: {sorted(missing)}"
        )

    expected = set(CLASSES)
    present = set(dataframe["label"].unique())
    if present != expected:
        raise ValueError(
            f"Se esperaban las cuatro clases {sorted(expected)}; "
            f"se encontraron {sorted(present)}."
        )

    groups_per_class = dataframe.groupby("label")["group_id"].nunique()
    insufficient = groups_per_class[groups_per_class < 3]
    if not insufficient.empty:
        raise ValueError(
            "Cada clase necesita al menos tres grupos distintos. "
            f"Grupos encontrados: {insufficient.to_dict()}"
        )

    groups = dataframe["group_id"]
    labels = dataframe["label"]
    test_fraction_of_remaining = validation_size / (1 - test_size)

    for seed in range(random_state, random_state + 300):
        first_split = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed,
        )
        train_val_idx, test_idx = next(
            first_split.split(dataframe, labels, groups)
        )
        train_val = dataframe.iloc[train_val_idx]
        test = dataframe.iloc[test_idx]

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=test_fraction_of_remaining,
            random_state=seed + 1000,
        )
        train_idx, val_idx = next(
            second_split.split(
                train_val,
                train_val["label"],
                train_val["group_id"],
            )
        )
        train = train_val.iloc[train_idx]
        validation = train_val.iloc[val_idx]

        partitions = (train, validation, test)
        if all(set(part["label"].unique()) == expected for part in partitions):
            group_sets = [set(part["group_id"]) for part in partitions]
            has_overlap = any(
                group_sets[i] & group_sets[j]
                for i in range(3)
                for j in range(i + 1, 3)
            )

            if has_overlap:
                raise RuntimeError(
                    "Se detecto fuga de grupos entre particiones."
                )

            return train.copy(), validation.copy(), test.copy()

    raise ValueError(
        "No fue posible crear particiones con las cuatro clases en "
        "train, validation y test. Se necesitan mas grupos por clase "
        "o una distribucion mas equilibrada."
    )