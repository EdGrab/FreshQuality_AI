"""Entrenamiento y evaluacion de EfficientNet-B0 para defectos de mango."""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .dataset import CLASSES, MangoImageDataset, load_manifest, split_by_group
from .preprocessing import get_eval_transform, get_train_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(num_classes=len(CLASSES), pretrained=True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes,
    )
    return model


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    all_targets = []
    all_predictions = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, targets)

            if training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )
    return total_loss / max(total, 1), macro_f1


def predict_loader(model, loader, device):
    model.eval()
    targets_all = []
    predictions_all = []

    with torch.no_grad():
        for images, targets in loader:
            outputs = model(images.to(device))
            predictions_all.extend(outputs.argmax(dim=1).cpu().tolist())
            targets_all.extend(targets.tolist())

    return targets_all, predictions_all


def _class_weights(dataframe):
    """Calcula pesos inversos a la frecuencia de cada clase en train."""
    class_to_idx = {name: index for index, name in enumerate(CLASSES)}
    encoded = dataframe["label"].map(class_to_idx).to_numpy()
    counts = np.bincount(encoded, minlength=len(CLASSES))

    if np.any(counts == 0):
        missing = [
            name for name, count in zip(CLASSES, counts) if count == 0
        ]
        raise ValueError(
            f"No hay ejemplos de entrenamiento para estas clases: {missing}"
        )

    weights = len(encoded) / (len(CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train(args):
    set_seed(args.seed)

    root = Path(args.project_root).resolve()
    output_dir = root / "src" / "vision" / "model"
    report_dir = root / "reports" / "vision"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path

    dataframe = load_manifest(manifest_path, root_dir=root)
    train_df, val_df, test_df = split_by_group(
        dataframe,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.seed,
    )

    train_df.to_csv(report_dir / "train_split.csv", index=False)
    val_df.to_csv(report_dir / "validation_split.csv", index=False)
    test_df.to_csv(report_dir / "test_split.csv", index=False)

    train_ds = MangoImageDataset(
        train_df,
        get_train_transform(args.image_size),
        root,
    )
    val_ds = MangoImageDataset(
        val_df,
        get_eval_transform(args.image_size),
        root,
    )
    test_ds = MangoImageDataset(
        test_df,
        get_eval_transform(args.image_size),
        root,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"Dispositivo de entrenamiento: {device}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(pretrained=not args.no_pretrained).to(device)

    weights = _class_weights(train_df).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_path = output_dir / "best_model.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        val_loss, val_f1 = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
        )
        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_macro_f1": train_f1,
            "validation_loss": val_loss,
            "validation_macro_f1": val_f1,
            "learning_rate": current_lr,
        })

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f} | "
            f"val macro-F1={val_f1:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_to_idx": {
                        name: index for index, name in enumerate(CLASSES)
                    },
                    "image_size": args.image_size,
                    "architecture": "efficientnet_b0",
                },
                best_path,
            )

    if not best_path.is_file():
        raise RuntimeError("El entrenamiento no genero un checkpoint.")

    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["state_dict"])

    y_true, y_pred = predict_loader(model, test_loader, device)
    class_names = list(CLASSES)
    class_indices = list(range(len(class_names)))

    report = classification_report(
        y_true,
        y_pred,
        labels=class_indices,
        target_names=[CLASSES[name] for name in class_names],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=class_indices,
    )
    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=class_indices,
        average=None,
        zero_division=0,
    )

    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "test_macro_recall": float(np.mean(per_class_recall)),
        "test_macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_by_class": {
            CLASSES[name]: float(value)
            for name, value in zip(class_names, per_class_recall)
        },
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "dataset_size": len(dataframe),
        "split_sizes": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "grouping_used": "group_id",
        "best_epoch": best_epoch,
        "best_validation_macro_f1": float(best_f1),
        "data_origin_note": (
            "Registrar que las imagenes proceden de MangoDHDS y documentar "
            "la correspondencia aproximada entre sus categorias originales "
            "y las cuatro categorias del proyecto."
        ),
    }

    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(history).to_csv(
        report_dir / "training_history.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    labels = [CLASSES[name] for name in class_names]
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Prediccion",
        ylabel="Etiqueta real",
        title="Matriz de confusion",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    metadata = {
        "architecture": "efficientnet_b0",
        "weights_file": "best_model.pth",
        "image_size": args.image_size,
        "classes": CLASSES,
        "confidence_threshold": args.confidence_threshold,
        "margin_threshold": args.margin_threshold,
        "training_manifest": str(manifest_path.relative_to(root)),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": float(best_f1),
    }
    (output_dir / "model_meta.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Modelo guardado en: {best_path}")
    print(f"Metricas guardadas en: {report_dir}")
    print(
        "Resultado en test: "
        f"accuracy={metrics['test_accuracy']:.4f}, "
        f"macro-F1={metrics['test_macro_f1']:.4f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrenamiento de EfficientNet-B0 para mangos"
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--manifest",
        default="data/images/manifest.csv",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())