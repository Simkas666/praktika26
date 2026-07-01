import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import CLASS_NAMES, DEFAULT_INPUT_SIZE, MODELS_DIR


MODEL_EXTENSIONS = {".pt", ".pth", ".onnx"}


@dataclass(frozen=True)
class ModelInfo:
    name: str
    path: Path
    directory: Path
    architecture: str
    model_type: str
    input_size: int
    class_names: list[str]
    size_mb: float


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_class_file(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_class_names(model_dir: Path, metadata: dict[str, Any]) -> list[str]:
    if isinstance(metadata.get("class_names"), list) and metadata["class_names"]:
        return [str(item) for item in metadata["class_names"]]

    class_json = model_dir / "class_names.json"
    if class_json.exists():
        data = _read_json(class_json)
        if isinstance(data, list):
            return [str(item) for item in data]
        if isinstance(data, dict):
            if isinstance(data.get("class_names"), list):
                return [str(item) for item in data["class_names"]]
            return [str(data[key]) for key in sorted(data, key=lambda value: int(value) if str(value).isdigit() else str(value))]

    for file_name in ["classes.txt", "labels.txt"]:
        path = model_dir / file_name
        if path.exists():
            return _read_class_file(path)

    data_yaml = model_dir / "data.yaml"
    if data_yaml.exists():
        try:
            import yaml

            data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            if isinstance(names, list):
                return [str(item) for item in names]
            if isinstance(names, dict):
                return [str(names[key]) for key in sorted(names)]
        except Exception:
            pass

    return CLASS_NAMES


def _guess_architecture(model_file: Path, metadata: dict[str, Any]) -> str:
    if metadata.get("architecture"):
        return str(metadata["architecture"])
    return model_file.stem


def discover_models(models_dir: Path = MODELS_DIR) -> list[ModelInfo]:
    if not models_dir.exists():
        return []

    discovered: list[ModelInfo] = []
    for model_file in sorted(path for path in models_dir.rglob("*") if path.suffix.lower() in MODEL_EXTENSIONS):
        metadata = _read_json(model_file.with_name("config.json"))
        architecture = _guess_architecture(model_file, metadata)
        model_type = str(metadata.get("model_type") or ("onnx" if model_file.suffix.lower() == ".onnx" else "classifier"))
        class_names = _load_class_names(model_file.parent, metadata)
        display_name = str(metadata.get("display_name") or model_file.parent.name.replace("_", " ").title())
        discovered.append(
            ModelInfo(
                name=display_name,
                path=model_file,
                directory=model_file.parent,
                architecture=architecture,
                model_type=model_type,
                input_size=int(metadata.get("input_size") or DEFAULT_INPUT_SIZE),
                class_names=class_names,
                size_mb=model_file.stat().st_size / 1024 / 1024,
            )
        )
    return discovered


class SimpleCNNFactory:
    @staticmethod
    def create(num_classes: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )


def _create_torchvision_model(architecture: str, num_classes: int):
    import torch.nn as nn
    from torchvision import models

    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if architecture == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if architecture == "simple_cnn":
        return SimpleCNNFactory.create(num_classes)
    return None


def _create_classifier(architecture: str, num_classes: int):
    if architecture == "simple_cnn":
        return SimpleCNNFactory.create(num_classes)

    try:
        import timm

        return timm.create_model(architecture, pretrained=False, num_classes=num_classes)
    except Exception:
        model = _create_torchvision_model(architecture, num_classes)
        if model is not None:
            return model
        raise RuntimeError(
            "Не удалось создать архитектуру модели. Установите пакет timm или добавьте корректный config.json "
            f"с architecture. Текущее значение: {architecture}"
        )


def load_model(model_info: ModelInfo, device: str = "cpu"):
    suffix = model_info.path.suffix.lower()

    if model_info.model_type == "yolo" or model_info.architecture.lower() == "yolo":
        try:
            from ultralytics import YOLO

            return {"type": "yolo", "model": YOLO(str(model_info.path)), "info": model_info}
        except Exception as exc:
            raise RuntimeError(f"YOLO-модель не загрузилась: {exc}") from exc

    if suffix == ".onnx":
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(model_info.path), providers=["CPUExecutionProvider"])
            return {"type": "onnx", "model": session, "info": model_info}
        except Exception as exc:
            raise RuntimeError(f"ONNX-модель найдена, но onnxruntime недоступен или модель не загрузилась: {exc}") from exc

    try:
        import torch
    except Exception as exc:
        raise RuntimeError("Для загрузки PyTorch-моделей нужен установленный torch.") from exc

    try:
        checkpoint = torch.load(model_info.path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"Файл весов не удалось прочитать через torch.load: {exc}") from exc

    if hasattr(checkpoint, "eval"):
        checkpoint.to(device)
        checkpoint.eval()
        return {"type": "classifier", "model": checkpoint, "info": model_info}

    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise RuntimeError("Файл модели имеет неизвестный формат. Для state_dict нужен config.json с архитектурой.")

    if not (model_info.directory / "config.json").exists():
        raise RuntimeError(
            "Для этой PyTorch-модели не найден config.json с архитектурой. "
            "Добавьте файл config.json рядом с весами."
        )

    model = _create_classifier(model_info.architecture, len(model_info.class_names))
    clean_state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    try:
        model.load_state_dict(clean_state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(clean_state_dict, strict=False)
    model.to(device)
    model.eval()
    return {"type": "classifier", "model": model, "info": model_info}

