import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import IMAGENET_MEAN, IMAGENET_STD, PREDICTIONS_DIR


def preprocess_image(image: Image.Image, input_size: int):
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


def get_topk(probabilities: np.ndarray, class_names: list[str], k: int = 3) -> list[dict[str, Any]]:
    if len(probabilities) == 0:
        return []
    k = min(k, len(probabilities), len(class_names))
    indices = np.argsort(probabilities)[::-1][:k]
    return [
        {"class_name": class_names[index], "confidence": float(probabilities[index])}
        for index in indices
    ]


def predict_classifier(loaded_model: dict[str, Any], image: Image.Image) -> dict[str, Any]:
    import torch

    info = loaded_model["info"]
    model = loaded_model["model"]
    device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
    tensor = preprocess_image(image, info.input_size).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1).detach().cpu().numpy()[0]
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    inference_time_ms = (time.perf_counter() - start) * 1000

    top3 = get_topk(probabilities, info.class_names, k=3)
    best = top3[0] if top3 else {"class_name": "unknown", "confidence": 0.0}
    return {
        "mode": "classification",
        "predicted_class": best["class_name"],
        "confidence": best["confidence"],
        "top3": top3,
        "inference_time_ms": inference_time_ms,
        "annotated_image": None,
        "detections": [],
    }


def predict_yolo(loaded_model: dict[str, Any], image: Image.Image, confidence_threshold: float = 0.25) -> dict[str, Any]:
    model = loaded_model["model"]
    start = time.perf_counter()
    results = model.predict(image, conf=confidence_threshold, verbose=False)
    inference_time_ms = (time.perf_counter() - start) * 1000

    detections = []
    annotated_image = None
    if results:
        result = results[0]
        names = getattr(result, "names", {}) or {}
        if getattr(result, "boxes", None) is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                class_name = str(names.get(class_id, class_id))
                detections.append({"class_name": class_name, "confidence": confidence})
        try:
            annotated_image = Image.fromarray(result.plot()[:, :, ::-1])
        except Exception:
            annotated_image = None

    counter = Counter(item["class_name"] for item in detections)
    best_detection = max(detections, key=lambda item: item["confidence"], default=None)
    top3 = sorted(
        [
            {
                "class_name": class_name,
                "confidence": max(item["confidence"] for item in detections if item["class_name"] == class_name),
                "count": count,
            }
            for class_name, count in counter.items()
        ],
        key=lambda item: item["confidence"],
        reverse=True,
    )[:3]

    return {
        "mode": "detection",
        "predicted_class": best_detection["class_name"] if best_detection else "objects_not_found",
        "confidence": best_detection["confidence"] if best_detection else 0.0,
        "top3": top3,
        "inference_time_ms": inference_time_ms,
        "annotated_image": annotated_image,
        "detections": detections,
        "class_stats": dict(counter),
    }


def run_prediction(loaded_model: dict[str, Any], image: Image.Image, confidence_threshold: float = 0.25) -> dict[str, Any]:
    if loaded_model["type"] == "yolo":
        return predict_yolo(loaded_model, image, confidence_threshold=confidence_threshold)
    if loaded_model["type"] == "onnx":
        raise RuntimeError("ONNX-инференс в демо не реализован. Используйте PyTorch или YOLO-веса.")
    return predict_classifier(loaded_model, image)


def save_prediction_result(image: Image.Image, image_name: str, suffix: str = "prediction") -> str:
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(image_name).stem.replace(" ", "_") or "image"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = PREDICTIONS_DIR / f"{timestamp}_{safe_stem}_{suffix}.png"
    image.convert("RGB").save(output_path)
    return str(output_path)

